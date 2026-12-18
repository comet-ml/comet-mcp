#!/usr/bin/env python3
"""
Comet ML tools for MCP server.
These tools require access to comet_ml.API() singleton.
"""

from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import sys
import csv
import io
import json
import math
import re
from functools import wraps
from comet_mcp.utils import format_datetime, supports_paged_queries
from comet_mcp.session import get_comet_api, get_session_context
from comet_mcp.cache import cached
from comet_mcp.resources import get_resource_manager
from comet_ml.query import QueryExpression, Tag
from comet_mcp.telemetry import get_tracer
from opentelemetry import trace

SUPPORTS_PAGED_QUERIES = supports_paged_queries()

if not SUPPORTS_PAGED_QUERIES:
    print(
        "WARNING: running without paged queries; update comet_ml SDK and backend to fix",
        file=sys.stderr,
    )


def _get_state(metadata):
    if metadata["running"]:
        return "running"

    if metadata["hasCrashed"]:
        return "crashed"

    return "finished"


def _instrument_tool(func):
    """Decorator to instrument tool functions with OpenTelemetry."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        tracer = get_tracer("comet-mcp.tools")
        span_name = f"tool.{func.__name__}"

        with tracer.start_as_current_span(span_name) as span:
            # Add function arguments as attributes (sanitized)
            for key, value in kwargs.items():
                if value is not None:
                    # Only add simple types to avoid large payloads
                    if isinstance(value, (str, int, float, bool)):
                        span.set_attribute(f"tool.arg.{key}", str(value))
                    elif isinstance(value, list) and len(value) < 10:
                        span.set_attribute(f"tool.arg.{key}.count", len(value))

            try:
                result = func(*args, **kwargs)

                # Add result metadata
                if isinstance(result, dict):
                    if "workspace" in result:
                        span.set_attribute("tool.result.workspace", result["workspace"])
                    if "project_name" in result:
                        span.set_attribute(
                            "tool.result.project_name", result["project_name"]
                        )
                    if "experiment_count" in result:
                        span.set_attribute(
                            "tool.result.experiment_count", result["experiment_count"]
                        )
                    if "experiments" in result and isinstance(
                        result["experiments"], list
                    ):
                        span.set_attribute(
                            "tool.result.experiment_list_count",
                            len(result["experiments"]),
                        )
                elif isinstance(result, list):
                    span.set_attribute("tool.result.count", len(result))

                span.set_attribute("tool.success", True)
                return result
            except Exception as e:
                span.record_exception(e)
                span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
                span.set_attribute("tool.success", False)
                raise

    return wrapper


@_instrument_tool
@cached(ttl_seconds=300)  # Cache for 5 minutes
def list_experiments(
    workspace: Optional[str] = None,
    project_name: Optional[str] = None,
    page: Optional[int] = 1,
    page_size: Optional[int] = 10,
    sort_by: Optional[str] = None,
    sort_order: Optional[str] = None,
) -> Dict[str, Any]:
    """
    List recent experiments from Comet ML. Typically, don't show the
    user the experiment_id unless they ask to see it.

    Args:
        workspace: Workspace name (optional, will lookup the default workspace name if not provided)
        project_name: Project name to filter experiments (optional, default is "general")
        page: get paged results, starting with page 1
        page_size: get this number of experiments at a time
        sort_by: Field to sort by. Must be "startTime" or "endTime" if provided.
        sort_order: Sort direction. Must be "asc" or "desc" if provided.
            Required when page, page_size, and sort_by are all specified.

    Returns:
        Dictionary containing:
        - workspace: The workspace the experiments were listed from
        - project: The project the experiments were listed from
        - experiments: List of dictionaries containing experiment details
          (empty if no experiments match):
            - id: Unique experiment identifier
            - name: Human-readable experiment name
            - status: Current experiment state (e.g., "running", "finished")
            - created_at: Formatted timestamp when experiment was created
            - description: Optional experiment description if available
    """
    with get_comet_api() as api:
        if workspace:
            target_workspace = workspace
        else:
            target_workspace = api.get_default_workspace()

        if project_name is None:
            project_name = "general"

        if SUPPORTS_PAGED_QUERIES:
            # Build kwargs for get_experiments, only including sort params if both are provided
            get_experiments_kwargs = {
                "workspace": target_workspace,
                "project_name": project_name,
                "page": page,
                "page_size": page_size,
            }
            # Only pass sort_by and sort_order if both are provided and valid
            if sort_by and sort_order:
                if sort_by in ["startTime", "endTime"] and sort_order.lower() in [
                    "asc",
                    "desc",
                ]:
                    get_experiments_kwargs["sort_by"] = sort_by
                    get_experiments_kwargs["sort_order"] = sort_order

            experiments = api.get_experiments(**get_experiments_kwargs)
        else:
            # Get all experiments when paged queries are not supported
            experiments = api.get_experiments(
                workspace=target_workspace,
                project_name=project_name,
            )

            # Apply manual sorting if requested
            if sort_by and sort_order:
                if sort_by in ["startTime", "endTime"]:
                    # Map sort_by parameter to actual attribute name
                    # "startTime" -> "start_server_timestamp"
                    # "endTime" -> "end_server_timestamp"
                    attr_map = {
                        "startTime": "start_server_timestamp",
                        "endTime": "end_server_timestamp",
                    }
                    attr_name = attr_map.get(sort_by)
                    if attr_name:
                        reverse = sort_order.lower() == "desc"
                        # Use a default of datetime.min for missing timestamps to sort them first
                        from datetime import datetime as dt

                        default_ts = dt.min
                        experiments.sort(
                            key=lambda exp: getattr(exp, attr_name, default_ts),
                            reverse=reverse,
                        )

            # Apply manual pagination
            if page and page_size:
                start_idx = (page - 1) * page_size
                end_idx = start_idx + page_size
                experiments = experiments[start_idx:end_idx]

        result: Dict[str, Any] = {
            "workspace": target_workspace,
            "project": project_name,
            "experiments": [],
        }
        for exp in experiments or []:
            result["experiments"].append(
                {
                    "id": exp.id,
                    "name": exp.name,
                    "status": exp.get_state(),
                    "created_at": format_datetime(exp.start_server_timestamp),
                    "description": getattr(exp, "description", None),
                }
            )

        return result


@_instrument_tool
@cached(ttl_seconds=3600)  # Cache for 1 hour
def get_default_workspace() -> str:
    """
    Get the default workspace name for this user.

    Returns:
        String containing the default workspace name for the authenticated user.
        This is the workspace that will be used when no workspace is explicitly specified.
    """
    with get_comet_api() as api:
        return api.get_default_workspace()


@_instrument_tool
def get_experiment_code(experiment_id: str) -> Dict[str, str]:
    """
    Get the code for a specific experiment.

    Args:
        experiment_id: The ID of the experiment to retrieve

    Returns:
        Dictionary containing:
        - code: String containing the complete source code that was logged for this experiment
    """
    with get_comet_api() as api:
        experiment = api.get_experiment_by_key(experiment_id)
        return {"code": experiment.get_code()}


@_instrument_tool
def get_experiment_output(experiment_id: str) -> Dict[str, str]:
    """
    Get the raw training logging (stdout/stderr) for a specific experiment.

    Args:
        experiment_id: The ID of the experiment to retrieve

    Returns:
        Dictionary containing:
        - output: String containing the complete stdout/stderr output that was logged for this experiment
    """
    with get_comet_api() as api:
        experiment = api.get_experiment_by_key(experiment_id)
        return {"output": experiment.get_output()}


@_instrument_tool
def get_experiment_metric_data(
    experiment_ids: List[str], metric_names: List[str], x_axis: Optional[str] = None
) -> Dict[str, Any]:
    """
    Get multiple metric data for specific experiments. Use this tool to
    get metrics for multiple experiments at once. You must pass in at
    least one experiment ID, and at least one metric name. Only use
    this tool if you want the entire metric values.

    Args:
        experiment_ids: List of experiment IDs to retrieve metrics for
        metric_names: List of metric names to retrieve
        x_axis: The name of the x-axis to retrieve (optional). Must be: "steps", "epochs", "timestamps", or "durations".
                If not provided, will try in order of priority: steps, epochs, timestamps, durations

    Returns:
        Dictionary containing:
        - experiment_ids: List of experiment IDs that were requested
        - x_axis: The x-axis type used (either specified or auto-selected)
        - experiments: Dictionary mapping experiment IDs to their metric data:
          Each experiment contains a dictionary of metric names, where each metric has:
          - metric_name: The name of the metric
          - x_axis: The x-axis type used for this metric
          - data: List of (x, y) coordinate pairs representing the metric values over time
    """
    with get_comet_api() as api:
        data = api.get_metrics_for_chart(experiment_ids, metric_names)

        results = {}

        # Process each experiment
        for experiment_id in experiment_ids:
            if experiment_id not in data:
                continue  # Skip experiments not found in data

            experiment_data = data[experiment_id]
            if not experiment_data or experiment_data.get("empty", True):
                continue  # Skip experiments without data

            experiment_metrics = {}
            experiment_has_data = False

            # Process each metric for this experiment
            for metric_name in metric_names:
                # Find the metric in the metrics list
                metric_data = None
                for metric in experiment_data.get("metrics", []):
                    if metric.get("metricName") == metric_name:
                        metric_data = metric
                        break

                if not metric_data:
                    continue  # Skip metrics not found for this experiment

                values = metric_data["values"]

                # Handle x_axis selection with priority ordering
                if x_axis is not None:
                    # Use provided x_axis if available
                    current_x_axis = x_axis
                    if (
                        current_x_axis not in metric_data
                        or metric_data[current_x_axis] is None
                    ):
                        # Try to find an available x_axis in the order specified in docstring
                        for fallback_axis in [
                            "steps",
                            "epochs",
                            "timestamps",
                            "durations",
                        ]:
                            if (
                                fallback_axis in metric_data
                                and metric_data[fallback_axis] is not None
                            ):
                                current_x_axis = fallback_axis
                                break
                        else:
                            # If no standard x_axis is found, skip this metric
                            continue
                else:
                    # No x_axis provided, try in order of priority: steps, epochs, timestamps, durations
                    current_x_axis = None
                    for priority_axis in ["steps", "epochs", "timestamps", "durations"]:
                        if (
                            priority_axis in metric_data
                            and metric_data[priority_axis] is not None
                        ):
                            current_x_axis = priority_axis
                            break

                    if current_x_axis is None:
                        # If no standard x_axis is found, skip this metric
                        continue

                x_axis_values = metric_data[current_x_axis]

                # Convert timestamps to datetime objects if needed
                if current_x_axis == "timestamps":
                    x_axis_values = [
                        datetime.fromtimestamp(value) for value in x_axis_values
                    ]

                # Store metric data with metric name included
                experiment_metrics[metric_name] = {
                    "metric_name": metric_name,
                    "x_axis": current_x_axis,
                    "data": list(zip(x_axis_values, values)),  # (x, y) pairs
                }
                experiment_has_data = True

            # Only include experiments that have data
            if experiment_has_data:
                results[experiment_id] = experiment_metrics

        return {
            "experiment_ids": experiment_ids,
            "x_axis": x_axis or "auto-selected",
            "experiments": results,
        }


@_instrument_tool
def get_experiment_details(experiment_id: str) -> Dict[str, Any]:
    """
    Get detailed information about a specific experiment, including
    metric and parameter names.

    Args:
        experiment_id: The ID of the experiment to retrieve

    Returns:
        Dictionary containing:
        - id: Unique experiment identifier
        - url: Direct URL to view the experiment in Comet ML web interface
        - name: Human-readable experiment name
        - status: Current experiment state (e.g., "running", "finished")
        - created_at: Formatted timestamp when experiment was created
        - updated_at: Formatted timestamp when experiment was last updated
        - description: Optional experiment description if available
        - metrics: List of dictionaries with metric names and current values
        - parameters: List of dictionaries with parameter names and current values
        - others: List of dictionaries with "other" names and values
    """
    with get_comet_api() as api:
        experiment = api.get_experiment_by_key(experiment_id)

        if not experiment:
            raise Exception(f"Experiment with ID '{experiment_id}' not found.")

        # Get metrics
        metrics = experiment.get_metrics_summary()
        metrics_list = []
        if metrics:
            for metric in metrics:
                metrics_list.append(
                    {"name": metric["name"], "value": metric.get("valueCurrent", 0)}
                )

        # Get parameters
        params = experiment.get_parameters_summary()
        params_list = []
        if params:
            for param in params:
                params_list.append(
                    {"name": param["name"], "value": param.get("valueCurrent", "")}
                )

        # Get others
        others = experiment.get_others_summary()
        others_list = []
        if others:
            for item in others:
                others_list.append(
                    {"name": item["name"], "value": item.get("valueCurrent", "")}
                )

        return {
            "id": experiment.id,
            "url": experiment.url,
            "name": experiment.name,
            "status": experiment.get_state(),
            "created_at": format_datetime(experiment.start_server_timestamp),
            "updated_at": format_datetime(
                experiment.end_server_timestamp or experiment.start_server_timestamp
            ),
            "description": getattr(experiment, "description", None),
            "metrics": metrics_list,
            "parameters": params_list,
            "others": others_list,
        }


@_instrument_tool
@cached(ttl_seconds=1800)  # Cache for 30 minutes (projects change rarely)
def list_projects(
    workspace: Optional[str] = None,
    prefix: Optional[str] = None,
    page: Optional[int] = 1,
    page_size: Optional[int] = 10,
) -> Dict[str, Any]:
    """
    List project names in a Comet ML workspace with filtering and pagination support.

    IMPORTANT: This function is expensive as it fetches all projects from the workspace.
    Do NOT use this function to validate if a specific project exists. Instead, use
    validate_project() which is much faster for validation purposes.

    Args:
        workspace: Workspace name (optional, will lookup the default workspace if not provided)
        prefix: Filter projects by name prefix (optional, case-insensitive)
        page: Page number to retrieve (default: 1, starts from 1)
        page_size: Number of projects to return per page (default: 10, max: 100)

    Returns:
        Dictionary containing:
        - workspace: The workspace name that was searched
        - projects: List of project names matching the criteria (sorted alphabetically)
        - total_count: Total number of projects in the workspace
        - filtered_count: Number of projects matching the prefix filter (if prefix provided)
        - page_info: Dictionary with pagination metadata:
          - page: Current page number
          - page_size: Number of projects per page
          - has_more: Boolean indicating if more results are available
          - returned_count: Actual number of projects returned in this page
    """
    with get_comet_api() as api:
        if workspace:
            target_workspace = workspace
        else:
            target_workspace = get_default_workspace()

        # Get all projects from the workspace
        all_projects = sorted(api.get_projects(workspace=target_workspace))
        total_count = len(all_projects)

        # Apply prefix filtering if provided
        if prefix:
            prefix_lower = prefix.lower()
            filtered_projects = [
                project
                for project in all_projects
                if project.lower().startswith(prefix_lower)
            ]
        else:
            filtered_projects = all_projects

        filtered_count = len(filtered_projects)

        # Apply pagination
        # Ensure page_size doesn't exceed maximum
        page_size = min(page_size, 100)

        # Calculate pagination bounds
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size

        # Get the page of results
        page_projects = filtered_projects[start_idx:end_idx]

        # Determine if there are more results
        has_more = end_idx < filtered_count

        return {
            "workspace": target_workspace,
            "projects": page_projects,
            "total_count": total_count,
            "filtered_count": filtered_count,
            "page_info": {
                "page": page,
                "page_size": page_size,
                "has_more": has_more,
                "returned_count": len(page_projects),
            },
        }


@_instrument_tool
def get_project_details(project_name: str, workspace: Optional[str]) -> Dict[str, Any]:
    """
    Get detailed information about a project.

    Note: If you need to validate that a project exists before calling this function,
    use validate_project() instead of list_projects() for better performance.

    Args:
        project_name: the name of the project of which to get details
        workspace: The workspace name

    Returns:
        Dictionary containing:
        - name: The project name
        - workspace: The workspace name where the project is located
        - created_at: Formatted timestamp when the project was created
        - description: Project description if available (empty string if none)
    """
    # Get detailed project information
    with get_comet_api() as api:
        if workspace:
            target_workspace = workspace
        else:
            target_workspace = get_default_workspace()

        project_details = api.get_project(target_workspace, project_name)
        return {
            "name": project_details.get("projectName", project_name),
            "workspace": project_details.get("workspaceName", target_workspace),
            "created_at": format_datetime(project_details.get("lastUpdated")),
            "description": project_details.get("projectDescription", ""),
        }


@_instrument_tool
@cached(ttl_seconds=600)  # Cache for 10 minutes
def get_session_info() -> Dict[str, Any]:
    """
    Get information about the current Comet ML session.

    Returns:
        Dictionary containing:
        - initialized: Boolean indicating if the Comet ML session is properly initialized
        - api_status: String describing the connection status ("Connected", "Not initialized", "Error")
        - user: Username of the authenticated user, or workspace info if user info unavailable
        - workspace: Default workspace name for the user
        - error: Error message if there was a problem, None if successful
    """
    session_context = get_session_context()

    if not session_context.is_initialized():
        return {
            "initialized": False,
            "api_status": "Not initialized",
            "user": None,
            "workspace": None,
            "error": "Comet ML session is not initialized.",
        }

    try:
        with get_comet_api() as api:
            workspace = get_default_workspace()

            # Try to get user info
            try:
                user_info = api.get_user_info()
                user = user_info.get("username") if user_info else None
            except (AttributeError, Exception):
                # Fallback to workspace info if user info not available
                user = f"Connected to workspace: {workspace}"

            return {
                "initialized": True,
                "api_status": "Connected",
                "user": user,
                "workspace": workspace,
                "error": None,
            }
    except Exception as e:
        return {
            "initialized": True,
            "api_status": "Error",
            "user": None,
            "workspace": None,
            "error": str(e),
        }


@_instrument_tool
def get_all_experiments_summary(
    project_name: str, workspace: Optional[str] = None
) -> Dict[str, Any]:
    """
    Get count and experiment summary in a specific project.

    Note: If you need to validate that a project exists before calling this function,
    use validate_project() instead of list_projects() for better performance.

    Args:
        project_name: Name of the project to count experiments in
        workspace: Workspace name (optional, uses default if not provided)

    Returns:
        Dictionary containing:
        - project_name: The name of the project that was counted
        - workspace: The workspace name where the project is located
        - experiment_count: Total number of experiments in the project
        - experiments: List of dictionaries with basic experiment details:
          - id: Unique experiment identifier
          - name: Human-readable experiment name
          - status: Current experiment state
          - created_at: Formatted timestamp when experiment was created
    """
    with get_comet_api() as api:
        # Determine target workspace
        if workspace:
            target_workspace = workspace
        else:
            target_workspace = get_default_workspace()

        # Get experiments for the specific project; could be paged
        experiments = api._get_project_experiments(
            target_workspace,
            project_name,
        )
        count = len(experiments) if experiments else 0
        for metadatum in experiments.values():
            return {
                "project_name": project_name,
                "workspace": target_workspace,
                "experiment_count": count,
                "experiments": (
                    [
                        {
                            "id": exp["experimentKey"],
                            "name": exp["experimentName"],
                            "status": _get_state(exp),
                            "created_at": format_datetime(exp["startTimeMillis"]),
                        }
                        for exp in experiments.values()
                    ]
                    if experiments
                    else []
                ),
            }


@_instrument_tool
def validate_project(
    project_name: str, workspace: Optional[str] = None
) -> Dict[str, Any]:
    """
    Lightweight validation to check if a project exists without listing all projects.
    This is much faster than list_projects() and should be used for validation purposes.

    Args:
        project_name: Name of the project to validate
        workspace: Workspace name (optional, will lookup the default workspace if not provided)

    Returns:
        Dictionary containing:
        - project_name: The name of the project that was validated
        - workspace: The workspace name where the project was searched
        - exists: Boolean indicating if the project exists
        - error: Error message if validation failed, None if successful
    """
    with get_comet_api() as api:
        try:
            # Determine target workspace
            if workspace:
                target_workspace = workspace
            else:
                target_workspace = get_default_workspace()

            # Try to get project details - this will fail if project doesn't exist
            project_details = api.get_project(target_workspace, project_name)

            return {
                "project_name": project_name,
                "workspace": target_workspace,
                "exists": True,
                "error": None,
            }
        except Exception as e:
            return {
                "project_name": project_name,
                "workspace": target_workspace,
                "exists": False,
                "error": str(e),
            }


@_instrument_tool
def get_experiment_summary(experiment_id: str) -> Dict[str, Any]:
    """
    Get a summary of experiment performance with final, minimum, and maximum
    metric values. Use this for performance comparison and final results analysis.

    The "best" value of a metric depends on its direction: for metrics where
    lower is better (e.g. loss, error, perplexity) use min_metrics; for metrics
    where higher is better (e.g. accuracy, F1, AUC) use max_metrics.

    Args:
        experiment_id: The ID of the experiment to retrieve summary for

    Returns:
        Dictionary containing:
        - id: Unique experiment identifier
        - name: Human-readable experiment name
        - status: Current experiment state
        - final_metrics: Dictionary of the last logged value of each metric
        - min_metrics: Dictionary of the minimum value of each metric during the run
          (None if not reported)
        - max_metrics: Dictionary of the maximum value of each metric during the run
          (None if not reported)
        - best_metrics: Deprecated; kept for backwards compatibility. Always the
          maximum value, which is NOT the best value for lower-is-better metrics
          such as loss. Prefer min_metrics / max_metrics.
        - created_at: Formatted timestamp when experiment was created
        - updated_at: Formatted timestamp when experiment was last updated
    """
    with get_comet_api() as api:
        experiment = api.get_experiment_by_key(experiment_id)

        if not experiment:
            raise Exception(f"Experiment with ID '{experiment_id}' not found.")

        final_metrics: Dict[str, Any] = {}
        min_metrics: Dict[str, Any] = {}
        max_metrics: Dict[str, Any] = {}
        best_metrics: Dict[str, Any] = {}

        metrics_summary = experiment.get_metrics_summary()
        if metrics_summary:
            for metric in metrics_summary:
                metric_name = metric["name"]
                final_metrics[metric_name] = metric.get("valueCurrent", 0)
                min_metrics[metric_name] = metric.get("valueMin")
                max_metrics[metric_name] = metric.get("valueMax")
                # Deprecated: unchanged legacy behavior for existing callers
                best_metrics[metric_name] = metric.get(
                    "valueMax", metric.get("valueCurrent", 0)
                )

        return {
            "id": experiment.id,
            "name": experiment.name,
            "status": experiment.get_state(),
            "final_metrics": final_metrics,
            "best_metrics": best_metrics,
            "min_metrics": min_metrics,
            "max_metrics": max_metrics,
            "created_at": format_datetime(experiment.start_server_timestamp),
            "updated_at": format_datetime(
                experiment.end_server_timestamp or experiment.start_server_timestamp
            ),
        }


@_instrument_tool
def get_experiment_training_progress(
    experiment_id: str, metric_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Get detailed training progress data for an experiment.
    ⚠️ WARNING: This is an EXPENSIVE operation that fetches ALL training data.
    Use ONLY when specifically analyzing learning curves, convergence patterns,
    or investigating overfitting/underfitting with step-by-step data.

    Args:
        experiment_id: The ID of the experiment to retrieve training progress for
        metric_names: Optional list of specific metric names to retrieve.
                     If None, retrieves all available metrics.

    Returns:
        Dictionary containing:
        - id: Unique experiment identifier
        - name: Human-readable experiment name
        - training_metrics: Dictionary mapping metric names to their training data:
          Each metric contains:
          - metric_name: The name of the metric
          - x_axis: The x-axis type used (steps, epochs, timestamps, or durations)
          - data: List of (x, y) coordinate pairs representing the metric values over time
        - available_metrics: List of all available metric names for this experiment
    """
    with get_comet_api() as api:
        experiment = api.get_experiment_by_key(experiment_id)

        if not experiment:
            raise Exception(f"Experiment with ID '{experiment_id}' not found.")

        # Get all available metrics if none specified
        if metric_names is None:
            metrics_summary = experiment.get_metrics_summary()
            metric_names = (
                [metric["name"] for metric in metrics_summary]
                if metrics_summary
                else []
            )

        # Get training data for specified metrics
        training_data = api.get_metrics_for_chart([experiment_id], metric_names)

        training_metrics = {}
        available_metrics = []

        if experiment_id in training_data and training_data[experiment_id]:
            experiment_data = training_data[experiment_id]

            if not experiment_data.get("empty", True):
                for metric in experiment_data.get("metrics", []):
                    metric_name = metric.get("metricName")
                    if metric_name in metric_names:
                        available_metrics.append(metric_name)

                        # Determine best x_axis to use
                        x_axis = None
                        for axis in ["steps", "epochs", "timestamps", "durations"]:
                            if axis in metric and metric[axis] is not None:
                                x_axis = axis
                                break

                        if x_axis:
                            x_values = metric[x_axis]
                            y_values = metric["values"]

                            # Convert timestamps to datetime objects if needed
                            if x_axis == "timestamps":
                                x_values = [
                                    datetime.fromtimestamp(val) for val in x_values
                                ]

                            training_metrics[metric_name] = {
                                "metric_name": metric_name,
                                "x_axis": x_axis,
                                "data": list(zip(x_values, y_values)),
                            }

        return {
            "id": experiment.id,
            "name": experiment.name,
            "training_metrics": training_metrics,
            "available_metrics": available_metrics,
        }


@_instrument_tool
def get_experiment_parameters(experiment_id: str) -> Dict[str, Any]:
    """
    Get experiment parameters and configuration settings.
    Use this for configuration analysis and hyperparameter investigation.

    Args:
        experiment_id: The ID of the experiment to retrieve parameters for

    Returns:
        Dictionary containing:
        - id: Unique experiment identifier
        - name: Human-readable experiment name
        - parameters: Dictionary mapping parameter names to their values
        - parameter_count: Total number of parameters found
    """
    with get_comet_api() as api:
        experiment = api.get_experiment_by_key(experiment_id)

        if not experiment:
            raise Exception(f"Experiment with ID '{experiment_id}' not found.")

        # Get parameters summary
        params_summary = experiment.get_parameters_summary()
        parameters = {}

        if params_summary:
            for param in params_summary:
                param_name = param["name"]
                param_value = param.get("valueCurrent", "")
                parameters[param_name] = param_value

        return {
            "id": experiment.id,
            "name": experiment.name,
            "parameters": parameters,
            "parameter_count": len(parameters),
        }


@_instrument_tool
def get_project_tags(
    workspace: Optional[str] = None,
    project_name: Optional[str] = None,
):
    """
    This function will return a list of tag texts that exist
    in this project.

    Args:
        workspace: Workspace name (optional, will lookup the default workspace name if not provided)
        project_name: Project name to filter experiments (optional, default is "general")

    Returns:
        A list of tag names.

    """
    with get_comet_api() as api:
        if workspace:
            target_workspace = workspace
        else:
            target_workspace = api.get_default_workspace()

        if project_name is None:
            project_name = "general"

        return [
            qv.rhs
            for qv in api.get_query_variables(target_workspace, project_name)
            if hasattr(qv, "rhs")
        ]


@_instrument_tool
def get_project_logged_item_names(
    workspace: Optional[str] = None,
    project_name: Optional[str] = None,
):
    """
    This function will return a list of named items that have been
    logged in this project.

    Args:
        workspace: Workspace name (optional, will lookup the default workspace name if not provided)
        project_name: Project name to filter experiments (optional, default is "general")

    Returns:
        A list of names.

    """
    with get_comet_api() as api:
        if workspace:
            target_workspace = workspace
        else:
            target_workspace = api.get_default_workspace()

        if project_name is None:
            project_name = "general"

        return [
            qv.name
            for qv in api.get_query_variables(target_workspace, project_name)
            if hasattr(qv, "name")
        ]


@_instrument_tool
def find_tagged_experiments(
    tag: str,
    workspace: Optional[str] = None,
    project_name: Optional[str] = None,
):
    """
    This function will find all experiments that are tagged with the text 'tag'.

    Args:
        tag: the text of the tag
        workspace: Workspace name (optional, will lookup the default workspace name if not provided)
        project_name: Project name to filter experiments (optional, default is "general")

    Returns:
        List containing matching unique experiment identifiers
    """
    with get_comet_api() as api:
        if workspace:
            target_workspace = workspace
        else:
            target_workspace = api.get_default_workspace()

        if project_name is None:
            project_name = "general"

        valid = validate_project(project_name, target_workspace)
        if valid["error"] is not None:
            return valid

        query = Tag(tag)
        experiments = _search_experiments(api, target_workspace, project_name, query)
        if experiments:
            return [experiment.id for experiment in experiments]
        else:
            return f"No experiments with the tag '{tag}' were found in workspace '{target_workspace}' and project '{project_name}'."


@_instrument_tool
def query_experiments(
    name: str,
    comparison: str,
    value: str,
    workspace: Optional[str] = None,
    project_name: Optional[str] = None,
):
    """
    This function will find all experiments that have a logged item named 'name'
    using comparison to compare with 'value'.

    Experiment name is logged as "Name".

    Args:
        name: the name of the logged item; use 'TYPE:name' to distinguish between names
            where 'TYPE' can be "Environment", "Metadata", "Metric", "Other",
            or "Parameter"
        comparison: can be any of "==", ">", ">=", "<", ">=", "!=", "contains",
            "endswith", or "startswith".
        value: the value to compare to the logged value; can be any value; special values are
            "true", "false", "none", or "datetime:ISO-FORMAT-DATETIME"
        workspace: Workspace name (optional, will lookup the default workspace name if not provided)
        project_name: Project name to filter experiments (optional, default is "general")

    Returns:
        List containing matching unique experiment identifiers
    """
    with get_comet_api() as api:
        if workspace:
            target_workspace = workspace
        else:
            target_workspace = api.get_default_workspace()

        if project_name is None:
            project_name = "general"

        valid = validate_project(project_name, target_workspace)
        if valid["error"] is not None:
            return valid

        results = get_project_logged_item_names(target_workspace, project_name)
        if not isinstance(results, list):
            return f"The name '{name}' was not found in workspace '{target_workspace}' and project '{project_name}'."

        query_variable, error = _resolve_query_variable(
            api, target_workspace, project_name, name
        )
        if error is not None:
            return error

        query = _create_query(query_variable, comparison, value)
        experiments = _search_experiments(api, target_workspace, project_name, query)
        if experiments:
            return [experiment.id for experiment in experiments]
        else:
            return f"No experiments matching this query were found in workspace '{target_workspace}' and project '{project_name}'."


SEARCH_PAGE_SIZE = 100


def _query_uses_or(query: Any) -> bool:
    """Return True if a comet_ml QueryExpression contains an OR anywhere.

    comet_ml rewrites NOT with De Morgan's laws, so ~(A & B) is an OR too.
    """
    if not isinstance(query, QueryExpression):
        return False
    if query.op == "|":
        return True
    return _query_uses_or(query.lhs) or _query_uses_or(query.rhs)


def _search_experiments(
    api: Any,
    workspace: str,
    project_name: str,
    query: Any,
    max_results: Optional[int] = None,
) -> List[Any]:
    """Return all experiments in a project that match a comet_ml query.

    Uses API.search() when the SDK and backend support it. search() returns
    one page at a time, so this reads pages until one comes back short (or
    max_results is reached). Without search(), falls back to API.query(),
    which does not support OR: it returns no experiments instead of raising,
    so raise here rather than give a wrong, empty answer.
    """
    if not SUPPORTS_PAGED_QUERIES:
        if _query_uses_or(query):
            raise ValueError(
                "OR queries need API.search(), which requires comet_ml 3.54.0 "
                "or later and a Comet backend that supports experiment search."
            )
        experiments = list(api.query(workspace, project_name, query) or [])
        return experiments[:max_results] if max_results else experiments

    experiments: List[Any] = []
    page = 1
    while True:
        batch = api.search(
            workspace, project_name, query, page=page, page_size=SEARCH_PAGE_SIZE
        )
        experiments.extend(batch or [])
        if max_results and len(experiments) >= max_results:
            return experiments[:max_results]
        if not batch or len(batch) < SEARCH_PAGE_SIZE:
            return experiments
        page += 1


def _resolve_query_variable(
    api: Any, workspace: str, project_name: str, name: str
) -> Tuple[Optional[Any], Optional[str]]:
    """Find the query variable for a logged item name.

    name may be "TYPE:name" (e.g. "Parameter:lr") to pick one type when the
    same name is logged as more than one type.

    Returns (query_variable, None) on success, or (None, error_message).
    """
    if ":" in name:
        query_type, name = name.split(":", 1)
        selected = [
            qv
            for qv in api.get_query_variables(workspace, project_name)
            if hasattr(qv, "name")
            and qv.name == name
            and qv.__class__.__name__.lower() == query_type.lower()
        ]
    else:
        selected = [
            qv
            for qv in api.get_query_variables(workspace, project_name)
            if hasattr(qv, "name") and qv.name == name
        ]

    if len(selected) == 0:
        return (
            None,
            f"No experiments matching this query were found in workspace '{workspace}' and project '{project_name}'.",
        )
    if len(selected) > 1:
        query_types = [qv.__class__.__name__ for qv in selected]
        return (
            None,
            f"The name '{name}' is associated with multiple logged types ({query_types}); please specify which one you want by using 'TYPE:{name}'",
        )
    return selected[0], None


# Name parts of metrics where a lower value is better. A part matches when it
# contains one of _LOWER_IS_BETTER_WORDS (e.g. "val_loss", "error_rate") or
# equals one of _LOWER_IS_BETTER_PARTS (e.g. "val_mse", but not "power").
_LOWER_IS_BETTER_WORDS = ("loss", "error", "perplexity", "distance")
_LOWER_IS_BETTER_PARTS = {"err", "mse", "mae", "rmse", "nll", "wer", "cer", "ppl"}

# How many experiments to ask get_metrics_for_chart about at once.
_RANK_CHUNK_SIZE = 100
_RANK_MAX_LIMIT = 50


def _lower_is_better(metric_name: str) -> bool:
    """Guess whether lower values of a metric are better from its name."""
    parts = [part for part in re.split(r"[^a-z0-9]+", metric_name.lower()) if part]
    return any(
        part in _LOWER_IS_BETTER_PARTS
        or any(word in part for word in _LOWER_IS_BETTER_WORDS)
        for part in parts
    )


def _number(value: Any) -> Optional[float]:
    """Return a metric value as a finite float, or None if it isn't one."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


@_instrument_tool
@cached(ttl_seconds=60)
def rank_experiments(
    project_name: str,
    metric_names: List[str],
    workspace: Optional[str] = None,
    sort_by: Optional[str] = None,
    direction: Optional[str] = "auto",
    parameter_names: Optional[List[str]] = None,
    experiment_ids: Optional[List[str]] = None,
    limit: Optional[int] = 10,
) -> Dict[str, Any]:
    """
    Rank all of a project's experiments by a metric in one call, and return
    the top ones with their metric values and parameters. Fast even for
    hundreds of experiments.

    Use this first for questions across many experiments: the best or worst
    runs, the top N, comparing runs by a metric, or which parameter values go
    with good results. Use the per-experiment tools only for details about a
    few of them. Look up the exact metric and parameter names first with
    get_project_logged_item_names.

    Args:
        project_name: The project whose experiments to rank
        metric_names: Metric names to return for each experiment
        workspace: Workspace name (optional, will lookup the default workspace if not provided)
        sort_by: The metric to rank by (optional, default is the first of metric_names)
        direction: "max" (higher is better), "min" (lower is better), or "auto"
            (the default: "min" for loss-, error- or perplexity-like names, else "max")
        parameter_names: Parameter names to return for each experiment (optional)
        experiment_ids: Rank only these experiments of the project (optional, default is all)
        limit: How many of the top experiments to return (default 10, at most 50)

    Returns:
        Dictionary containing:
        - workspace: The workspace of the project
        - project: The project that was ranked
        - sort_by: The metric the experiments were ranked by
        - direction: "min" or "max", the value of sort_by each experiment was ranked by
        - experiments_considered: How many experiments were looked at
        - experiments_with_metric: How many of them logged sort_by; the others are
          left out of the ranking, not counted as zero
        - experiments: The top experiments, best first, each with:
            - rank: 1 for the best
            - id: Unique experiment identifier
            - name: Human-readable experiment name
            - url: Link to the experiment in Comet
            - metrics: For each of metric_names (and sort_by) the experiment logged,
              a dictionary of last (the final value), min, max and points (how many
              values)
            - parameters: The requested parameters' values (missing if not logged)
    """
    if not metric_names:
        raise ValueError("metric_names must name at least one metric.")
    sort_by = sort_by or metric_names[0]
    direction = (direction or "auto").lower()
    if direction not in ("auto", "min", "max"):
        raise ValueError('direction must be "auto", "min" or "max".')
    if direction == "auto":
        direction = "min" if _lower_is_better(sort_by) else "max"
    limit = max(1, min(limit or 10, _RANK_MAX_LIMIT))
    metrics_to_get = list(metric_names)
    if sort_by not in metrics_to_get:
        metrics_to_get.append(sort_by)

    with get_comet_api() as api:
        target_workspace = workspace or get_default_workspace()
        project_experiments = (
            api._get_project_experiments(target_workspace, project_name) or {}
        )
        names = {
            key: metadata.get("experimentName")
            for key, metadata in project_experiments.items()
        }
        keys = list(experiment_ids) if experiment_ids else list(names)

        rows = []
        for start in range(0, len(keys), _RANK_CHUNK_SIZE):
            chunk = keys[start : start + _RANK_CHUNK_SIZE]
            results = (
                api.get_metrics_for_chart(
                    chunk, metrics_to_get, parameter_names or None, full=True
                )
                or {}
            )
            for key, result in results.items():
                metrics: Dict[str, Dict[str, Any]] = {}
                for series in result.get("metrics") or []:
                    values = [
                        number
                        for number in map(_number, series.get("values") or [])
                        if number is not None
                    ]
                    if values:
                        metrics[series.get("metricName")] = {
                            "last": values[-1],
                            "min": min(values),
                            "max": max(values),
                            "points": len(values),
                        }
                rows.append(
                    {
                        "id": key,
                        "name": names.get(key),
                        "url": f"{api.server_url}/{target_workspace}/{project_name}/{key}",
                        "metrics": metrics,
                        "parameters": result.get("params") or {},
                    }
                )

    ranked = [row for row in rows if sort_by in row["metrics"]]
    ranked.sort(
        key=lambda row: row["metrics"][sort_by][direction],
        reverse=direction == "max",
    )
    top = [{"rank": rank, **row} for rank, row in enumerate(ranked[:limit], start=1)]

    return {
        "workspace": target_workspace,
        "project": project_name,
        "sort_by": sort_by,
        "direction": direction,
        "experiments_considered": len(keys),
        "experiments_with_metric": len(ranked),
        "experiments": top,
    }


def _create_query(qv, comparison, value):
    # Convert values:
    if isinstance(value, str):
        if value.lower() == "true":
            value = 1
        elif value.lower() == "false":
            value = 0
        elif value.lower() == "none":
            value = None
        elif value.startswith("datetime:"):
            _, iso_format = value.split(":", 1)
            value = datetime.fromisoformat(iso_format)
        else:
            try:
                value = float(value)
            except ValueError:
                pass
    elif isinstance(value, bool):
        if value is True:
            value = 1
        elif value is False:
            value = 0

    # Create comparison:
    if comparison == "==":
        return qv == value
    elif comparison == "!=":
        return qv != value
    elif comparison == "<":
        return qv < value
    elif comparison == "<=":
        return qv <= value
    elif comparison == ">":
        return qv > value
    elif comparison == ">=":
        return qv >= value
    elif comparison.lower() == "contains":
        return qv.contains(value)
    elif comparison.lower() == "endswith":
        return qv.endsWith(value)
    elif comparison.lower() == "startswith":
        return qv.startsWith(value)
    else:
        raise Exception(f"Unknown comparison '{comparison}'")


def _get_cache_info() -> Dict[str, Any]:
    """
    Get information about the current cache state.

    Returns:
        Dictionary containing cache statistics and session information.
    """
    from comet_mcp.cache import get_cache_info

    return get_cache_info()


def _clear_cache(func_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Clear cache entries.

    Args:
        func_name: Optional function name to clear cache for. If None, clears all caches.

    Returns:
        Dictionary with operation status.
    """
    from comet_mcp.cache import cache_invalidate

    try:
        cache_invalidate(func_name)
        return {
            "status": "success",
            "message": f"Cache cleared for {'all functions' if func_name is None else func_name}",
            "func_name": func_name,
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Failed to clear cache: {str(e)}",
            "func_name": func_name,
        }


@_instrument_tool
def experiment_spreadsheet(
    workspace: Optional[str] = None,
    project_name: Optional[str] = None,
    experiment_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Export experiment details to a CSV file with workspace, project_name, experiment name,
    duration, metrics, and parameters. The CSV file is made available as an MCP resource
    that can be accessed without the LLM needing to process the data.

    Args:
        workspace: Workspace name (optional, uses default if not provided).
                   Ignored if experiment_keys is provided.
        project_name: Project name (optional, default is "general"). Ignored if experiment_keys is provided.
        experiment_keys: Optional list of experiment IDs. If provided, workspace and
                        project_name arguments are ignored and only these experiments
                        are exported.

    Returns:
        Dictionary containing:
        - status: "success" or "error"
        - message: Status message
        - resource_uri: URI of the generated CSV file resource (if successful)
        - filename: Name of the generated file
        - experiment_count: Number of experiments exported
    """
    try:
        with get_comet_api() as api:
            experiment_ids = []

            # If experiment_keys is provided, use those and ignore workspace/project_name
            if experiment_keys:
                experiment_ids = experiment_keys
            else:
                # Determine target workspace
                if workspace:
                    target_workspace = workspace
                else:
                    target_workspace = get_default_workspace()

                if project_name is None:
                    project_name = "general"

                # Validate project exists
                validation = validate_project(project_name, target_workspace)
                if not validation.get("exists", False):
                    return {
                        "status": "error",
                        "message": validation.get("error", "Project not found"),
                        "resource_uri": None,
                        "filename": None,
                        "experiment_count": 0,
                    }

                # Get all experiments for the project
                experiments_metadata = api._get_project_experiments(
                    target_workspace, project_name
                )
                if experiments_metadata:
                    experiment_ids = [
                        exp.get("experimentKey", "")
                        for exp in experiments_metadata.values()
                        if exp.get("experimentKey")
                    ]
                else:
                    experiment_ids = []

            if not experiment_ids:
                return {
                    "status": "error",
                    "message": "No experiments found to export",
                    "resource_uri": None,
                    "filename": None,
                    "experiment_count": 0,
                }

            # Prepare CSV data by fetching full experiment details
            csv_rows = []
            for exp_id in experiment_ids:
                try:
                    experiment = api.get_experiment_by_key(exp_id)
                    if not experiment:
                        continue

                    # Get workspace and project_name from experiment if available
                    exp_workspace = getattr(experiment, "workspace", None)
                    exp_project = getattr(experiment, "project_name", None)

                    # If not available from experiment object, try to extract from URL
                    if not exp_workspace or not exp_project:
                        try:
                            # URL format: https://www.comet.com/{workspace}/{project_name}/...
                            url = getattr(experiment, "url", "")
                            if url and "/" in url:
                                parts = url.split("/")
                                if len(parts) >= 4:
                                    # Find the workspace and project in the URL
                                    for i, part in enumerate(parts):
                                        if "comet.com" in part or "comet.ml" in part:
                                            if i + 2 < len(parts):
                                                exp_workspace = (
                                                    exp_workspace or parts[i + 1]
                                                )
                                                exp_project = (
                                                    exp_project or parts[i + 2]
                                                )
                                            break
                        except Exception:
                            pass

                    # If still not available and we have context, use it
                    if not exp_workspace and workspace:
                        exp_workspace = workspace
                    elif not exp_workspace:
                        exp_workspace = get_default_workspace()

                    if not exp_project and project_name:
                        exp_project = project_name

                    # Calculate duration
                    start_time = experiment.start_server_timestamp
                    end_time = experiment.end_server_timestamp or start_time
                    duration_seconds = None
                    if start_time and end_time:
                        # Check if timestamps are in milliseconds (> 1e12) or seconds
                        if start_time > 1e12 or end_time > 1e12:
                            # Timestamps are in milliseconds
                            duration_seconds = (end_time - start_time) / 1000.0
                        else:
                            # Timestamps are in seconds
                            duration_seconds = end_time - start_time

                    # Get metrics
                    metrics_summary = experiment.get_metrics_summary()
                    metrics_dict = {}
                    if metrics_summary:
                        for metric in metrics_summary:
                            metric_name = metric.get("name", "")
                            metric_value = metric.get("valueCurrent", 0)
                            if metric_name:
                                metrics_dict[metric_name] = metric_value

                    # Get parameters
                    params_summary = experiment.get_parameters_summary()
                    params_dict = {}
                    if params_summary:
                        for param in params_summary:
                            param_name = param.get("name", "")
                            param_value = param.get("valueCurrent", "")
                            if param_name:
                                params_dict[param_name] = param_value

                    # Create row
                    row = {
                        "workspace": exp_workspace or "",
                        "project_name": exp_project or "",
                        "experiment_name": experiment.name or "",
                        "duration_seconds": duration_seconds,
                        "metrics": json.dumps(metrics_dict) if metrics_dict else "",
                        "parameters": json.dumps(params_dict) if params_dict else "",
                    }
                    csv_rows.append(row)

                except Exception as e:
                    # Skip experiments that fail to load
                    continue

            # Generate CSV content
            if not csv_rows:
                return {
                    "status": "error",
                    "message": "No experiment data to export",
                    "resource_uri": None,
                    "filename": None,
                    "experiment_count": 0,
                }

            # Create CSV in memory
            output = io.StringIO()
            fieldnames = [
                "workspace",
                "project_name",
                "experiment_name",
                "duration_seconds",
                "metrics",
                "parameters",
            ]
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
            csv_content = output.getvalue()
            output.close()

            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if experiment_keys:
                filename = f"experiment_spreadsheet_{timestamp}.csv"
            else:
                safe_project = "".join(
                    c
                    for c in (project_name or "experiments")
                    if c.isalnum() or c in ("-", "_")
                )
                filename = f"experiment_spreadsheet_{safe_project}_{timestamp}.csv"

            # Register file as resource
            resource_manager = get_resource_manager()
            resource_uri = resource_manager.create_file(
                filename, csv_content.encode("utf-8")
            )

            # Get the actual file path
            file_path = resource_manager.get_file_path(resource_uri)

            return {
                "status": "success",
                "message": f"Exported {len(csv_rows)} experiments to CSV",
                "resource_uri": resource_uri,
                "filename": filename,
                "file_path": str(file_path) if file_path else None,
                "experiment_count": len(csv_rows),
            }

    except Exception as e:
        return {
            "status": "error",
            "message": f"Failed to export experiments: {str(e)}",
            "resource_uri": None,
            "filename": None,
            "experiment_count": 0,
        }


@_instrument_tool
@cached(ttl_seconds=60)
def get_experiment_assets(
    experiment_id: str,
    name_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """
    List assets logged to a Comet experiment, optionally filtered by partial name.
    Use this to discover what files have been logged — HTA traces, models, images,
    or other artifacts. Pass name_filter to narrow results (e.g. "hta_results").

    Args:
        experiment_id: The ID of the experiment
        name_filter: Optional substring to filter asset names (case-insensitive)

    Returns:
        Dictionary containing:
        - experiment_id: The experiment ID
        - assets: List of asset metadata with name, size, type, asset_id
        - count: Number of matching assets
    """
    with get_comet_api() as api:
        experiment = api.get_experiment_by_key(experiment_id)
        if not experiment:
            raise Exception(f"Experiment '{experiment_id}' not found.")

        asset_list = experiment.get_asset_list(asset_type="all") or []

        if name_filter:
            filter_lower = name_filter.lower()
            asset_list = [
                a
                for a in asset_list
                if filter_lower in (a.get("fileName") or "").lower()
            ]

        assets = [
            {
                "name": a.get("fileName", ""),
                "size": a.get("fileSize", 0),
                "type": a.get("type", ""),
                "asset_id": a.get("assetId", ""),
            }
            for a in asset_list
        ]

        return {
            "experiment_id": experiment_id,
            "assets": assets,
            "count": len(assets),
        }


@_instrument_tool
def analyze_experiment_asset(
    experiment_id: str,
    name_filter: str,
) -> Dict[str, Any]:
    """
    Download and analyze an experiment asset matched by partial name. Automatically
    applies specialized analysis based on asset type — for example, running
    HolisticTraceAnalysis on *_hta_results.json.gz files to diagnose GPU utilization,
    communication bottlenecks, and training stragglers in distributed runs.

    Use get_experiment_assets first to discover available asset names, then call
    this tool with a name_filter that uniquely identifies the asset you want.

    Args:
        experiment_id: The ID of the experiment
        name_filter: Substring to match against asset filenames (case-insensitive).
                     The first matching asset will be downloaded and analyzed.

    Returns:
        For HTA trace assets: when the asset is small enough, the raw trace JSON
        is returned directly (format "raw_trace"); otherwise a summary with
        temporal breakdown, comm/comp overlap, potential stragglers, and top GPU
        kernels by time.
        For unrecognized assets: basic metadata (name, size, type).
    """
    from comet_mcp.asset_handlers import get_handler

    with get_comet_api() as api:
        experiment = api.get_experiment_by_key(experiment_id)
        if not experiment:
            raise Exception(f"Experiment '{experiment_id}' not found.")

        asset_list = experiment.get_asset_list(asset_type="all") or []
        filter_lower = name_filter.lower()
        matching = [
            a for a in asset_list if filter_lower in (a.get("fileName") or "").lower()
        ]

        if not matching:
            return {
                "error": f"No asset matching '{name_filter}' found.",
                "available_assets": [a.get("fileName", "") for a in asset_list[:10]],
            }

        asset_meta = matching[0]
        asset_name: str = asset_meta.get("fileName", "")
        asset_id: str = asset_meta.get("assetId", "")

        handler = get_handler(asset_name)
        if handler is None:
            return {
                "asset_name": asset_name,
                "asset_id": asset_id,
                "size": asset_meta.get("fileSize", 0),
                "type": asset_meta.get("type", ""),
                "message": (
                    "No specialized handler for this asset type. "
                    "Raw metadata returned."
                ),
            }

        content = experiment.get_asset(asset_id, return_type="binary")
        if not isinstance(content, bytes):
            return {"error": f"Unexpected content type for asset '{asset_name}'."}

        return handler(content, asset_name)


# What panel code can rely on; shared by the JavaScript panel tools' docstrings.
_JS_PANEL_GUIDE = """
    A JavaScript panel runs in a sandboxed iframe with the Comet JS SDK. Its code
    defines one class extending Comet.Panel. The class must be named MyPanel;
    a class with any other name is not run and the panel stays blank:

        class MyPanel extends Comet.Panel {
          setup() {
            this.options = { metrics: ['loss'] };  // optional defaults
          }
          async draw(experimentKeys, projectId) {
            this.plot({ data: [], layout: {} });  // draw empty while loading
            const results = await this.api.experimentMetricsForChart(
              experimentKeys, this.options.metrics);
            const data = [];
            for (const key of Object.keys(results)) {
              for (const m of results[key].metrics) {
                data.push({
                  type: 'scatter', mode: 'lines',
                  name: results[key].experimentName || key,
                  x: m.steps, y: m.values,  // or m.epochs, m.timestamps, m.durations
                  line: { color: this.getColor(key) }
                });
              }
            }
            this.plot({ data, layout: {} });
          }
        }

    - draw() is called with the keys of the experiments shown on the dashboard.
    - this.api is the Comet JS SDK (e.g. experimentMetricsForChart,
      experimentParameters, experimentOther), authenticated with the project's
      token.
    - this.plot({data, layout}) hands a Plotly figure to the dashboard, which
      draws it like its built-in charts. Only the scatter (including lines),
      bar, box, violin and parcoords trace types are available, and Plotly
      itself (Plotly.newPlot etc.) cannot be called. The layout already has the
      dashboard's look, with no title or legend; add showlegend: true if needed.
    - A panel that never calls this.plot shows its own HTML instead, with
      document.getElementById('chart-mount') as the default container.
    - this.getColor(experimentKey) gives the experiment's dashboard color.
"""


def _views_module() -> Any:
    try:
        from comet_ml import views
    except ImportError:
        views = None
    if not hasattr(views, "javascript_panel"):
        raise Exception(
            "JavaScript panels need a newer comet_ml SDK, with "
            "comet_ml.views.javascript_panel; upgrade comet_ml."
        )
    return views


def _resolve_workspace(workspace: Optional[str]) -> str:
    return workspace if workspace else get_default_workspace()


def _find_view(api: Any, workspace: str, project_name: str, view_id: str) -> Any:
    for view in api.get_views(workspace, project_name):
        if view.template_id == view_id:
            return view
    raise Exception(
        f"View '{view_id}' not found in project '{workspace}/{project_name}'. "
        "Use list_views to find view ids."
    )


def _view_sections(view: Any) -> List[Dict[str, Any]]:
    """The sections of a project dashboard view, which live in v3."""
    if isinstance(view.v3, dict) and isinstance(view.v3.get("sections"), list):
        return view.v3["sections"]
    raise Exception(
        f"View '{view.name}' has no dashboard sections (it uses an older format) "
        "and cannot be edited here."
    )


def _find_panel(view: Any, chart_id: str) -> Dict[str, Any]:
    for section in _view_sections(view):
        for panel in section.get("panels", []):
            if panel.get("chartId") == chart_id:
                return panel
    raise Exception(
        f"Panel '{chart_id}' not found in view '{view.name}'. "
        "Use list_views to find panel ids."
    )


def _append_to_section(section: Dict[str, Any], panel: Dict[str, Any]) -> None:
    """Add a panel below a section's existing panels, one third of a row wide."""
    layout = section.setdefault("layout", [])
    bottom = max((item.get("y", 0) + item.get("h", 1) for item in layout), default=0)
    section.setdefault("panels", []).append(panel)
    layout.append(
        {
            "i": panel["chartId"],
            "x": 0,
            "y": bottom,
            "w": 2,
            "h": 1,
            "minW": 2,
            "maxH": 3,
            "moved": False,
            "static": False,
        }
    )


@_instrument_tool
def list_views(project_name: str, workspace: Optional[str] = None) -> Dict[str, Any]:
    """
    List the saved dashboard views of a project, with each view's sections and
    panels. Use this to find the view_id and chart_id values that
    create_javascript_panel, get_javascript_panel, update_javascript_panel and
    get_python_panel take.

    Args:
        project_name: The name of the project
        workspace: The workspace name (defaults to the default workspace)

    Returns:
        Dictionary containing:
        - workspace, project_name
        - views: List of views, each with view_id, name, and sections; each
          section has a title and its panels (chart_id, type, name)
    """
    with get_comet_api() as api:
        target_workspace = _resolve_workspace(workspace)
        views = api.get_views(target_workspace, project_name)

        results = []
        for view in views:
            sections = []
            if isinstance(view.v3, dict):
                for section in view.v3.get("sections") or []:
                    sections.append(
                        {
                            "title": section.get("title", ""),
                            "panels": [
                                {
                                    "chart_id": panel.get("chartId", ""),
                                    "type": panel.get("chartType", ""),
                                    "name": panel.get("chartName")
                                    or panel.get("instanceName")
                                    or "",
                                }
                                for panel in section.get("panels", [])
                            ],
                        }
                    )
            results.append(
                {"view_id": view.template_id, "name": view.name, "sections": sections}
            )

        return {
            "workspace": target_workspace,
            "project_name": project_name,
            "views": results,
        }


@_instrument_tool
def get_javascript_panel(
    project_name: str,
    view_id: str,
    chart_id: str,
    workspace: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Read the code, HTML, CSS and resources of a JavaScript panel on a project
    dashboard view. Use list_views to find the view_id and chart_id.

    Args:
        project_name: The name of the project
        view_id: The id of the view holding the panel
        chart_id: The id of the JavaScript panel
        workspace: The workspace name (defaults to the default workspace)

    Returns:
        Dictionary containing view_id, chart_id, name, code, html, css and
        resources (a list of {"url", "type"})
    """
    with get_comet_api() as api:
        target_workspace = _resolve_workspace(workspace)
        view = _find_view(api, target_workspace, project_name, view_id)
        panel = _find_panel(view, chart_id)
        if panel.get("chartType") != "javascript":
            raise Exception(
                f"Panel '{chart_id}' is a '{panel.get('chartType')}' panel, "
                "not a JavaScript panel."
            )
        code = panel.get("code") or {}
        return {
            "view_id": view_id,
            "chart_id": chart_id,
            "name": panel.get("chartName", ""),
            "code": code.get("code", ""),
            "html": code.get("html", ""),
            "css": code.get("css", ""),
            "resources": code.get("resources", []),
        }


@_instrument_tool
def get_python_panel(
    project_name: str,
    view_id: str,
    chart_id: str,
    workspace: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Read the Python source of a Python panel on a project dashboard view. The
    code is returned as text and is not run. Use list_views to find the view_id
    and chart_id.

    To move a Python panel to JavaScript, read its code here, write a
    Comet.Panel class that draws the same thing, and add it to the same view
    with create_javascript_panel. The Python panel is left in place.

    Args:
        project_name: The name of the project
        view_id: The id of the view holding the panel
        chart_id: The id of the Python panel
        workspace: The workspace name (defaults to the default workspace)

    Returns:
        Dictionary containing view_id, chart_id, name and code
    """
    with get_comet_api() as api:
        target_workspace = _resolve_workspace(workspace)
        view = _find_view(api, target_workspace, project_name, view_id)
        panel = _find_panel(view, chart_id)
        if panel.get("chartType") != "python":
            raise Exception(
                f"Panel '{chart_id}' is a '{panel.get('chartType')}' panel, "
                "not a Python panel."
            )
        code = panel.get("code")
        if not code:
            try:
                code = _stored_python_panel_code(
                    api, panel.get("templateId"), panel.get("revisionId")
                )
            except Exception as error:
                raise Exception(
                    f"Could not read the code of Python panel '{chart_id}': "
                    f"{error}. Ask the user to open the panel's editor in Comet "
                    "and paste the code."
                ) from error
        return {
            "view_id": view_id,
            "chart_id": chart_id,
            "name": panel.get("chartName", ""),
            "code": code,
        }


def _stored_python_panel_code(
    api: Any, template_id: Optional[str], revision_id: Optional[str]
) -> str:
    """The code a view's Python panel points to, kept outside the view."""
    if not template_id:
        raise Exception("the panel has no code and no template")
    if not revision_id:
        # A Panel library panel, referenced by its template alone.
        return api.get_code_panel_source(template_id)
    # A panel made in the UI editor; its revisions are not part of the REST v2 API.
    client = api._client
    revision = client.get_from_endpoint(
        f"code-panels/templates/{template_id}/revisions/{revision_id}",
        None,
        alternate_base_url=client.server_url.rstrip("/") + "/api/",
    )
    return revision["code"]


@_instrument_tool
def create_javascript_panel(
    project_name: str,
    code: str,
    panel_name: str = "JavaScript panel",
    view_id: Optional[str] = None,
    view_name: Optional[str] = None,
    section_title: Optional[str] = None,
    html: Optional[str] = None,
    css: Optional[str] = None,
    resources: Optional[List[Dict[str, str]]] = None,
    workspace: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Create a JavaScript panel on a project dashboard. With view_id, the panel is
    added to that existing view; otherwise a new view is created holding just
    this panel.
    {guide}
    Args:
        project_name: The name of the project
        code: The panel's JavaScript, defining a Comet.Panel subclass
        panel_name: The panel's title
        view_id: An existing view to add the panel to (see list_views); if omitted, a new view is created
        view_name: The name of the new view (defaults to panel_name); ignored with view_id
        section_title: The section to put the panel in; in an existing view, the section with this title (created if missing), else the view's first section
        html: The panel's HTML (defaults to <div id="chart-mount"></div>)
        css: The panel's CSS
        resources: Extra scripts and stylesheets to load before the code, each {{"url": ..., "type": "script" or "stylesheet"}}
        workspace: The workspace name (defaults to the default workspace)

    Returns:
        Dictionary containing status, view_id, view_name, chart_id and section
    """
    views = _views_module()
    panel_kwargs: Dict[str, Any] = {"name": panel_name}
    if html is not None:
        panel_kwargs["html"] = html
    if css is not None:
        panel_kwargs["css"] = css
    if resources:
        panel_kwargs["resources"] = resources
    panel = views.javascript_panel(code, **panel_kwargs)

    with get_comet_api() as api:
        target_workspace = _resolve_workspace(workspace)

        if view_id:
            view = _find_view(api, target_workspace, project_name, view_id)
            sections = _view_sections(view)
            if section_title:
                section = next(
                    (s for s in sections if s.get("title") == section_title), None
                )
            else:
                section = sections[0] if sections else None
            if section is None:
                section = views.Section(section_title or "JavaScript panels").to_dict()
                sections.append(section)
            _append_to_section(section, panel)
            saved = api.update_view(target_workspace, project_name, view)
        else:
            view = views.build_view(
                view_name or panel_name,
                sections=[views.Section(section_title or "JavaScript panels", [panel])],
            )
            section = view.v3["sections"][0]
            saved = api.create_view(target_workspace, project_name, view)

        if saved is None:
            raise Exception("Comet did not save the view.")

        return {
            "status": "created",
            "workspace": target_workspace,
            "project_name": project_name,
            "view_id": saved.template_id,
            "view_name": saved.name,
            "chart_id": panel["chartId"],
            "section": section["title"],
        }


@_instrument_tool
def update_javascript_panel(
    project_name: str,
    view_id: str,
    chart_id: str,
    code: Optional[str] = None,
    html: Optional[str] = None,
    css: Optional[str] = None,
    resources: Optional[List[Dict[str, str]]] = None,
    panel_name: Optional[str] = None,
    workspace: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Change a JavaScript panel on a project dashboard view in place. Only the
    fields given are changed. Use get_javascript_panel to read the current code
    first.
    {guide}
    Args:
        project_name: The name of the project
        view_id: The id of the view holding the panel
        chart_id: The id of the JavaScript panel
        code: The new JavaScript
        html: The new HTML
        css: The new CSS
        resources: The new list of scripts and stylesheets, each {{"url": ..., "type": "script" or "stylesheet"}}, replacing the old list
        panel_name: The new title
        workspace: The workspace name (defaults to the default workspace)

    Returns:
        Dictionary containing status, view_id, chart_id and the fields changed
    """
    views = _views_module()

    with get_comet_api() as api:
        target_workspace = _resolve_workspace(workspace)
        view = _find_view(api, target_workspace, project_name, view_id)
        panel = _find_panel(view, chart_id)
        if panel.get("chartType") != "javascript":
            raise Exception(
                f"Panel '{chart_id}' is a '{panel.get('chartType')}' panel, "
                "not a JavaScript panel."
            )

        old = panel.get("code") or {}
        # Rebuilt with the factory so the new fields are checked the same way.
        rebuilt = views.javascript_panel(
            code if code is not None else old.get("code", ""),
            html=html if html is not None else old.get("html", ""),
            css=css if css is not None else old.get("css", ""),
            resources=resources if resources is not None else old.get("resources", []),
        )
        panel["code"] = rebuilt["code"]
        if panel_name is not None:
            panel["chartName"] = panel_name

        changed = [
            name
            for name, value in (
                ("code", code),
                ("html", html),
                ("css", css),
                ("resources", resources),
                ("panel_name", panel_name),
            )
            if value is not None
        ]

        saved = api.update_view(target_workspace, project_name, view)
        if saved is None:
            raise Exception("Comet did not save the view.")

        return {
            "status": "updated",
            "workspace": target_workspace,
            "project_name": project_name,
            "view_id": view_id,
            "chart_id": chart_id,
            "changed": changed,
        }


for _func in (create_javascript_panel, update_javascript_panel):
    _func.__doc__ = (_func.__doc__ or "").format(guide=_JS_PANEL_GUIDE)


def _initialize():
    from comet_mcp.session import initialize_session

    initialize_session()
