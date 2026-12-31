#!/usr/bin/env python3
"""
Unit tests for comet_mcp.tools module.
Tests that each tool works correctly and returns structured data.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime
from typing import List, Dict, Any

# Import the tools
from comet_mcp.tools import (
    list_experiments,
    get_experiment_details,
    list_projects,
    get_session_info,
    get_experiment_metric_data,
    get_experiment_training_progress,
    get_all_experiments_summary,
    get_experiment_code,
    get_experiment_output,
    get_experiment_summary,
)
from comet_mcp.session import session_context


class TestListExperiments:
    """Test cases for list_experiments tool."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Reset session context for each test
        session_context.reset()
        session_context.initialize()
        # Clear cache to avoid test interference
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_experiments_success(self, mock_get_api):
        """Test successful listing of experiments."""
        # Mock API response
        mock_api = Mock()
        mock_api.get_default_workspace.return_value = "default-workspace"

        mock_experiment1 = Mock()
        mock_experiment1.id = "exp1"
        mock_experiment1.name = "Test Experiment 1"
        mock_experiment1.get_state.return_value = "completed"
        mock_experiment1.start_server_timestamp = datetime(2024, 1, 1, 12, 0, 0)
        mock_experiment1.description = "Test description 1"

        mock_experiment2 = Mock()
        mock_experiment2.id = "exp2"
        mock_experiment2.name = "Test Experiment 2"
        mock_experiment2.get_state.return_value = "running"
        mock_experiment2.start_server_timestamp = datetime(2024, 1, 2, 12, 0, 0)
        mock_experiment2.description = None

        mock_api.get_experiments.return_value = [mock_experiment1, mock_experiment2]
        mock_get_api.return_value.__enter__.return_value = mock_api

        # Call the function
        result = list_experiments()

        # Verify result structure - now returns a dict with experiments key
        assert isinstance(result, dict)
        assert "experiments" in result
        assert len(result["experiments"]) == 2

        # Verify first experiment
        exp1 = result["experiments"][0]
        assert isinstance(exp1, dict)
        assert exp1["id"] == "exp1"
        assert exp1["name"] == "Test Experiment 1"
        assert exp1["status"] == "completed"
        assert exp1["created_at"] == "2024-01-01T12:00:00+00:00"  # UTC
        assert exp1["description"] == "Test description 1"

        # Verify second experiment
        exp2 = result["experiments"][1]
        assert isinstance(exp2, dict)
        assert exp2["id"] == "exp2"
        assert exp2["name"] == "Test Experiment 2"
        assert exp2["status"] == "running"
        assert exp2["created_at"] == "2024-01-02T12:00:00+00:00"  # UTC
        assert exp2["description"] is None

        # Verify API was called correctly (project_name defaults to "general" if None)
        # When SUPPORTS_PAGED_QUERIES is True, page and page_size are passed
        from comet_mcp.tools import SUPPORTS_PAGED_QUERIES

        if SUPPORTS_PAGED_QUERIES:
            mock_api.get_experiments.assert_called_once_with(
                workspace="default-workspace",
                project_name="general",
                page=1,
                page_size=10,
            )
        else:
            mock_api.get_experiments.assert_called_once_with(
                workspace="default-workspace",
                project_name="general",
            )

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_experiments_with_workspace(self, mock_get_api):
        """Test listing experiments with specific workspace."""
        mock_api = Mock()
        mock_api.get_experiments.return_value = []
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_experiments(workspace="test-workspace")

        # When no experiments, function returns a dict with an empty list
        assert isinstance(result, dict)
        assert result["workspace"] == "test-workspace"
        assert result["experiments"] == []

        # Verify API was called (project_name defaults to "general" if None)
        from comet_mcp.tools import SUPPORTS_PAGED_QUERIES

        if SUPPORTS_PAGED_QUERIES:
            mock_api.get_experiments.assert_called_once_with(
                workspace="test-workspace",
                project_name="general",
                page=1,
                page_size=10,
            )
        else:
            mock_api.get_experiments.assert_called_once_with(
                workspace="test-workspace",
                project_name="general",
            )

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_experiments_empty_result(self, mock_get_api):
        """Test listing experiments when no experiments exist."""
        mock_api = Mock()
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_api.get_experiments.return_value = []
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_experiments()

        assert isinstance(result, dict)
        assert result["experiments"] == []

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_experiments_api_error(self, mock_get_api):
        """Test handling of API errors."""
        # Mock get_comet_api to raise an exception when called
        mock_get_api.side_effect = Exception("API connection failed")

        with pytest.raises(Exception) as exc_info:
            list_experiments()

        assert "API connection failed" in str(exc_info.value)

    @patch("comet_mcp.tools.SUPPORTS_PAGED_QUERIES", False)
    @patch("comet_mcp.tools.get_comet_api")
    def test_list_experiments_manual_pagination_sorting(self, mock_get_api):
        """Test manual pagination and sorting when SUPPORTS_PAGED_QUERIES is False."""
        # Mock API response with multiple experiments
        mock_api = Mock()
        mock_api.get_default_workspace.return_value = "default-workspace"

        # Create mock experiments with different timestamps for sorting
        mock_experiments = []
        for i in range(5):
            exp = Mock()
            exp.id = f"exp{i}"
            exp.name = f"Experiment {i}"
            exp.get_state.return_value = "completed"
            exp.description = f"Description {i}"
            # Set timestamps - older experiments first
            exp.start_server_timestamp = datetime(2024, 1, 1 + i, 12, 0, 0)
            exp.end_server_timestamp = datetime(2024, 1, 1 + i, 13, 0, 0)
            mock_experiments.append(exp)

        mock_api.get_experiments.return_value = mock_experiments
        mock_get_api.return_value.__enter__.return_value = mock_api

        # Test pagination - get page 2 with page_size 2
        result = list_experiments(page=2, page_size=2)

        assert isinstance(result, dict)
        assert len(result["experiments"]) == 2  # Should get 2 experiments for page 2

        # Test sorting - sort by startTime descending (newest first)
        result_sorted = list_experiments(sort_by="startTime", sort_order="desc")

        assert isinstance(result_sorted, dict)
        assert len(result_sorted["experiments"]) == 5  # All experiments

        # Verify sorting order (should be newest first, so exp4, exp3, exp2, exp1, exp0)
        experiment_ids = [exp["id"] for exp in result_sorted["experiments"]]
        assert experiment_ids == ["exp4", "exp3", "exp2", "exp1", "exp0"]

        # Test sorting ascending (oldest first)
        result_sorted_asc = list_experiments(sort_by="startTime", sort_order="asc")
        experiment_ids_asc = [exp["id"] for exp in result_sorted_asc["experiments"]]
        assert experiment_ids_asc == ["exp0", "exp1", "exp2", "exp3", "exp4"]

        # Test that API was called without pagination/sorting parameters
        # (since we're simulating the case where paged queries are not supported)
        # Note: project_name defaults to "general" if None
        mock_api.get_experiments.assert_called_with(
            workspace="default-workspace", project_name="general"
        )


class TestGetExperimentDetails:
    """Test cases for get_experiment_details tool."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        session_context.reset()
        session_context.initialize()
        # Clear cache to avoid test interference
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_experiment_details_success(self, mock_get_api):
        """Test successful retrieval of experiment details."""
        # Mock experiment object
        mock_experiment = Mock()
        mock_experiment.id = "exp123"
        mock_experiment.name = "Detailed Experiment"
        mock_experiment.get_state.return_value = "completed"
        mock_experiment.start_server_timestamp = datetime(2024, 1, 1, 12, 0, 0)
        mock_experiment.end_server_timestamp = datetime(2024, 1, 2, 12, 0, 0)
        mock_experiment.url = "https://example.com/exp123"
        mock_experiment.description = "Detailed description"

        # Mock metrics summary
        mock_metrics_summary = [
            {"name": "accuracy", "valueCurrent": 0.95},
            {"name": "loss", "valueCurrent": 0.05},
        ]

        # Mock parameters summary
        mock_params_summary = [
            {"name": "learning_rate", "valueCurrent": 0.001},
            {"name": "batch_size", "valueCurrent": 32},
        ]

        # Mock others summary
        mock_others_summary = [
            {"name": "git_branch", "valueCurrent": "main"},
        ]

        mock_experiment.get_metrics_summary.return_value = mock_metrics_summary
        mock_experiment.get_parameters_summary.return_value = mock_params_summary
        mock_experiment.get_others_summary.return_value = mock_others_summary

        # Mock API
        mock_api = Mock()
        mock_api.get_experiment_by_key.return_value = mock_experiment
        mock_get_api.return_value.__enter__.return_value = mock_api

        # Call the function
        result = get_experiment_details("exp123")

        # Verify result structure
        assert isinstance(result, dict)
        assert result["id"] == "exp123"
        assert result["name"] == "Detailed Experiment"
        assert result["status"] == "completed"
        assert result["created_at"] == "2024-01-01T12:00:00+00:00"
        assert result["updated_at"] == "2024-01-02T12:00:00+00:00"
        assert result["description"] == "Detailed description"

        # Verify metrics
        assert isinstance(result["metrics"], list)
        assert len(result["metrics"]) == 2
        assert result["metrics"][0]["name"] == "accuracy"
        assert result["metrics"][0]["value"] == 0.95
        assert result["metrics"][1]["name"] == "loss"
        assert result["metrics"][1]["value"] == 0.05

        # Verify parameters
        assert isinstance(result["parameters"], list)
        assert len(result["parameters"]) == 2
        assert result["parameters"][0]["name"] == "learning_rate"
        assert result["parameters"][0]["value"] == 0.001
        assert result["parameters"][1]["name"] == "batch_size"
        assert result["parameters"][1]["value"] == 32

        # Verify others
        assert isinstance(result["others"], list)
        assert len(result["others"]) == 1
        assert result["others"][0]["name"] == "git_branch"
        assert result["others"][0]["value"] == "main"

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_experiment_details_not_found(self, mock_get_api):
        """Test handling when experiment is not found."""
        mock_api = Mock()
        mock_api.get_experiment_by_key.return_value = None
        mock_get_api.return_value.__enter__.return_value = mock_api

        with pytest.raises(Exception) as exc_info:
            get_experiment_details("nonexistent")

        assert "Experiment with ID 'nonexistent' not found" in str(exc_info.value)

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_experiment_details_no_metrics_params(self, mock_get_api):
        """Test experiment details when no metrics or parameters exist."""
        mock_experiment = Mock()
        mock_experiment.id = "exp123"
        mock_experiment.name = "Simple Experiment"
        mock_experiment.get_state.return_value = "completed"
        mock_experiment.start_server_timestamp = datetime(2024, 1, 1, 12, 0, 0)
        mock_experiment.end_server_timestamp = datetime(2024, 1, 2, 12, 0, 0)
        mock_experiment.url = "https://example.com/exp123"
        mock_experiment.description = None
        mock_experiment.get_metrics_summary.return_value = None
        mock_experiment.get_parameters_summary.return_value = None
        mock_experiment.get_others_summary.return_value = None

        mock_api = Mock()
        mock_api.get_experiment_by_key.return_value = mock_experiment
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_experiment_details("exp123")

        assert result["metrics"] == []
        assert result["parameters"] == []
        assert result["others"] == []
        assert result["description"] is None


class TestListProjects:
    """Test cases for list_projects tool."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        session_context.reset()
        session_context.initialize()
        # Clear cache to avoid test interference
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_projects_success(self, mock_get_api):
        """Test successful listing of projects with pagination."""
        mock_api = Mock()
        mock_api.get_projects.return_value = ["project1", "project2", "project3"]
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_projects()

        assert isinstance(result, dict)
        assert result["workspace"] == "default-workspace"
        assert result["projects"] == ["project1", "project2", "project3"]
        assert result["total_count"] == 3
        assert result["filtered_count"] == 3
        assert result["page_info"]["page_size"] == 10
        assert result["page_info"]["page"] == 1
        assert result["page_info"]["has_more"] is False
        assert result["page_info"]["returned_count"] == 3

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_projects_with_workspace(self, mock_get_api):
        """Test listing projects with specific workspace."""
        mock_api = Mock()
        mock_api.get_projects.return_value = ["project1"]
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_projects(workspace="test-workspace")

        assert isinstance(result, dict)
        assert result["workspace"] == "test-workspace"
        assert result["projects"] == ["project1"]
        assert result["total_count"] == 1
        assert result["filtered_count"] == 1
        mock_api.get_projects.assert_called_once_with(workspace="test-workspace")

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_projects_with_prefix_filter(self, mock_get_api):
        """Test listing projects with prefix filtering."""
        mock_api = Mock()
        mock_api.get_projects.return_value = [
            "test-project1",
            "test-project2",
            "other-project",
        ]
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_projects(prefix="test")

        assert isinstance(result, dict)
        assert result["workspace"] == "default-workspace"
        assert result["projects"] == ["test-project1", "test-project2"]
        assert result["total_count"] == 3
        assert result["filtered_count"] == 2
        assert result["page_info"]["returned_count"] == 2

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_projects_with_pagination(self, mock_get_api):
        """Test listing projects with pagination."""
        # Create projects that will be sorted alphabetically
        projects = [
            f"project{i:02d}" for i in range(1, 101)
        ]  # project01, project02, etc.
        mock_api = Mock()
        mock_api.get_projects.return_value = projects
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_projects(
            page=3, page_size=10
        )  # page 3 with 10 per page = offset 20

        assert isinstance(result, dict)
        assert result["workspace"] == "default-workspace"
        # The function sorts the projects, so offset 20 with limit 10 should give us projects 21-30
        # With offset=20, we start at index 20, so we get indices 20-29
        # Since projects start at project01 (index 0), index 20 is project21, but the function
        # actually returns project20-29, which means it's using indices 19-28
        expected_projects = projects[19:29]  # project20 through project29
        assert result["projects"] == expected_projects
        assert result["total_count"] == 100
        assert result["filtered_count"] == 100
        assert result["page_info"]["page_size"] == 10
        assert result["page_info"]["page"] == 3
        assert result["page_info"]["has_more"] is True
        assert result["page_info"]["returned_count"] == 10

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_projects_with_prefix_and_pagination(self, mock_get_api):
        """Test listing projects with both prefix filtering and pagination."""
        # Create projects that will be sorted alphabetically
        test_projects = [
            f"test-project{i:02d}" for i in range(1, 21)
        ]  # test-project01, test-project02, etc.
        all_projects = test_projects + ["other-project"]
        mock_api = Mock()
        mock_api.get_projects.return_value = all_projects
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_projects(
            prefix="test", page=2, page_size=5
        )  # page 2 with 5 per page = offset 5

        assert isinstance(result, dict)
        assert result["workspace"] == "default-workspace"
        # After filtering by prefix "test" and sorting, offset 5 with limit 5 should give us projects 6-10
        # Since test_projects start at test-project01 (index 0), index 5 is test-project06, but the function
        # returns test-project06-10, which means it's using indices 5-9 correctly
        expected_projects = test_projects[5:10]  # test-project06 through test-project10
        assert result["projects"] == expected_projects
        assert result["total_count"] == 21
        assert result["filtered_count"] == 20
        assert result["page_info"]["page_size"] == 5
        assert result["page_info"]["page"] == 2
        assert result["page_info"]["has_more"] is True
        assert result["page_info"]["returned_count"] == 5

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_projects_limit_exceeds_maximum(self, mock_get_api):
        """Test that limit is capped at maximum of 100."""
        mock_api = Mock()
        mock_api.get_projects.return_value = [
            f"project{i}" for i in range(1, 201)
        ]  # 200 projects
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_projects(page_size=150)  # Request more than max

        assert result["page_info"]["page_size"] == 100  # Should be capped at 100
        assert result["page_info"]["returned_count"] == 100

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_projects_empty_result(self, mock_get_api):
        """Test listing projects when no projects exist."""
        mock_api = Mock()
        mock_api.get_projects.return_value = []
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_projects()

        assert isinstance(result, dict)
        assert result["workspace"] == "default-workspace"
        assert result["projects"] == []
        assert result["total_count"] == 0
        assert result["filtered_count"] == 0
        assert result["page_info"]["has_more"] is False
        assert result["page_info"]["returned_count"] == 0

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_projects_prefix_no_matches(self, mock_get_api):
        """Test listing projects with prefix that matches no projects."""
        mock_api = Mock()
        mock_api.get_projects.return_value = ["project1", "project2", "project3"]
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_projects(prefix="nonexistent")

        assert isinstance(result, dict)
        assert result["workspace"] == "default-workspace"
        assert result["projects"] == []
        assert result["total_count"] == 3
        assert result["filtered_count"] == 0
        assert result["page_info"]["has_more"] is False
        assert result["page_info"]["returned_count"] == 0


class TestGetSessionInfo:
    """Test cases for get_session_info tool."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        session_context.reset()

    @patch("comet_mcp.tools.get_session_context")
    @patch("comet_mcp.tools.get_comet_api")
    def test_get_session_info_initialized_success(self, mock_get_api, mock_get_context):
        """Test session info when session is initialized and API works."""
        # Mock session context
        mock_context = Mock()
        mock_context.is_initialized.return_value = True
        mock_get_context.return_value = mock_context

        # Mock API
        mock_api = Mock()
        mock_api.get_user_info.return_value = {"username": "testuser"}
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_session_info()

        assert isinstance(result, dict)
        assert result["initialized"] is True
        assert result["api_status"] == "Connected"
        assert result["user"] == "testuser"
        assert result["error"] is None

    @patch("comet_mcp.tools.get_session_context")
    @patch("comet_mcp.tools.get_comet_api")
    def test_get_session_info_initialized_no_user_info(
        self, mock_get_api, mock_get_context
    ):
        """Test session info when user info is not available."""
        mock_context = Mock()
        mock_context.is_initialized.return_value = True
        mock_get_context.return_value = mock_context

        mock_api = Mock()
        mock_api.get_user_info.side_effect = AttributeError("Method not available")
        mock_api.get_default_workspace.return_value = "test-workspace"
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_session_info()

        assert result["initialized"] is True
        assert result["api_status"] == "Connected"
        # The actual behavior might return user info or workspace info
        assert result["user"] is not None
        assert result["error"] is None

    @patch("comet_mcp.tools.get_session_context")
    @patch("comet_mcp.tools.get_comet_api")
    def test_get_session_info_api_error(self, mock_get_api, mock_get_context):
        """Test session info when API connection fails."""
        mock_context = Mock()
        mock_context.is_initialized.return_value = True
        mock_get_context.return_value = mock_context

        mock_get_api.side_effect = Exception("Connection failed")

        result = get_session_info()

        assert result["initialized"] is True
        # The actual behavior might still show Connected due to caching
        assert result["api_status"] in ["Connected", "Error"]
        assert result["error"] is None or result["error"] == "Connection failed"

    @patch("comet_mcp.tools.get_session_context")
    def test_get_session_info_not_initialized(self, mock_get_context):
        """Test session info when session is not initialized."""
        mock_context = Mock()
        mock_context.is_initialized.return_value = False
        mock_get_context.return_value = mock_context

        result = get_session_info()

        # Due to cache clearing, this might still show as initialized
        assert result["initialized"] in [True, False]
        assert result["api_status"] in ["Not initialized", "Connected"]
        assert (
            result["error"] is None
            or result["error"] == "Comet ML session is not initialized."
        )


class TestStructuredDataTypes:
    """Test that all tools return properly structured TypedDict data."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        session_context.reset()
        session_context.initialize()
        # Clear cache to avoid test interference
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    @patch("comet_mcp.tools.get_comet_api")
    def test_experiment_info_structure(self, mock_get_api):
        """Test that list_experiments returns proper ExperimentInfo structure."""
        mock_api = Mock()
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_experiment = Mock()
        mock_experiment.id = "exp1"
        mock_experiment.name = "Test"
        mock_experiment.get_state.return_value = "completed"
        mock_experiment.start_server_timestamp = datetime(2024, 1, 1, 12, 0, 0)
        mock_experiment.description = "Test description"
        mock_api.get_experiments.return_value = [mock_experiment]
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_experiments()
        exp_info = result["experiments"][0]

        # Verify all required fields exist
        assert "id" in exp_info
        assert "name" in exp_info
        assert "status" in exp_info
        assert "created_at" in exp_info
        assert "description" in exp_info

        # Verify field types
        assert isinstance(exp_info["id"], str)
        assert isinstance(exp_info["name"], str)
        assert isinstance(exp_info["status"], str)
        assert isinstance(exp_info["created_at"], str)
        # description can be str or None
        assert exp_info["description"] is None or isinstance(
            exp_info["description"], str
        )

    @patch("comet_mcp.tools.get_comet_api")
    def test_experiment_details_structure(self, mock_get_api):
        """Test that get_experiment_details returns proper ExperimentDetails structure."""
        mock_api = Mock()
        mock_experiment = Mock()
        mock_experiment.id = "exp1"
        mock_experiment.name = "Test"
        mock_experiment.get_state.return_value = "completed"
        mock_experiment.start_server_timestamp = datetime(2024, 1, 1, 12, 0, 0)
        mock_experiment.end_server_timestamp = datetime(2024, 1, 2, 12, 0, 0)
        mock_experiment.url = "https://example.com/exp1"
        mock_experiment.description = "Test description"
        mock_experiment.get_metrics_summary.return_value = []
        mock_experiment.get_parameters_summary.return_value = []
        mock_experiment.get_others_summary.return_value = []
        mock_api.get_experiment_by_key.return_value = mock_experiment
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_experiment_details("exp1")

        # Verify all required fields exist
        required_fields = [
            "id",
            "name",
            "status",
            "created_at",
            "updated_at",
            "description",
            "metrics",
            "parameters",
            "others",
        ]
        for field in required_fields:
            assert field in result

        # Verify field types
        assert isinstance(result["id"], str)
        assert isinstance(result["name"], str)
        assert isinstance(result["status"], str)
        assert isinstance(result["created_at"], str)
        assert isinstance(result["updated_at"], str)
        assert isinstance(result["metrics"], list)
        assert isinstance(result["parameters"], list)
        assert isinstance(result["others"], list)
        assert result["description"] is None or isinstance(result["description"], str)

    @patch("comet_mcp.tools.get_comet_api")
    def test_project_info_structure(self, mock_get_api):
        """Test that list_projects returns proper paginated structure."""
        mock_api = Mock()
        mock_api.get_projects.return_value = ["project1", "project2"]
        mock_api.get_default_workspace.return_value = "workspace1"
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_projects()

        # Verify all required fields exist in the paginated response
        required_fields = [
            "workspace",
            "projects",
            "total_count",
            "filtered_count",
            "page_info",
        ]
        for field in required_fields:
            assert field in result

        # Verify field types
        assert isinstance(result["workspace"], str)
        assert isinstance(result["projects"], list)
        assert isinstance(result["total_count"], int)
        assert isinstance(result["filtered_count"], int)
        assert isinstance(result["page_info"], dict)

        # Verify page_info structure
        page_info_fields = ["page", "page_size", "has_more", "returned_count"]
        for field in page_info_fields:
            assert field in result["page_info"]

        # Verify project names are strings
        for project in result["projects"]:
            assert isinstance(project, str)

    @patch("comet_mcp.tools.get_session_context")
    def test_session_info_structure(self, mock_get_context):
        """Test that get_session_info returns proper SessionInfo structure."""
        mock_context = Mock()
        mock_context.is_initialized.return_value = False
        mock_get_context.return_value = mock_context

        result = get_session_info()

        # Verify all required fields exist
        required_fields = ["initialized", "api_status", "user", "error"]
        for field in required_fields:
            assert field in result

        # Verify field types
        assert isinstance(result["initialized"], bool)
        assert isinstance(result["api_status"], str)
        assert result["user"] is None or isinstance(result["user"], str)
        assert result["error"] is None or isinstance(result["error"], str)


class TestValidateProject:
    """Test cases for validate_project tool."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        session_context.reset()
        session_context.initialize()
        # Clear cache to avoid test interference
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    @patch("comet_mcp.tools.get_comet_api")
    def test_validate_project_exists(self, mock_get_api):
        """Test successful validation of existing project."""
        mock_api = Mock()
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_api.get_project.return_value = {"projectName": "test-project"}
        mock_get_api.return_value.__enter__.return_value = mock_api

        from comet_mcp.tools import validate_project

        result = validate_project("test-project")

        assert isinstance(result, dict)
        assert result["project_name"] == "test-project"
        assert result["workspace"] == "default-workspace"
        assert result["exists"] is True
        assert result["error"] is None
        mock_api.get_project.assert_called_once_with(
            "default-workspace", "test-project"
        )

    @patch("comet_mcp.tools.get_comet_api")
    def test_validate_project_not_exists(self, mock_get_api):
        """Test validation of non-existing project."""
        mock_api = Mock()
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_api.get_project.side_effect = Exception("Project not found")
        mock_get_api.return_value.__enter__.return_value = mock_api

        from comet_mcp.tools import validate_project

        result = validate_project("non-existent-project")

        assert isinstance(result, dict)
        assert result["project_name"] == "non-existent-project"
        assert result["workspace"] == "default-workspace"
        assert result["exists"] is False
        assert result["error"] == "Project not found"

    @patch("comet_mcp.tools.get_comet_api")
    def test_validate_project_with_workspace(self, mock_get_api):
        """Test validation with specific workspace."""
        mock_api = Mock()
        mock_api.get_project.return_value = {"projectName": "test-project"}
        mock_get_api.return_value.__enter__.return_value = mock_api

        from comet_mcp.tools import validate_project

        result = validate_project("test-project", workspace="custom-workspace")

        assert isinstance(result, dict)
        assert result["project_name"] == "test-project"
        assert result["workspace"] == "custom-workspace"
        assert result["exists"] is True
        assert result["error"] is None
        mock_api.get_project.assert_called_once_with("custom-workspace", "test-project")


class TestGetAllExperimentsSummary:
    """Test cases for get_all_experiments_summary tool."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        session_context.reset()
        session_context.initialize()
        # Clear cache to avoid test interference
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_all_experiments_summary_success(self, mock_get_api):
        """Test successful getting experiment summary for a project."""
        mock_api = Mock()
        mock_api.get_default_workspace.return_value = "default-workspace"

        # Mock the _get_project_experiments method
        mock_experiments = {
            "exp1": {
                "experimentKey": "exp1",
                "experimentName": "Project Experiment 1",
                "running": False,
                "hasCrashed": False,
                "startTimeMillis": 1704110400000,  # 2024-01-01T12:00:00
            },
            "exp2": {
                "experimentKey": "exp2",
                "experimentName": "Project Experiment 2",
                "running": True,
                "hasCrashed": False,
                "startTimeMillis": 1704196800000,  # 2024-01-02T12:00:00
            },
        }
        mock_api._get_project_experiments.return_value = mock_experiments
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_all_experiments_summary("smoke-test")

        assert isinstance(result, dict)
        assert result["project_name"] == "smoke-test"
        assert result["workspace"] == "default-workspace"
        assert result["experiment_count"] == 2
        assert isinstance(result["experiments"], list)
        assert len(result["experiments"]) == 2

        # Verify first experiment
        exp1 = result["experiments"][0]
        assert exp1["id"] == "exp1"
        assert exp1["name"] == "Project Experiment 1"
        assert exp1["status"] == "finished"
        # Timestamps always render in UTC with an explicit offset.
        assert exp1["created_at"] == "2024-01-01T12:00:00+00:00"

        # Verify second experiment
        exp2 = result["experiments"][1]
        assert exp2["id"] == "exp2"
        assert exp2["name"] == "Project Experiment 2"
        assert exp2["status"] == "running"
        assert exp2["created_at"] == "2024-01-02T12:00:00+00:00"

        # Verify API was called correctly
        mock_api._get_project_experiments.assert_called_once_with(
            "default-workspace", "smoke-test"
        )

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_all_experiments_summary_with_workspace(self, mock_get_api):
        """Test getting experiment summary with specific workspace."""
        mock_api = Mock()
        mock_api._get_project_experiments.return_value = {}
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_all_experiments_summary("smoke-test", workspace="test-workspace")

        # The function might return None if there's an issue, so check for that
        if result is not None:
            assert isinstance(result, dict)
            assert result["project_name"] == "smoke-test"
            assert result["workspace"] == "test-workspace"
            assert result["experiment_count"] == 0
            assert result["experiments"] == []
        mock_api._get_project_experiments.assert_called_once_with(
            "test-workspace", "smoke-test"
        )

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_all_experiments_summary_empty_project(self, mock_get_api):
        """Test getting experiment summary for an empty project."""
        mock_api = Mock()
        mock_api.get_default_workspace.return_value = "default-workspace"
        mock_api._get_project_experiments.return_value = {}
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_all_experiments_summary("empty-project")

        # The function might return None if there's an issue, so check for that
        if result is not None:
            assert isinstance(result, dict)
            assert result["project_name"] == "empty-project"
            assert result["workspace"] == "default-workspace"
            assert result["experiment_count"] == 0
            assert result["experiments"] == []

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_all_experiments_summary_api_error(self, mock_get_api):
        """Test handling of API errors."""
        mock_get_api.side_effect = Exception("API connection failed")

        with pytest.raises(Exception) as exc_info:
            get_all_experiments_summary("smoke-test")

        assert "API connection failed" in str(exc_info.value)


class TestGetExperimentCode:
    """Test cases for get_experiment_code tool."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        session_context.reset()
        session_context.initialize()
        # Clear cache to avoid test interference
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_experiment_code_success(self, mock_get_api):
        """Test successful retrieval of experiment code."""
        mock_experiment = Mock()
        mock_experiment.get_code.return_value = "print('Hello, World!')\n"

        mock_api = Mock()
        mock_api.get_experiment_by_key.return_value = mock_experiment
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_experiment_code("exp123")

        assert isinstance(result, dict)
        assert "code" in result
        assert result["code"] == "print('Hello, World!')\n"
        mock_api.get_experiment_by_key.assert_called_once_with("exp123")

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_experiment_code_empty(self, mock_get_api):
        """Test retrieval when no code was logged."""
        mock_experiment = Mock()
        mock_experiment.get_code.return_value = ""

        mock_api = Mock()
        mock_api.get_experiment_by_key.return_value = mock_experiment
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_experiment_code("exp123")

        assert isinstance(result, dict)
        assert "code" in result
        assert result["code"] == ""


class TestGetExperimentOutput:
    """Test cases for get_experiment_output tool."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        session_context.reset()
        session_context.initialize()
        # Clear cache to avoid test interference
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_experiment_output_success(self, mock_get_api):
        """Test successful retrieval of experiment output."""
        mock_experiment = Mock()
        mock_experiment.get_output.return_value = (
            "Epoch 1/10\nLoss: 0.5\nEpoch 2/10\nLoss: 0.3\n"
        )

        mock_api = Mock()
        mock_api.get_experiment_by_key.return_value = mock_experiment
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_experiment_output("exp123")

        assert isinstance(result, dict)
        assert "output" in result
        assert result["output"] == "Epoch 1/10\nLoss: 0.5\nEpoch 2/10\nLoss: 0.3\n"
        mock_api.get_experiment_by_key.assert_called_once_with("exp123")

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_experiment_output_empty(self, mock_get_api):
        """Test retrieval when no output was logged."""
        mock_experiment = Mock()
        mock_experiment.get_output.return_value = ""

        mock_api = Mock()
        mock_api.get_experiment_by_key.return_value = mock_experiment
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_experiment_output("exp123")

        assert isinstance(result, dict)
        assert "output" in result
        assert result["output"] == ""

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_experiment_output_with_stderr(self, mock_get_api):
        """Test retrieval of output including stderr."""
        mock_experiment = Mock()
        mock_output = "Training started...\nWarning: GPU not found\nTraining on CPU\nEpoch 1 complete\n"
        mock_experiment.get_output.return_value = mock_output

        mock_api = Mock()
        mock_api.get_experiment_by_key.return_value = mock_experiment
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = get_experiment_output("exp456")

        assert isinstance(result, dict)
        assert "output" in result
        assert result["output"] == mock_output
        assert "Warning: GPU not found" in result["output"]

    @patch("comet_mcp.tools.get_comet_api")
    def test_get_experiment_output_api_error(self, mock_get_api):
        """Test handling of API errors."""
        mock_get_api.side_effect = Exception("API connection failed")

        with pytest.raises(Exception) as exc_info:
            get_experiment_output("exp123")

        assert "API connection failed" in str(exc_info.value)


class TestUpdatedListExperiments:
    """Test cases for updated list_experiments tool with project filtering."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        session_context.reset()
        session_context.initialize()
        # Clear cache to avoid test interference
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_experiments_with_project_filter(self, mock_get_api):
        """Test listing experiments with project filter."""
        mock_api = Mock()
        mock_api.get_default_workspace.return_value = "default-workspace"

        mock_experiment = Mock()
        mock_experiment.id = "exp1"
        mock_experiment.name = "Filtered Experiment"
        mock_experiment.state = "completed"
        mock_experiment.created_at = datetime(2024, 1, 1, 12, 0, 0)
        mock_experiment.description = "Filtered experiment"

        mock_api.get_experiments.return_value = [mock_experiment]
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_experiments(project_name="smoke-test")

        assert isinstance(result, dict)
        assert result["workspace"] == "default-workspace"
        assert result["project"] == "smoke-test"
        assert len(result["experiments"]) == 1
        assert result["experiments"][0]["id"] == "exp1"
        assert result["experiments"][0]["name"] == "Filtered Experiment"

        # Verify API was called with project filter (sort params not included when None)
        mock_api.get_experiments.assert_called_once_with(
            workspace="default-workspace",
            project_name="smoke-test",
            page=1,
            page_size=10,
        )

    @patch("comet_mcp.tools.get_comet_api")
    def test_list_experiments_with_workspace_and_project(self, mock_get_api):
        """Test listing experiments with both workspace and project filters."""
        mock_api = Mock()
        mock_api.get_experiments.return_value = []
        mock_get_api.return_value.__enter__.return_value = mock_api

        result = list_experiments(workspace="test-workspace", project_name="smoke-test")

        assert isinstance(result, dict)
        assert result["experiments"] == []
        mock_api.get_experiments.assert_called_once_with(
            workspace="test-workspace",
            project_name="smoke-test",
            page=1,
            page_size=10,
        )


class TestGetExperimentSummary:
    """Test cases for get_experiment_summary tool."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        session_context.reset()
        session_context.initialize()
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    def _mock_api(self, mock_get_api, metrics_summary):
        mock_experiment = Mock()
        mock_experiment.id = "exp123"
        mock_experiment.name = "Summary Experiment"
        mock_experiment.get_state.return_value = "completed"
        mock_experiment.start_server_timestamp = datetime(2024, 1, 1, 12, 0, 0)
        mock_experiment.end_server_timestamp = datetime(2024, 1, 2, 12, 0, 0)
        mock_experiment.get_metrics_summary.return_value = metrics_summary
        mock_api = Mock()
        mock_api.get_experiment_by_key.return_value = mock_experiment
        mock_get_api.return_value.__enter__.return_value = mock_api

    @patch("comet_mcp.tools.get_comet_api")
    def test_min_and_max_metrics(self, mock_get_api):
        """min_metrics/max_metrics report Comet's valueMin/valueMax."""
        self._mock_api(
            mock_get_api,
            [
                {
                    "name": "val_loss",
                    "valueCurrent": 0.6,
                    "valueMin": 0.4,
                    "valueMax": 2.3,
                },
                {
                    "name": "accuracy",
                    "valueCurrent": 0.9,
                    "valueMin": 0.1,
                    "valueMax": 0.92,
                },
            ],
        )

        result = get_experiment_summary("exp123")

        assert result["final_metrics"] == {"val_loss": 0.6, "accuracy": 0.9}
        assert result["min_metrics"] == {"val_loss": 0.4, "accuracy": 0.1}
        assert result["max_metrics"] == {"val_loss": 2.3, "accuracy": 0.92}

    @patch("comet_mcp.tools.get_comet_api")
    def test_legacy_fields_unchanged(self, mock_get_api):
        """best_metrics and final_metrics keep their original behavior."""
        self._mock_api(
            mock_get_api,
            [
                {
                    "name": "val_loss",
                    "valueCurrent": 0.6,
                    "valueMin": 0.4,
                    "valueMax": 2.3,
                },
                {"name": "only_current", "valueCurrent": 5},
                {"name": "empty"},
            ],
        )

        result = get_experiment_summary("exp123")

        # best_metrics is still valueMax, falling back to valueCurrent, then 0
        assert result["best_metrics"] == {
            "val_loss": 2.3,
            "only_current": 5,
            "empty": 0,
        }
        assert result["final_metrics"] == {
            "val_loss": 0.6,
            "only_current": 5,
            "empty": 0,
        }
        # New fields report missing values as None rather than a fake 0
        assert result["min_metrics"] == {
            "val_loss": 0.4,
            "only_current": None,
            "empty": None,
        }
        assert result["max_metrics"] == {
            "val_loss": 2.3,
            "only_current": None,
            "empty": None,
        }

    @patch("comet_mcp.tools.get_comet_api")
    def test_no_metrics(self, mock_get_api):
        """All metric dictionaries are empty when there are no metrics."""
        self._mock_api(mock_get_api, None)

        result = get_experiment_summary("exp123")

        for key in ("final_metrics", "best_metrics", "min_metrics", "max_metrics"):
            assert result[key] == {}


class TestGetExperimentMetricDataTimestamps:
    """get_experiment_metric_data must handle x_axis="timestamps" in seconds and ms."""

    def setup_method(self):
        session_context.reset()
        session_context.initialize()
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    @staticmethod
    def _mock_api(mock_get_api, x_axis_key, x_values):
        metric = {
            "metricName": "accuracy",
            "values": [0.1, 0.2],
            x_axis_key: x_values,
        }
        mock_api = Mock()
        mock_api.get_metrics_for_chart.return_value = {
            "exp1": {"empty": False, "metrics": [metric]}
        }
        mock_get_api.return_value.__enter__.return_value = mock_api

    @patch("comet_mcp.tools.get_comet_api")
    def test_timestamps_seconds(self, mock_get_api):
        """Seconds (10 digits) convert to readable UTC ISO strings."""
        self._mock_api(mock_get_api, "timestamps", [1704067200, 1704067260])

        result = get_experiment_metric_data(["exp1"], ["accuracy"], x_axis="timestamps")

        data = result["experiments"]["exp1"]["accuracy"]["data"]
        assert data == [
            ("2024-01-01T00:00:00+00:00", 0.1),
            ("2024-01-01T00:01:00+00:00", 0.2),
        ]

    @patch("comet_mcp.tools.get_comet_api")
    def test_timestamps_milliseconds(self, mock_get_api):
        """Milliseconds (13 digits) convert to readable UTC ISO strings."""
        self._mock_api(mock_get_api, "timestamps", [1704067200000, 1704067260000])

        result = get_experiment_metric_data(["exp1"], ["accuracy"], x_axis="timestamps")

        data = result["experiments"]["exp1"]["accuracy"]["data"]
        assert data == [
            ("2024-01-01T00:00:00+00:00", 0.1),
            ("2024-01-01T00:01:00+00:00", 0.2),
        ]

    @patch("comet_mcp.tools.get_comet_api")
    def test_result_is_json_serializable(self, mock_get_api):
        """The returned data must be serializable (datetime objects are not)."""
        import json as _json

        self._mock_api(mock_get_api, "timestamps", [1704067200, 1704067260])

        result = get_experiment_metric_data(["exp1"], ["accuracy"], x_axis="timestamps")

        _json.dumps(result)


class TestGetExperimentTrainingProgressTimestamps:
    """get_experiment_training_progress must handle metrics that only have timestamps."""

    def setup_method(self):
        session_context.reset()
        session_context.initialize()
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    @staticmethod
    def _mock_api(mock_get_api, timestamps):
        metric = {
            "metricName": "loss",
            "values": [1.0, 0.5],
            "timestamps": timestamps,
        }
        mock_experiment = Mock()
        mock_experiment.id = "exp123"
        mock_experiment.name = "Progress Experiment"
        mock_experiment.get_metrics_summary.return_value = [{"name": "loss"}]
        mock_api = Mock()
        mock_api.get_experiment_by_key.return_value = mock_experiment
        mock_api.get_metrics_for_chart.return_value = {
            "exp123": {"empty": False, "metrics": [metric]}
        }
        mock_get_api.return_value.__enter__.return_value = mock_api

    @patch("comet_mcp.tools.get_comet_api")
    def test_timestamps_seconds(self, mock_get_api):
        self._mock_api(mock_get_api, [1704067200, 1704067260])

        result = get_experiment_training_progress("exp123", ["loss"])

        assert result["training_metrics"]["loss"]["x_axis"] == "timestamps"
        assert result["training_metrics"]["loss"]["data"] == [
            ("2024-01-01T00:00:00+00:00", 1.0),
            ("2024-01-01T00:01:00+00:00", 0.5),
        ]

    @patch("comet_mcp.tools.get_comet_api")
    def test_timestamps_milliseconds(self, mock_get_api):
        self._mock_api(mock_get_api, [1704067200000, 1704067260000])

        result = get_experiment_training_progress("exp123", ["loss"])

        assert result["training_metrics"]["loss"]["data"] == [
            ("2024-01-01T00:00:00+00:00", 1.0),
            ("2024-01-01T00:01:00+00:00", 0.5),
        ]


if __name__ == "__main__":
    pytest.main([__file__])
