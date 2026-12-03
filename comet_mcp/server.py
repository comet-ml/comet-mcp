#!/usr/bin/env python3
"""
Comet ML MCP Server - Model Context Protocol server for Comet ML integration.
Provides tools for experiment management, project operations, and data analysis.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import signal
import sys
from typing import Any, Awaitable, Callable, Optional

import jsonschema
import uvicorn

# SSE transport imports
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from opentelemetry import trace

# Import our tools module and registry
from . import tool_loader  # This ensures tools are registered
from .resources import get_resource_manager
from .session import initialize_session
from .telemetry import get_tracer, initialize_telemetry, shutdown_telemetry
from .utils import registry


def _log(message: str) -> None:
    """Print a diagnostic message to stderr.

    Use stderr, never stdout: with the stdio transport, stdout carries the MCP
    protocol messages, and other output there breaks clients.
    """
    print(message, file=sys.stderr)


# Global variable to track server state for clean shutdown
_server_task = None


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Comet ML MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse"],
        default="stdio",
        help="Transport method to use (default: stdio)",
    )
    parser.add_argument(
        "--host",
        default="localhost",
        help="Host for SSE transport (default: localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for SSE transport (default: 8000)",
    )
    return parser.parse_args()


def _version() -> str:
    """Return the installed comet-mcp version, or "" if it is not installed."""
    try:
        return importlib.metadata.version("comet-mcp")
    except importlib.metadata.PackageNotFoundError:
        return ""


# The handlers below take the request params and return a full result object.
# _create_server() registers them in the form that the installed mcp version
# expects.


async def list_tools(params: Optional[Any]) -> types.ListToolsResult:
    """List available tools."""
    tracer = get_tracer("comet-mcp.server")
    with tracer.start_as_current_span("mcp.list_tools") as span:
        try:
            tools = registry.get_tools()
            span.set_attribute("tool.count", len(tools))
            span.set_attribute("tool.names", [tool.name for tool in tools])
            return types.ListToolsResult(tools=tools)
        except Exception as e:
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            raise


async def call_tool(params: types.CallToolRequestParams) -> types.CallToolResult:
    """Handle tool calls."""
    name = params.name
    arguments = params.arguments or {}
    tracer = get_tracer("comet-mcp.server")
    with tracer.start_as_current_span("mcp.call_tool") as span:
        span.set_attribute("tool.name", name)
        span.set_attribute("tool.arguments", json.dumps(arguments))

        # The mcp 1.x call_tool decorator validated arguments against the tool's
        # input schema, and the mcp 2.x low-level server does not. Validate here
        # so both versions reject bad arguments in the same way.
        input_schema = registry.get_input_schema(name)
        if input_schema is not None:
            try:
                jsonschema.validate(instance=arguments, schema=input_schema)
            except jsonschema.ValidationError as e:
                span.set_attribute("tool.success", False)
                return _tool_error(f"Input validation error: {e.message}")

        try:
            result = registry.call_tool(name, arguments)
            # The registry marks an unknown tool or a tool that raised with
            # "is_error", so the client sees a failed tool call.
            is_error = any(item.get("is_error") for item in result)
            span.set_attribute("tool.success", not is_error)
            span.set_attribute("tool.result_count", len(result))
            return types.CallToolResult(
                content=[
                    types.TextContent(type="text", text=item["text"]) for item in result
                ],
                isError=is_error,
            )
        except Exception as e:
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            span.set_attribute("tool.success", False)
            # Report the failure to the client as a tool error, not a protocol error.
            return _tool_error(f"Error calling tool {name}: {e}")


def _tool_error(message: str) -> types.CallToolResult:
    """Build a tool error result. The client sees it as a failed tool call."""
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=message)],
        isError=True,
    )


async def list_resources(params: Optional[Any]) -> types.ListResourcesResult:
    """List available resources (generated files)."""
    tracer = get_tracer("comet-mcp.server")
    with tracer.start_as_current_span("mcp.list_resources") as span:
        try:
            resource_manager = get_resource_manager()
            resources_dict = resource_manager.list_resources()

            resources = []
            for uri, metadata in resources_dict.items():
                resources.append(
                    types.Resource(
                        uri=uri,
                        name=metadata["name"],
                        mimeType=metadata["mimeType"],
                        description=metadata.get("description", ""),
                    )
                )

            span.set_attribute("resource.count", len(resources))
            return types.ListResourcesResult(resources=resources)
        except Exception as e:
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            raise


async def read_resource(
    params: types.ReadResourceRequestParams,
) -> types.ReadResourceResult:
    """Read a resource by URI."""
    uri = str(params.uri)
    tracer = get_tracer("comet-mcp.server")
    with tracer.start_as_current_span("mcp.read_resource") as span:
        span.set_attribute("resource.uri", uri)

        try:
            resource_manager = get_resource_manager()
            file_path = resource_manager.get_file_path(uri)

            if file_path is None or not file_path.exists():
                span.set_status(
                    trace.Status(trace.StatusCode.ERROR, "Resource not found")
                )
                raise ValueError(f"Resource not found: {uri}")

            # Read file content as text
            content = file_path.read_text(encoding="utf-8")

            # Determine MIME type
            mime_type = resource_manager._guess_mime_type(file_path)

            span.set_attribute("resource.mime_type", mime_type)
            span.set_attribute("resource.size_bytes", len(content.encode("utf-8")))

            return types.ReadResourceResult(
                contents=[
                    types.TextResourceContents(
                        uri=uri,
                        mimeType=mime_type,
                        text=content,
                    )
                ]
            )
        except Exception as e:
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            raise


# mcp 1.x registers handlers with decorators such as @server.list_tools().
# mcp 2.x removed the decorators and takes on_* handlers in the constructor.
MCP_V1 = hasattr(Server, "list_tools")

_Handler = Callable[[Any], Awaitable[Any]]


def _v1_request_handler(handler: _Handler) -> Callable[[Any], Awaitable[Any]]:
    """Adapt a handler to the mcp 1.x request handler contract."""

    async def run(request: Any) -> Any:
        params = request.params if request is not None else None
        return types.ServerResult(await handler(params))

    return run


def _v2_request_handler(handler: _Handler) -> Callable[[Any, Any], Awaitable[Any]]:
    """Adapt a handler to the mcp 2.x on_* handler contract."""

    async def run(ctx: Any, params: Any) -> Any:
        return await handler(params)

    return run


# Sent to the client in the initialize result. Clients that support server
# instructions (e.g. Claude Desktop, Claude Code) give them to the model, so
# keep them about using these tools well with any client, not about one app.
# They hold what an agent needs to read these tools' results correctly; task
# guidance lives in the skills of github.com/comet-ml/comet-python-sdk, which
# they point to, so keep the two consistent and don't copy the skills here.
SERVER_INSTRUCTIONS = """\
These tools read Comet ML experiment tracking data (workspaces, projects,
experiments, metrics, parameters, assets and views) and can create or edit
JavaScript panels in a project's views.

Finding things:
- Never guess metric, parameter or experiment names. Look them up:
  get_project_logged_item_names lists a project's metric and parameter names.
- Pass workspace and project explicitly. Without them, tools use the default
  workspace and the project "general". If the workspace is unknown, use
  get_default_workspace; to check a project name, use validate_project.
- To find experiments by a metric, parameter or tag value, use
  query_experiments or find_tagged_experiments instead of reading experiments
  one by one.
- For the best, worst or top N experiments by a metric, or to compare many
  experiments, use rank_experiments: it ranks a whole project in one call.

Reading results:
- "Best" depends on the metric's direction: the minimum for loss-, error- or
  perplexity-like names, the maximum for accuracy-, F1- or AUC-like names. Say
  which one you used.
- "Final" means the last logged value, not the best one.
  get_experiment_summary gives final_metrics, min_metrics and max_metrics.
- A metric missing from some experiments is information, not zero.
- Prefer summaries (get_experiment_summary) to full series
  (get_experiment_metric_data), which can be large.
- get_experiment_details gives an experiment's name and URL, for citing it.

Changes:
- create_javascript_panel and update_javascript_panel change a project's
  views. Describe exactly what you will create or change and get the user's
  agreement before calling them.

More guidance, such as workflows for comparing runs, the comet_ml SDK for
questions these tools can't answer, and building views, is in the Comet agent
skills: https://github.com/comet-ml/comet-python-sdk/tree/main/skills
"""


def _create_server() -> Server:
    """Create the MCP server and register the handlers for the installed mcp."""
    version = _version()

    if not MCP_V1:
        # mcp 2.x: give the handlers to the constructor.
        return Server(
            "comet-mcp",
            version=version,
            instructions=SERVER_INSTRUCTIONS,
            on_list_tools=_v2_request_handler(list_tools),
            on_call_tool=_v2_request_handler(call_tool),
            on_list_resources=_v2_request_handler(list_resources),
            on_read_resource=_v2_request_handler(read_resource),
        )

    # mcp 1.x: the decorators wrap a handler and store it in
    # Server.request_handlers. Store the handlers there directly, so that both
    # versions run the same handler code: a 1.x request handler takes the
    # request and returns a ServerResult. The server advertises its
    # capabilities from the keys of this table.
    v1_server = Server("comet-mcp", version=version, instructions=SERVER_INSTRUCTIONS)
    v1_server.request_handlers.update(
        {
            types.ListToolsRequest: _v1_request_handler(list_tools),
            types.CallToolRequest: _v1_request_handler(call_tool),
            types.ListResourcesRequest: _v1_request_handler(list_resources),
            types.ReadResourceRequest: _v1_request_handler(read_resource),
        }
    )
    return v1_server


server = _create_server()


# SSE transport implementation
app = FastAPI(title="Comet ML MCP Server", version="1.0.0")

# Global variables for SSE communication
_sse_clients = set()
_message_queue = asyncio.Queue()


@app.get("/sse")
async def sse_endpoint():
    """SSE endpoint for server-to-client communication."""

    async def event_generator():
        # Add client to the set
        client_id = id(asyncio.current_task())
        _sse_clients.add(client_id)
        _log(f"🔌 SSE client connected: {client_id}")

        try:
            while True:
                # Wait for messages from the message queue
                try:
                    message = await asyncio.wait_for(_message_queue.get(), timeout=1.0)
                    yield f"data: {json.dumps(message)}\n\n"
                except asyncio.TimeoutError:
                    # Send keepalive
                    yield f"data: {json.dumps({'type': 'keepalive'})}\n\n"
        except asyncio.CancelledError:
            _log(f"🔌 SSE client disconnected: {client_id}")
        finally:
            _sse_clients.discard(client_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Cache-Control",
        },
    )


@app.post("/messages")
async def message_endpoint(request: Request):
    """HTTP POST endpoint for client-to-server communication."""
    try:
        data = await request.json()
        _log(f"📨 Received message: {data}")

        # Process the message through the MCP server
        # This is a simplified implementation - in a real scenario,
        # you'd need to properly handle MCP protocol messages
        response = {"status": "received", "data": data}

        # Send response back via SSE
        await _message_queue.put(response)

        return {"status": "success", "message": "Message processed"}
    except Exception as e:
        _log(f"❌ Error processing message: {e}")
        return {"status": "error", "message": str(e)}


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "transport": "sse"}


async def start_sse_server(host: str, port: int):
    """Start the SSE server."""
    _log(f"🚀 Starting SSE server on {host}:{port}")
    _log(f"📡 SSE endpoint: http://{host}:{port}/sse")
    _log(f"📨 Messages endpoint: http://{host}:{port}/messages")
    _log(f"🏥 Health check: http://{host}:{port}/health")

    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server_instance = uvicorn.Server(config)
    await server_instance.serve()


def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    _log("\n🛑 Received shutdown signal, cleaning up...")
    if _server_task and not _server_task.done():
        _server_task.cancel()
    # Force immediate exit to avoid waiting for stdin
    os._exit(0)


async def main():
    """Run the server."""
    global _server_task

    # Initialize OpenTelemetry
    initialize_telemetry()
    tracer = get_tracer("comet-mcp.server")

    with tracer.start_as_current_span("server.startup") as startup_span:
        # Parse command line arguments
        args = parse_args()

        startup_span.set_attribute("server.transport", args.transport)
        startup_span.set_attribute(
            "server.host", args.host if args.transport == "sse" else "stdio"
        )
        startup_span.set_attribute(
            "server.port", args.port if args.transport == "sse" else 0
        )

        _log("🚀 Comet MCP Server Starting...")
        _log(f"🚌 Transport: {args.transport}")

        # Set up signal handlers for clean shutdown
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        # Initialize comet_ml session context
        with tracer.start_as_current_span("server.session_init") as session_span:
            try:
                initialize_session()
                session_span.set_attribute("session.initialized", True)
                _log("✓ Comet ML session initialized")
            except Exception as e:
                session_span.record_exception(e)
                session_span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
                session_span.set_attribute("session.initialized", False)
                _log(f"⚠️  Comet ML session initialization failed: {e}")
                _log("   Tools requiring comet_ml.API() will not be available")

        tools = registry.get_tools()
        startup_span.set_attribute("server.tool_count", len(tools))
        startup_span.set_attribute("server.tool_names", [tool.name for tool in tools])
        _log(f"🔧 Available Comet ML tools: {[tool.name for tool in tools]}")

        try:
            with tracer.start_as_current_span("server.run") as run_span:
                run_span.set_attribute("server.transport", args.transport)

                if args.transport == "stdio":
                    # Use stdio transport (default)
                    async with stdio_server() as (read_stream, write_stream):
                        _server_task = asyncio.create_task(
                            server.run(
                                read_stream,
                                write_stream,
                                server.create_initialization_options(),
                            )
                        )
                        await _server_task
                elif args.transport == "sse":
                    # Use SSE transport
                    await start_sse_server(args.host, args.port)
                else:
                    run_span.set_status(
                        trace.Status(
                            trace.StatusCode.ERROR,
                            f"Unknown transport: {args.transport}",
                        )
                    )
                    _log(f"❌ Unknown transport: {args.transport}")
                    sys.exit(1)
        except asyncio.CancelledError:
            _log("🛑 Server shutdown completed")
            # Force immediate exit to avoid waiting for stdin
            os._exit(0)
        except KeyboardInterrupt:
            _log("\n🛑 Received keyboard interrupt, shutting down...")
            # Force immediate exit to avoid waiting for stdin
            os._exit(0)
        except Exception as e:
            startup_span.record_exception(e)
            startup_span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            _log(f"❌ Server error: {e}")
            raise
        finally:
            # Shutdown telemetry
            with tracer.start_as_current_span("server.shutdown") as shutdown_span:
                shutdown_span.set_attribute("server.shutdown_reason", "normal")
                shutdown_telemetry()


def main_sync():
    """Synchronous entry point for the comet-mcp command."""
    asyncio.run(main())


if __name__ == "__main__":
    main_sync()
