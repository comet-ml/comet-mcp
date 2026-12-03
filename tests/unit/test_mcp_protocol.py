"""
Protocol tests for the MCP server handlers.

These tests connect an in-process mcp client to ``comet_mcp.server.server``,
so they exercise the handler registration and result types of the installed
mcp SDK. They run on mcp 1.x and 2.x, and they do not need a Comet API key.

The result models use camelCase fields on mcp 1.x (``isError``) and
snake_case fields with camelCase aliases on mcp 2.x (``is_error``), so the
tests compare ``model_dump(by_alias=True)``, which is the same on both.
"""

import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager

import pytest

import comet_mcp.resources as resources_module
from comet_mcp.resources import ResourceManager
from comet_mcp.server import MCP_V1, SERVER_INSTRUCTIONS, server
from comet_mcp.utils import registry

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@asynccontextmanager
async def connect():
    """Yield an initialized in-process client session for the installed mcp."""
    if MCP_V1:
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(server) as session:
            yield session
    else:
        from mcp import Client

        async with Client(server) as client:
            yield client


def dump(model):
    return model.model_dump(by_alias=True, mode="json")


@pytest.fixture
def resource_manager(tmp_path, monkeypatch):
    """Use an isolated resource manager for each test."""
    manager = ResourceManager(base_dir=str(tmp_path))
    monkeypatch.setattr(resources_module, "_resource_manager", manager)
    return manager


async def test_list_tools_returns_registered_tools():
    async with connect() as client:
        result = await client.list_tools()

    names = {tool.name for tool in result.tools}
    assert names == {tool.name for tool in registry.get_tools()}
    assert "list_experiments" in names
    tool = dump(next(t for t in result.tools if t.name == "list_experiments"))
    assert tool["inputSchema"]["type"] == "object"


async def test_call_tool_returns_text_content(monkeypatch):
    monkeypatch.setattr(
        registry,
        "call_tool",
        lambda name, arguments: [{"type": "text", "text": "tool output"}],
    )

    async with connect() as client:
        result = dump(await client.call_tool("list_experiments", {}))

    assert result["isError"] is False
    assert len(result["content"]) == 1
    assert result["content"][0]["type"] == "text"
    assert result["content"][0]["text"] == "tool output"


async def test_call_tool_reports_unknown_tool_as_tool_error():
    async with connect() as client:
        result = dump(await client.call_tool("no_such_tool", {}))

    assert result["isError"] is True
    assert len(result["content"]) == 1
    assert result["content"][0]["text"] == "Unknown tool: no_such_tool"


async def test_call_tool_reports_tool_exception_as_tool_error(monkeypatch):
    def failing_tool() -> str:
        """A tool that always fails."""
        raise RuntimeError("comet is down")

    monkeypatch.setitem(
        registry._tools,
        "failing_tool",
        {
            "function": failing_tool,
            "description": "A tool that always fails.",
            "input_schema": registry._generate_input_schema(failing_tool),
        },
    )

    async with connect() as client:
        result = dump(await client.call_tool("failing_tool", {}))

    assert result["isError"] is True
    assert result["content"][0]["text"] == (
        "Error calling tool failing_tool: comet is down"
    )


async def test_call_tool_reports_unexpected_failure_as_tool_error(monkeypatch):
    def boom(name, arguments):
        raise RuntimeError("registry failure")

    monkeypatch.setattr(registry, "call_tool", boom)

    async with connect() as client:
        result = dump(await client.call_tool("list_experiments", {}))

    assert result["isError"] is True
    assert "registry failure" in result["content"][0]["text"]


async def test_call_tool_rejects_arguments_that_fail_the_input_schema(monkeypatch):
    calls = []
    monkeypatch.setattr(registry, "call_tool", lambda *args: calls.append(args))
    assert (
        "project_name" in registry.get_input_schema("get_project_details")["required"]
    )

    async with connect() as client:
        result = dump(await client.call_tool("get_project_details", {}))

    assert result["isError"] is True
    assert result["content"][0]["text"].startswith("Input validation error:")
    assert "project_name" in result["content"][0]["text"]
    assert calls == []


async def test_call_tool_accepts_null_for_optional_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(
        registry,
        "call_tool",
        lambda name, arguments: calls.append(arguments)
        or [{"type": "text", "text": "ok"}],
    )

    async with connect() as client:
        result = dump(
            await client.call_tool(
                "get_project_details", {"project_name": "p", "workspace": None}
            )
        )

    assert result["isError"] is False
    assert calls == [{"project_name": "p", "workspace": None}]


async def test_list_tools_marks_optional_arguments_nullable():
    async with connect() as client:
        result = await client.list_tools()

    tool = dump(next(t for t in result.tools if t.name == "get_project_details"))
    properties = tool["inputSchema"]["properties"]
    assert properties["workspace"]["type"] == ["string", "null"]
    assert properties["project_name"]["type"] == "string"


async def test_list_and_read_resource(resource_manager):
    uri = resource_manager.create_file("export.csv", b"a,b\n1,2\n")

    async with connect() as client:
        listed = dump(await client.list_resources())
        read = dump(await client.read_resource(uri))

    assert uri in [resource["uri"] for resource in listed["resources"]]
    assert len(read["contents"]) == 1
    assert read["contents"][0]["uri"] == uri
    assert read["contents"][0]["text"] == "a,b\n1,2\n"
    assert read["contents"][0]["mimeType"] == "text/csv"


def test_stdio_server_writes_only_protocol_messages_to_stdout(tmp_path):
    """With the stdio transport, stdout carries the MCP messages and nothing else."""
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    env = {
        **os.environ,
        "COMET_API_KEY": os.environ.get("COMET_API_KEY", "placeholder-key"),
        # Flush every write, so that output cannot hide in a buffer.
        "PYTHONUNBUFFERED": "1",
        # The server runs from tmp_path, so make comet_mcp importable even
        # when the package is not installed.
        "PYTHONPATH": os.pathsep.join(
            filter(None, [REPO_ROOT, os.environ.get("PYTHONPATH")])
        ),
    }
    result = subprocess.run(
        [sys.executable, "-m", "comet_mcp.server", "--transport", "stdio"],
        input=json.dumps(initialize) + "\n",
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=tmp_path,
    )

    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert lines, f"no response on stdout; stderr:\n{result.stderr}"
    for line in lines:
        message = json.loads(line)
        assert message["jsonrpc"] == "2.0"
    assert any(json.loads(line).get("id") == 1 for line in lines)
    assert "Comet MCP Server Starting" in result.stderr


async def test_server_advertises_tools_and_resources():
    capabilities = dump(server.create_initialization_options().capabilities)

    assert capabilities["tools"] is not None
    assert capabilities["resources"] is not None


def test_server_sends_instructions():
    options = server.create_initialization_options()

    assert options.instructions == SERVER_INSTRUCTIONS


def test_server_instructions_name_only_registered_tools():
    """Every tool the instructions mention exists, so they can't drift."""
    import re

    words = set(re.findall(r"\b[a-z]+(?:_[a-z]+)+\b", SERVER_INSTRUCTIONS))
    mentioned = {
        word
        for word in words
        if word not in {"final_metrics", "min_metrics", "max_metrics", "comet_ml"}
    }

    assert mentioned, "expected the instructions to name some tools"
    assert mentioned <= set(registry._tools), mentioned - set(registry._tools)
