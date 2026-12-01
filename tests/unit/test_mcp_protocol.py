"""
Protocol tests for the MCP server handlers.

These tests connect an in-process mcp Client to ``comet_mcp.server.server``,
so they exercise the handler registration and result types of the installed
mcp SDK. They do not need a Comet API key.
"""

import pytest
from mcp import Client

import comet_mcp.resources as resources_module
from comet_mcp.resources import ResourceManager
from comet_mcp.server import server
from comet_mcp.utils import registry


@pytest.fixture
def resource_manager(tmp_path, monkeypatch):
    """Use an isolated resource manager for each test."""
    manager = ResourceManager(base_dir=str(tmp_path))
    monkeypatch.setattr(resources_module, "_resource_manager", manager)
    return manager


async def test_list_tools_returns_registered_tools():
    async with Client(server) as client:
        result = await client.list_tools()

    names = {tool.name for tool in result.tools}
    assert names == {tool.name for tool in registry.get_tools()}
    assert "list_experiments" in names


async def test_call_tool_returns_text_content():
    async with Client(server) as client:
        result = await client.call_tool("no_such_tool", {})

    assert not result.is_error
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    assert result.content[0].text == "Unknown tool: no_such_tool"


async def test_call_tool_reports_unexpected_failure_as_tool_error(monkeypatch):
    def boom(name, arguments):
        raise RuntimeError("registry failure")

    monkeypatch.setattr(registry, "call_tool", boom)

    async with Client(server) as client:
        result = await client.call_tool("list_experiments", {})

    assert result.is_error
    assert "registry failure" in result.content[0].text


async def test_list_and_read_resource(resource_manager):
    uri = resource_manager.create_file("export.csv", b"a,b\n1,2\n")

    async with Client(server) as client:
        listed = await client.list_resources()
        read = await client.read_resource(uri)

    assert uri in [str(resource.uri) for resource in listed.resources]
    assert len(read.contents) == 1
    assert read.contents[0].text == "a,b\n1,2\n"
    assert read.contents[0].mime_type == "text/csv"
