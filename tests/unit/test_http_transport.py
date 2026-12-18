"""
Tests for the streamable HTTP transport (``comet-mcp --transport http``).

They send JSON-RPC requests to the ASGI app from ``create_http_app`` in
process, so they need no network and no Comet API key: a fake
``comet_ml.API`` records the key that each request used. They run on mcp 1.x
and 2.x.
"""

import json
from contextlib import asynccontextmanager

import httpx
import pytest

import comet_mcp.session as session_module
from comet_mcp.cache import cached
from comet_mcp.server import create_http_app
from comet_mcp.session import get_comet_api
from comet_mcp.utils import registry

HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
    "Mcp-Protocol-Version": "2025-06-18",
}


class FakeAPI:
    """Stands in for comet_ml.API and remembers its key."""

    def __init__(self, api_key=None, cache=True):
        self.api_key = api_key


@pytest.fixture(autouse=True)
def fake_comet(monkeypatch):
    monkeypatch.setattr(session_module, "API", FakeAPI)
    monkeypatch.setattr(session_module, "_request_clients", type(session_module._request_clients)())
    # No server credentials: anything that reaches for them fails.
    monkeypatch.setattr(session_module, "session_context", session_module.SessionContext())


def add_tool(monkeypatch, func):
    monkeypatch.setitem(
        registry._tools,
        func.__name__,
        {
            "function": func,
            "description": func.__doc__,
            "input_schema": registry._generate_input_schema(func),
        },
    )


@asynccontextmanager
async def client_for(app, host="testserver"):
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url=f"http://{host}"
        ) as client:
            yield client


async def rpc(client, method, params=None, token=None, headers=None):
    request_headers = dict(HEADERS)
    if token is not None:
        request_headers["Authorization"] = f"Bearer {token}"
    request_headers.update(headers or {})
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    return await client.post("/mcp", json=body, headers=request_headers)


async def call_tool(client, name, arguments=None, token=None):
    response = await rpc(
        client, "tools/call", {"name": name, "arguments": arguments or {}}, token
    )
    assert response.status_code == 200, response.text
    return response.json()["result"]


async def test_health():
    async with client_for(create_http_app()) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "transport": "http"}


async def test_request_without_credentials_is_refused():
    async with client_for(create_http_app()) as client:
        response = await rpc(client, "tools/list")
    assert response.status_code == 401
    assert response.headers["www-authenticate"].startswith("Bearer")


async def test_request_with_a_non_bearer_authorization_is_refused():
    async with client_for(create_http_app()) as client:
        response = await rpc(
            client, "tools/list", headers={"Authorization": "Basic dXNlcjpwdw=="}
        )
    assert response.status_code == 401


async def test_list_tools_with_credentials():
    async with client_for(create_http_app()) as client:
        response = await rpc(client, "tools/list", token="key-a")
    assert response.status_code == 200
    names = {tool["name"] for tool in response.json()["result"]["tools"]}
    assert "list_experiments" in names


async def test_each_request_uses_its_own_key(monkeypatch):
    def which_key() -> str:
        """Return the key of the Comet client the tool gets."""
        with get_comet_api() as api:
            return api.api_key

    add_tool(monkeypatch, which_key)

    async with client_for(create_http_app()) as client:
        result_a = await call_tool(client, "which_key", token="key-a")
        result_b = await call_tool(client, "which_key", token="key-b")

    assert result_a["isError"] is False
    assert result_a["content"][0]["text"] == "key-a"
    assert result_b["content"][0]["text"] == "key-b"


async def test_cached_results_are_kept_apart_per_key(monkeypatch):
    calls = []

    @cached(ttl_seconds=300)
    def cached_key() -> str:
        """Return the key of the Comet client, cached."""
        with get_comet_api() as api:
            calls.append(api.api_key)
            return api.api_key

    add_tool(monkeypatch, cached_key)

    async with client_for(create_http_app()) as client:
        first_a = await call_tool(client, "cached_key", token="key-a")
        first_b = await call_tool(client, "cached_key", token="key-b")
        again_a = await call_tool(client, "cached_key", token="key-a")

    assert first_a["content"][0]["text"] == "key-a"
    assert first_b["content"][0]["text"] == "key-b"
    assert again_a["content"][0]["text"] == "key-a"
    # key-a's second call came from its own cache; key-b never saw it.
    assert calls == ["key-a", "key-b"]


async def test_resources_are_not_shared_between_callers(monkeypatch):
    async with client_for(create_http_app()) as client:
        listed = await rpc(client, "resources/list", token="key-a")
        read = await rpc(
            client, "resources/read", {"uri": "file:///etc/passwd"}, token="key-a"
        )

    assert listed.status_code == 200
    assert listed.json()["result"]["resources"] == []
    assert "error" in read.json()


async def test_cors_preflight_for_sandboxed_panels():
    app = create_http_app(allowed_origins=["null"])
    async with client_for(app) as client:
        response = await client.options(
            "/mcp",
            headers={
                "Origin": "null",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization, content-type",
            },
        )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "null"
    allowed = response.headers["access-control-allow-headers"].lower()
    assert "authorization" in allowed


async def test_cors_headers_on_a_call_from_an_allowed_origin():
    app = create_http_app(allowed_origins=["null"])
    async with client_for(app) as client:
        response = await rpc(
            client, "tools/list", token="key-a", headers={"Origin": "null"}
        )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "null"


async def test_no_cors_headers_unless_origins_are_allowed():
    async with client_for(create_http_app()) as client:
        response = await rpc(
            client, "tools/list", token="key-a", headers={"Origin": "null"}
        )
    assert "access-control-allow-origin" not in response.headers


async def test_server_auth_uses_the_server_credentials(monkeypatch):
    server_api = FakeAPI(api_key="server-key")
    context = session_module.session_context
    monkeypatch.setattr(context, "_api", server_api)
    monkeypatch.setattr(context, "_initialized", True)

    def which_key() -> str:
        """Return the key of the Comet client the tool gets."""
        with get_comet_api() as api:
            return api.api_key

    add_tool(monkeypatch, which_key)

    app = create_http_app(auth="server", host="localhost", port=8000)
    async with client_for(app, host="localhost:8000") as client:
        result = await call_tool(client, "which_key")

    assert result["content"][0]["text"] == "server-key"


async def test_server_auth_refuses_other_hosts():
    """With the server's credentials, a DNS-rebound request is refused."""
    app = create_http_app(auth="server", host="localhost", port=8000)
    async with client_for(app, host="attacker.example:8000") as client:
        response = await rpc(client, "tools/list")
    assert response.status_code in (400, 403, 421)


async def test_server_auth_refuses_origins_that_were_not_allowed():
    app = create_http_app(auth="server", host="localhost", port=8000)
    async with client_for(app, host="localhost:8000") as client:
        response = await rpc(
            client, "tools/list", headers={"Origin": "https://evil.example"}
        )
    assert response.status_code in (400, 403)


async def test_stdio_still_uses_the_server_credentials(monkeypatch):
    """Outside an HTTP request, tools use the server's own client."""
    server_api = FakeAPI(api_key="server-key")
    context = session_module.session_context
    monkeypatch.setattr(context, "_api", server_api)
    monkeypatch.setattr(context, "_initialized", True)

    with get_comet_api() as api:
        assert api.api_key == "server-key"
    assert session_module.current_request_key_id() is None
