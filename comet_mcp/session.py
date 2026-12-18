#!/usr/bin/env python3
"""
Session management for MCP server with comet_ml.API() singleton access.
"""

import hashlib
import os
import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Generator, Iterator, Optional

import comet_ml
from comet_ml import API
from opentelemetry import trace

from comet_mcp.telemetry import get_tracer

# The Comet credentials of the request being handled, when the server is
# hosted over HTTP and each caller sends its own API key or project token. A
# ContextVar keeps concurrent requests apart: each request sees only its own
# client, including in threads started with contextvars copied.
_request_api: ContextVar[Optional[API]] = ContextVar("comet_request_api", default=None)
_request_key_id: ContextVar[Optional[str]] = ContextVar(
    "comet_request_key_id", default=None
)

# API clients made for request credentials, most recently used last. Making a
# client is cheap, but reusing one keeps its HTTP connection pool. Project
# tokens are short-lived, so the number of distinct keys grows; the bound
# drops the least recently used clients.
_MAX_REQUEST_CLIENTS = 256
_request_clients: "OrderedDict[str, API]" = OrderedDict()
_request_clients_lock = threading.Lock()


def key_id(api_key: str) -> str:
    """Return a stable id for an API key that does not reveal the key."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:32]


def _client_for_key(api_key: str) -> API:
    """Return the API client for a key, making one if needed."""
    kid = key_id(api_key)
    with _request_clients_lock:
        client = _request_clients.get(kid)
        if client is not None:
            _request_clients.move_to_end(kid)
            return client
    # See SessionContext.initialize for why cache=False.
    client = API(api_key=api_key, cache=False)
    with _request_clients_lock:
        _request_clients[kid] = client
        _request_clients.move_to_end(kid)
        while len(_request_clients) > _MAX_REQUEST_CLIENTS:
            _request_clients.popitem(last=False)
    return client


@contextmanager
def request_credentials(api_key: str) -> Iterator[API]:
    """Use the given Comet API key or project token for the current request.

    Inside the block, get_comet_api() and the session context return a
    client for this key instead of the server's own, and the tool cache is
    kept apart from other keys' entries.
    """
    client = _client_for_key(api_key)
    api_token = _request_api.set(client)
    kid_token = _request_key_id.set(key_id(api_key))
    try:
        yield client
    finally:
        _request_key_id.reset(kid_token)
        _request_api.reset(api_token)


def current_request_key_id() -> Optional[str]:
    """Return the id of the current request's key, or None outside a request."""
    return _request_key_id.get()


class SessionContext:
    """Context manager for comet_ml.API() singleton access.

    Inside request_credentials(), it gives the request's client instead.
    """

    def __init__(self):
        self._api: Optional[API] = None
        self._initialized = False

    def initialize(self):
        """Initialize the comet_ml.API() instance with configuration."""
        if self._initialized:
            return

        tracer = get_tracer("comet-mcp.session")
        with tracer.start_as_current_span("session.initialize") as span:
            try:
                # Get API key from parameter or environment.
                # cache=False: the comet_ml cache never expires, so in this
                # long-running server it would keep returning the first
                # metrics fetched for a running experiment. Tool results are
                # cached with a TTL in cache.py instead.
                self._api = API(cache=False)
                self._initialized = True
                span.set_attribute("session.initialized", True)

                # Try to get workspace info if available
                try:
                    workspace = self._api.get_default_workspace()
                    span.set_attribute("session.workspace", workspace)
                except Exception:
                    pass  # Workspace may not be available yet
            except Exception as e:
                span.record_exception(e)
                span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
                span.set_attribute("session.initialized", False)
                raise

    @property
    def api(self) -> API:
        """Get the comet_ml.API() instance."""
        request_api = _request_api.get()
        if request_api is not None:
            return request_api
        if not self._initialized or self._api is None:
            raise RuntimeError("Session not initialized. Call initialize() first.")
        return self._api

    def is_initialized(self) -> bool:
        """Check if the session is initialized."""
        return self._initialized or _request_api.get() is not None

    def reset(self):
        """Reset the session (useful for testing or reconfiguration)."""
        self._api = None
        self._initialized = False


# Global session context instance
session_context = SessionContext()


@contextmanager
def get_comet_api() -> Generator[API, None, None]:
    """
    Context manager to get the comet_ml.API() instance.

    Usage:
        with get_comet_api() as api:
            experiments = api.get_experiments()
    """
    tracer = get_tracer("comet-mcp.session")
    with tracer.start_as_current_span("session.get_api") as span:
        if not session_context.is_initialized():
            span.set_status(
                trace.Status(trace.StatusCode.ERROR, "Session not initialized")
            )
            raise RuntimeError(
                "Session not initialized. Call session_context.initialize() first."
            )

        span.set_attribute("session.initialized", True)
        yield session_context.api


def initialize_session():
    """Initialize the global session context."""
    session_context.initialize()


def get_session_context() -> SessionContext:
    """Get the global session context instance."""
    return session_context
