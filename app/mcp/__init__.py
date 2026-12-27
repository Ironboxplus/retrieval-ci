"""Embedded stateless Streamable HTTP MCP endpoint (`/mcp`) for compute `.88`.

Public wiring API for `main.py`:
  - `install_streamable_mcp(app)`: builds the 26-tool FastMCP server, attaches it to
    `app.state.streamable_mcp`, and registers `Route("/mcp", McpEndpoint(app), ...)`
    outside the OpenAPI schema (must be called before the SPA catch-all route).
  - `mcp_lifespan(app)`: async context manager entered inside `main.py`'s `lifespan`,
    creating a fresh stateless JSON `StreamableHTTPSessionManager` per lifespan entry.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from starlette.routing import Route

from app.mcp.endpoint import McpBypassMiddleware, McpEndpoint, mcp_manager_scope
from app.mcp.tools import REMOTE_MULTI_QUERY_TOOL_NAMES, REMOTE_TOOL_NAMES, build_remote_mcp

__all__ = [
    "McpBypassMiddleware",
    "REMOTE_MULTI_QUERY_TOOL_NAMES",
    "REMOTE_TOOL_NAMES",
    "build_remote_mcp",
    "install_streamable_mcp",
    "mcp_lifespan",
]


def install_streamable_mcp(app: Any) -> Any:
    """Attach the embedded remote MCP server and register exact `Route('/mcp')`."""
    mcp_server = build_remote_mcp(app)
    app.state.streamable_mcp = mcp_server
    app.state.mcp_manager = None
    app.router.routes.append(
        Route("/mcp", McpEndpoint(app), methods=None, include_in_schema=False)
    )
    return mcp_server


@asynccontextmanager
async def mcp_lifespan(app: Any):
    """Run a fresh per-lifespan Streamable HTTP session manager for `app`."""
    mcp_server = getattr(app.state, "streamable_mcp", None)
    if mcp_server is None:
        raise RuntimeError(
            "install_streamable_mcp(app) must be called before entering mcp_lifespan(app)"
        )
    async with mcp_manager_scope(app, mcp_server) as manager:
        yield manager
