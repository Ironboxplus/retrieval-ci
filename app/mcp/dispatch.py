"""In-process ASGI dispatch, strict scope validation, timeout budgets, and logging
for the embedded Streamable HTTP `/mcp` server (`app/mcp/`).

Every tool call opens a per-request `httpx.AsyncClient` backed by
`httpx.ASGITransport(app=_InnerAsgiShim(app, ...), raise_app_exceptions=False, client=<peer>)`
with `Accept-Encoding: identity`, `trust_env=False`, and `RetrievalClient(..., compress_requests=False)`:
  - reuses all existing REST routes, auth/door checks, error mapping, and `format_*`;
  - avoids circular imports into `main.py`;
  - avoids redundant zstd compress/decompress on in-process hops;
  - preserves unhandled 5xx tracebacks via `_InnerAsgiShim` (which `ASGITransport`
    with `raise_app_exceptions=False` would otherwise discard silently);
  - pins `scope["server"]` directly so port 80 / unusual host strings cannot break
    `app.api.identity._server_port()`;
  - wraps every call in `anyio.fail_after(timeout_s)` (since `ASGITransport` ignores
    `httpx.Timeout`) and distinguishes timeout vs inner `TimeoutError` vs cancellation.
"""
from __future__ import annotations

import logging
import os
import time
import unicodedata
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import PureWindowsPath
from typing import Any, TypeVar

import anyio
import httpx
from starlette.types import ASGIApp, Receive, Scope, Send

from app.api import identity
from app.services.scope_paths import canonicalize_scope_path, scope_looks_like_path
from mcp_server.backend import RetrievalClient

logger = logging.getLogger("app.mcp.dispatch")

T = TypeVar("T")

# Aligned with RetrievalClient.DEFAULT_TIMEOUT_READ_S (180s) so cold rerank / heavy hybrid
# searches do not time out prematurely and trigger client retries that pile up `to_thread`
# workers (cancelling an async wait does not abort already-running threadpool work).
TIMEOUT_SEARCH_CODE_S = 180.0
TIMEOUT_INTERACTIVE_S = 180.0
TIMEOUT_HEAVY_DOC_S = 180.0
TIMEOUT_DUPLICATES_S = 300.0

_DISALLOWED_UNICODE_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})


def _has_control_or_format_chars(value: str) -> bool:
    return any(unicodedata.category(ch) in _DISALLOWED_UNICODE_CATEGORIES for ch in value)


def _has_disallowed_whitespace(value: str) -> bool:
    """Reject non-ASCII whitespace (e.g. U+00A0, U+2003) and CR/LF/VT/FF."""
    return any(ch.isspace() and ch != " " for ch in value)


def resolve_remote_scope(
    raw: str | None,
    *,
    arg_name: str,
    allow_wildcard: bool = False,
) -> str:
    """Validate and canonicalize an explicit absolute scope path for remote `/mcp`.

    Never expands `~` and never resolves `.` or relative paths against the server's
    working directory. Rejects blank, Unicode control/format/separator chars (Cc/Cf/Zl/Zp),
    non-ASCII whitespace, drive-relative (`\\foo`), incomplete UNC (`//server`), device
    (`\\\\?\\`), relative, and tilde inputs fail-closed so the compute host's directory can
    never leak into a caller's project namespace.
    """
    if not isinstance(raw, str) or not raw.strip(" "):
        hint = " (or '*' for all scopes)" if allow_wildcard else ""
        raise ValueError(
            f"{arg_name} is required on this remote MCP endpoint: pass an explicit absolute "
            f"path{hint} such as 'C:/Users/Arc/Prd/retrival' or '/srv/repo', or call "
            "index_inventory() to discover stored scope paths."
        )
    if _has_control_or_format_chars(raw) or _has_disallowed_whitespace(raw):
        raise ValueError(
            f"{arg_name}={raw!r} contains disallowed control, invisible, or non-ASCII "
            "whitespace characters; pass a clean absolute path."
        )
    text = raw.strip(" ")
    if allow_wildcard and text == "*":
        return "*"
    if text == "." or text == ".." or text.startswith(("~", "./", ".\\", "../", "..\\")):
        raise ValueError(
            f"{arg_name}={raw!r} is relative or uses '~'. This remote MCP server has no "
            "access to your working directory — pass an explicit absolute path or call "
            "index_inventory() to discover stored scope paths."
        )
    if text.startswith("\\") and not text.startswith("\\\\"):
        raise ValueError(
            f"{arg_name}={raw!r} is a drive-relative Windows path; pass an explicit "
            "drive-letter path such as 'C:/Users/Arc/Prd/retrival' or a full UNC share."
        )
    win_path = PureWindowsPath(text)
    if win_path.drive.startswith(("\\\\?\\", "\\\\.\\")):
        raise ValueError(
            f"{arg_name}={raw!r} is a Windows device/extended-length path; pass an "
            "ordinary drive-letter or UNC path instead."
        )
    if text.startswith(("//", "\\\\")) and not win_path.root:
        raise ValueError(
            f"{arg_name}={raw!r} is an incomplete UNC path (missing share name); "
            "pass '//server/share/...' or an explicit absolute path."
        )
    normalized = canonicalize_scope_path(text)
    if not normalized or not scope_looks_like_path(normalized):
        raise ValueError(
            f"{arg_name}={raw!r} must be an explicit absolute path (e.g. "
            "'C:/Users/Arc/Prd/retrival' or '/srv/repo'), not a bare name or relative path. "
            "Call index_inventory() to list stored scope paths."
        )
    return normalized


def _extract_peer_and_server(ctx: Any) -> tuple[tuple[str, int], str, int]:
    """Read `(peer_tuple, server_host, server_port)` from FastMCP's `Context` fail-closed."""
    try:
        req_ctx = ctx.request_context
    except (AttributeError, ValueError) as exc:
        raise RuntimeError(
            "remote MCP tool invoked without an active HTTP request context"
        ) from exc
    request = getattr(req_ctx, "request", None) if req_ctx is not None else None
    scope = getattr(request, "scope", None) if request is not None else None
    if not isinstance(scope, dict):
        raise RuntimeError("remote MCP tool invoked without an active HTTP request context")

    raw_client = scope.get("client")
    if (
        isinstance(raw_client, (tuple, list))
        and len(raw_client) >= 2
        and isinstance(raw_client[0], str)
        and raw_client[0]
        and type(raw_client[1]) is int
        and 0 <= raw_client[1] <= 65535
    ):
        peer = (raw_client[0], raw_client[1])
    else:
        raise RuntimeError("remote MCP request missing valid peer client address in ASGI scope")

    raw_server = scope.get("server")
    if (
        isinstance(raw_server, (tuple, list))
        and len(raw_server) >= 2
        and isinstance(raw_server[0], str)
        and raw_server[0]
        and type(raw_server[1]) is int
        and 1 <= raw_server[1] <= 65535
    ):
        server_host, server_port = raw_server[0], raw_server[1]
    else:
        raise RuntimeError("remote MCP request missing valid server address in ASGI scope")

    if server_port != identity.INTERNAL_API_PORT:
        raise RuntimeError(
            f"remote MCP dispatch refused on non-internal port {server_port}"
        )
    return peer, server_host, server_port


class _InnerAsgiShim:
    """Pins `scope["server"]` and logs unhandled app exceptions before `ASGITransport`
    swallows them under `raise_app_exceptions=False`."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        tool_name: str,
        peer: tuple[str, int],
        server: tuple[str, int],
    ) -> None:
        self._app = app
        self._tool_name = tool_name
        self._peer = peer
        self._server = server

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            scope = {**scope, "server": self._server}
        try:
            await self._app(scope, receive, send)
        except Exception:
            logger.exception(
                "mcp.asgi.unhandled tool=%s peer=%s method=%s path=%s",
                self._tool_name,
                self._peer[0],
                scope.get("method", "?"),
                scope.get("path", "?"),
            )
            raise


@asynccontextmanager
async def open_request_client(app: Any, ctx: Any, *, tool_name: str = "mcp"):
    """Build a per-request in-process `RetrievalClient` over `httpx.ASGITransport`."""
    peer, server_host, server_port = _extract_peer_and_server(ctx)
    base_url = f"http://127.0.0.1:{server_port}"

    headers = {"Accept-Encoding": "identity"}
    # Outer `_internal_token_gate` and `McpEndpoint` already admitted this request;
    # re-attach the server's configured INTERNAL_TOKEN on the trusted in-process hop so
    # deployments with INTERNAL_TOKEN + INTERNAL_TOKEN_TRUST_LAN=0 do not 401 themselves.
    internal_token = os.environ.get("INTERNAL_TOKEN", "").strip()
    if internal_token:
        headers["X-Internal-Token"] = internal_token

    shim = _InnerAsgiShim(
        app,
        tool_name=tool_name,
        peer=peer,
        server=(server_host, server_port),
    )
    transport = httpx.ASGITransport(
        app=shim,
        raise_app_exceptions=False,
        client=peer,
    )
    async with httpx.AsyncClient(
        transport=transport,
        base_url=base_url,
        headers=headers,
        trust_env=False,
    ) as http_client:
        yield RetrievalClient(
            base_url=base_url,
            client=http_client,
            compress_requests=False,
        )


async def run_remote_tool(
    app: Any,
    ctx: Any,
    *,
    tool_name: str,
    timeout_s: float,
    fn: Callable[[RetrievalClient], Awaitable[T]],
) -> T:
    """Execute one remote MCP tool with explicit timeout, 5xx logging, and timing."""
    peer, _, _ = _extract_peer_and_server(ctx)
    t0 = time.perf_counter()
    outcome = "ok"
    cancel_scope = None
    try:
        async with open_request_client(app, ctx, tool_name=tool_name) as client:
            with anyio.fail_after(timeout_s) as cancel_scope:
                return await fn(client)
    except TimeoutError:
        if cancel_scope is not None and cancel_scope.cancelled_caught:
            outcome = "timeout"
            logger.warning(
                "mcp.tool.timeout tool=%s peer=%s timeout_s=%.1f elapsed_ms=%.0f",
                tool_name, peer[0], timeout_s, (time.perf_counter() - t0) * 1000,
            )
            raise TimeoutError(
                f"{tool_name} timed out after {timeout_s:.1f}s on the server; "
                "retry or narrow filters."
            ) from None
        outcome = "TimeoutError"
        raise
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code if exc.response is not None else 0
        outcome = f"http_{status}"
        if status >= 500:
            path = exc.request.url.path if exc.request is not None else "?"
            logger.error(
                "mcp.tool.upstream_5xx tool=%s peer=%s status=%d path=%s detail=%s",
                tool_name, peer[0], status, path, str(exc)[:400],
            )
        raise
    except BaseException as exc:
        if isinstance(exc, anyio.get_cancelled_exc_class()):
            outcome = "cancelled"
        else:
            outcome = type(exc).__name__
        raise
    finally:
        logger.info(
            "mcp.tool.call tool=%s peer=%s outcome=%s elapsed_ms=%.0f",
            tool_name, peer[0], outcome, (time.perf_counter() - t0) * 1000,
        )
