"""ASGI security-gated endpoint, middleware bypass, and per-lifespan session manager
for `/mcp`.

Registered directly on exact path `/mcp` via a Starlette `Route` wrapping an ASGI
callable *class* instance (not a bare function, which Starlette would treat as a
Request->Response endpoint; and not `Mount`, which causes `POST /mcp -> 307 /mcp/`).

Security gate order:
  1. Listener port != `identity.INTERNAL_API_PORT` (18080; e.g. public door 18181) -> 404
  2. Peer IP not private non-loopback LAN (`is_private_lan`)      -> 401
  3. Host header not IP literal / `localhost` / `MCP_ALLOWED_HOSTS` -> 421
  4. Present Origin header not in `MCP_ALLOWED_ORIGINS` (default ∅) -> 403
  5. HTTP method != `POST` (prevents hanging stateless SSE on GET)  -> 405
  6. Strip spoofable identity/internal headers (`x-retrival-*`,
     `x-internal-token`) before forwarding
  7. Delegate to fresh per-lifespan `app.state.mcp_manager` (or 503 if not started)
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import unicodedata
from contextlib import asynccontextmanager
from typing import Any

from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api import identity
from core.internal_gate import is_private_lan

logger = logging.getLogger("app.mcp.endpoint")

_MCP_BYPASS_PATHS = frozenset({"/mcp"})
_DISALLOWED_UNICODE_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})


def _has_control_chars(value: str) -> bool:
    return any(unicodedata.category(ch) in _DISALLOWED_UNICODE_CATEGORIES for ch in value)


def _parse_csv_env(name: str) -> frozenset[str]:
    raw = os.environ.get(name, "")
    return frozenset(part.strip().lower().rstrip("/") for part in raw.split(",") if part.strip())


def _is_valid_port(port_str: str) -> bool:
    if not port_str or not port_str.isascii() or not port_str.isdigit():
        return False
    port = int(port_str)
    return 1 <= port <= 65535


def _is_allowed_host(host_header: str | None, allowed_hosts: frozenset[str]) -> bool:
    """Allow IP literals (immune to DNS rebinding), `localhost`, or configured hosts.

    Structure (brackets, optional `:port`, control chars, whitespace) is validated
    BEFORE checking `allowed_hosts` so wildcard entries like `foo:*` can never match
    a literal malformed `Host: foo:*` header.
    """
    if not host_header or _has_control_chars(host_header):
        return False
    raw = host_header.strip(" \t")
    if not raw or any(ch.isspace() for ch in raw):
        return False

    # Parse bracketed IPv6 literal or host[:port] first.
    if raw.startswith("["):
        end = raw.find("]")
        if end <= 1:
            return False
        hostname = raw[1:end]
        if "%" in hostname:  # reject IPv6 zone IDs in HTTP Host headers
            return False
        rest = raw[end + 1:]
        if rest:
            if not rest.startswith(":") or not _is_valid_port(rest[1:]):
                return False
        try:
            ipaddress.IPv6Address(hostname)
            return True
        except ValueError:
            return False

    if ":" in raw:
        hostname, sep, port_str = raw.rpartition(":")
        if ":" in hostname or not hostname or not sep or not _is_valid_port(port_str):
            return False
    else:
        hostname = raw

    host_low = hostname.lower()
    if host_low == "localhost":
        return True
    if "%" not in hostname:
        try:
            ipaddress.ip_address(hostname)
            return True
        except ValueError:
            pass

    lower = raw.lower()
    exact_allowed = {entry for entry in allowed_hosts if not entry.endswith(":*")}
    if lower in exact_allowed or host_low in exact_allowed or f"{host_low}:*" in allowed_hosts:
        return True
    return False


def _header_values(scope: Scope, target_name: bytes) -> list[str]:
    out: list[str] = []
    for key, value in scope.get("headers") or ():
        if key.lower() == target_name:
            out.append(value.decode("latin-1"))
    return out


def _is_stripped_identity_header(header_name: bytes) -> bool:
    low = header_name.lower()
    return low.startswith(b"x-retrival-") or low == b"x-internal-token"


async def _send_json_error(
    send: Send,
    status: int,
    detail: str,
    *,
    is_head: bool = False,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": b"" if is_head else body})


def _with_allowed_origin_header(send: Send, allowed_origin: str) -> Send:
    origin_bytes = allowed_origin.encode("latin-1")

    async def _wrapped_send(message: Message) -> None:
        if message["type"] == "http.response.start":
            headers = list(message.get("headers") or ())
            headers.append((b"access-control-allow-origin", origin_bytes))
            headers.append((b"vary", b"Origin"))
            message = {**message, "headers": headers}
        await send(message)

    return _wrapped_send


class McpBypassMiddleware:
    """Wrap an ASGI middleware so `/mcp` bypasses it completely.

    Used in `main.py` around:
      - `CORSMiddleware`: prevents wildcard CORS from short-circuiting `OPTIONS /mcp`
        or stamping `Access-Control-Allow-Origin` on rejected `/mcp` responses.
      - `CompressedRequestMiddleware`: prevents unsupported `Content-Encoding` from
        returning `415` on `/mcp` before `McpEndpoint`'s `404`/`401` gates run.
    """

    def __init__(self, app: ASGIApp, *, middleware_cls: type, **kwargs: Any) -> None:
        self._inner = app
        self._wrapped = middleware_cls(app, **kwargs)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("path") in _MCP_BYPASS_PATHS:
            await self._inner(scope, receive, send)
            return
        await self._wrapped(scope, receive, send)


class McpEndpoint:
    """Raw ASGI callable class mounted at `/mcp` via Starlette `Route`."""

    def __init__(self, app: Any) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return

        method = str(scope.get("method", "")).upper()
        is_head = method == "HEAD"

        # 1. Door check: strictly INTERNAL_API_PORT only (404 on PUBLIC_API_PORT / others).
        server = scope.get("server")
        server_port = server[1] if server and len(server) >= 2 else None
        if server_port != identity.INTERNAL_API_PORT:
            await _send_json_error(send, 404, "not found", is_head=is_head)
            return

        # 2. LAN peer check: Phase 1 /mcp is internal-admin on private non-loopback LAN only.
        client = scope.get("client")
        peer_host = client[0] if client and len(client) >= 1 else None
        if not is_private_lan(peer_host):
            await _send_json_error(send, 401, "LAN internal access required", is_head=is_head)
            return

        # 3. Host check (DNS rebinding guard): IP literal, localhost, or MCP_ALLOWED_HOSTS.
        hosts = _header_values(scope, b"host")
        allowed_hosts = _parse_csv_env("MCP_ALLOWED_HOSTS")
        if len(hosts) != 1 or not _is_allowed_host(hosts[0], allowed_hosts):
            logger.warning("mcp.reject.host peer=%s host=%r", peer_host, hosts)
            await _send_json_error(send, 421, "invalid Host header", is_head=is_head)
            return

        # 4. Origin check (Browser CSRF / DNS rebinding guard): reject untrusted Origins.
        origins = _header_values(scope, b"origin")
        matched_origin: str | None = None
        if origins:
            allowed_origins = _parse_csv_env("MCP_ALLOWED_ORIGINS")
            if len(origins) != 1 or _has_control_chars(origins[0]):
                logger.warning("mcp.reject.origin peer=%s origin=%r", peer_host, origins)
                await _send_json_error(send, 403, "forbidden Origin", is_head=is_head)
                return
            origin_clean = origins[0].strip(" \t")
            if (
                not origin_clean
                or any(ch.isspace() for ch in origin_clean)
                or origin_clean.lower().rstrip("/") not in allowed_origins
            ):
                logger.warning("mcp.reject.origin peer=%s origin=%r", peer_host, origins)
                await _send_json_error(send, 403, "forbidden Origin", is_head=is_head)
                return
            matched_origin = origin_clean

        # 5. Method check: POST only in stateless JSON mode (prevents hanging SSE on GET),
        # except CORS preflight OPTIONS for an explicitly allowed MCP_ALLOWED_ORIGINS match.
        if method == "OPTIONS" and matched_origin is not None:
            preflight_headers: list[tuple[bytes, bytes]] = [
                (b"access-control-allow-origin", matched_origin.encode("latin-1")),
                (b"access-control-allow-methods", b"POST, OPTIONS"),
                (
                    b"access-control-allow-headers",
                    b"Content-Type, Accept, Mcp-Session-Id, Mcp-Protocol-Version",
                ),
                (b"vary", b"Origin"),
                (b"content-length", b"0"),
            ]
            await send({"type": "http.response.start", "status": 204, "headers": preflight_headers})
            await send({"type": "http.response.body", "body": b""})
            return

        if method != "POST":
            await _send_json_error(
                send,
                405,
                "Method Not Allowed (use POST for stateless Streamable HTTP MCP)",
                is_head=is_head,
                extra_headers=[(b"allow", b"POST")],
            )
            return

        # 6. Strip spoofable identity/internal headers (AGENTS.md §2.3).
        sanitized_headers = [
            (k, v) for k, v in (scope.get("headers") or ())
            if not _is_stripped_identity_header(k)
        ]
        sanitized_scope = dict(scope)
        sanitized_scope["headers"] = sanitized_headers

        # 7. Delegate to active lifespan StreamableHTTPSessionManager (503 if not started).
        manager = getattr(self._app.state, "mcp_manager", None)
        if manager is None:
            await _send_json_error(
                send, 503, "MCP session manager is not initialized", is_head=is_head,
            )
            return

        out_send = _with_allowed_origin_header(send, matched_origin) if matched_origin else send
        await manager.handle_request(sanitized_scope, receive, out_send)


@asynccontextmanager
async def mcp_manager_scope(app: Any, mcp_server: Any):
    """Create a fresh stateless JSON `StreamableHTTPSessionManager` per lifespan entry.

    `StreamableHTTPSessionManager.run()` can only be invoked once per instance; creating
    a new manager on every FastAPI lifespan entry ensures repeated `TestClient(app)` runs
    and clean restarts never fail with `RuntimeError`. `app.state.mcp_manager` is only
    exposed while `manager.run()` is active so startup/shutdown races cleanly return 503.
    """
    manager = StreamableHTTPSessionManager(
        app=mcp_server._mcp_server,  # noqa: SLF001 - FastMCP's documented low-level server
        event_store=None,
        json_response=True,
        stateless=True,
        # Host/Origin strictly enforced by McpEndpoint above; pass explicit settings so
        # future SDK changes to `security_settings=None` cannot flip to default-deny 421.
        security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    async with manager.run():
        app.state.mcp_manager = manager
        try:
            yield manager
        finally:
            if getattr(app.state, "mcp_manager", None) is manager:
                app.state.mcp_manager = None
