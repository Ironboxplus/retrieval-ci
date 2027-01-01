"""Real-daemon, real-subprocess tests for `retrieval-mcp 0.5.17`:
  - `--local-only` 9-tool companion MCP mode (zero overlap with remote `/mcp` 26 tools);
  - single daemon serving BOTH 35-tool full sessions and 9-tool `--local-only` sessions;
  - watcher resumption hook (`on_local_session_start`) receiving bound `CLIENT_CWD`;
  - `index_code_status` resolving `import-...` handles from `import_public_code_repo`;
  - direct local CLI subcommands (`index`, `index --wait`, `index-status`, `delete-code`,
    `delete-docs`, `download-pdf`, `download`, `import-public`) routed through the thin
    shim with zero FastMCP/SDK/httpx/anyio imports, UTF-8 stdout, and exact exit codes;
  - `stdio-server --local-only` parity across both `mcp_plugin` and `mcp_server`;
  - format contract tests for `_extract_code_job_id` / `_extract_code_job_state` and
    CLI argument parity with tool `inputSchema`s.
"""
from __future__ import annotations

import asyncio
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.mcp.descriptions import REMOTE_DESCRIPTIONS
from mcp_plugin import retrieval_mcp_daemon as daemon

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mcp_plugin" / "retrieval_mcp_cli.py"
PLUGIN_SCRIPT = REPO_ROOT / "mcp_plugin" / "retrieval_mcp.py"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _LocalCliBackendHandler(http.server.BaseHTTPRequestHandler):
    """Real loopback HTTP stub backend covering index/delete/download routes."""

    state: dict[str, Any] = {}

    def log_message(self, *args: object) -> None:
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/api/index/policy"):
            self.state.setdefault("policy_gets", []).append(self.path)
            self._send_json({
                "auto_refresh": bool(self.state.get("auto_refresh", False)),
                "respect_gitignore": True,
                "exclude_globs": [],
                "min_check_interval_s": 300,
            })
        elif self.path.startswith("/api/public-code/jobs/"):
            job_id = self.path.split("/api/public-code/jobs/", 1)[1].split("?", 1)[0]
            self._send_json({
                "job_id": job_id,
                "operation": "index",
                "status": "completed",
                "progress": 1.0,
            })
        elif self.path.startswith("/api/index/scope-overlap"):
            self._send_json({"ancestor_blocks": [], "ancestor_widenings": [], "child_warnings": []})
        elif self.path.startswith("/api/index/inventory"):
            self.state.setdefault("inventory_gets", []).append(self.path)
            self._send_json({"totals": {"users": 0, "hosts": 0, "projects": 0, "files": 0, "chunks": 0}, "users": []})
        elif self.path.startswith("/api/code/jobs/"):
            job_id = self.path.split("/api/code/jobs/", 1)[1].split("?", 1)[0]
            polls = self.state.get("job_polls", 0) + 1
            self.state["job_polls"] = polls
            if self.state.get("fail_job"):
                self._send_json({
                    "job_id": job_id,
                    "status": "failed",
                    "project": self.state.get("last_project", "/tmp/repo"),
                    "progress": 0.5,
                    "chunks_done": 0,
                    "chunks_total": 1,
                    "error": "simulated embed failure",
                })
                return
            status_val = "running" if polls < 2 else "completed"
            payload: dict[str, Any] = {
                "job_id": job_id,
                "status": status_val,
                "project": self.state.get("last_project", "/tmp/repo"),
                "progress": 0.5 if status_val == "running" else 1.0,
                "chunks_done": 0 if status_val == "running" else 1,
                "chunks_total": 1,
                "indexed": 0 if status_val == "running" else 1,
            }
            if status_val == "completed":
                payload["scope_notice"] = "Notice: 0 duplicate pairs found."
            self._send_json(payload)
        elif self.path.startswith("/api/code/jobs"):
            self._send_json({"jobs": []})
        elif self.path == "/api/papers/stub-paper-1/pdf":
            self._send_bytes(b"%PDF-1.7\nstub-pdf-bytes\n", "application/pdf")
        elif self.path == "/api/papers/stub-paper-1/markdown":
            self._send_bytes("# Stub Paper — Unicode Title\n".encode("utf-8"), "text/markdown; charset=utf-8")
        else:
            self._send_json({})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        payload = json.loads(raw.decode("utf-8")) if raw else {}
        if self.path == "/api/code/index":
            self.state["last_project"] = payload.get("project", "")
            self.state["job_polls"] = 0
            self._send_json({
                "job_id": "backend-job-1",
                "status": "running",
                "project": payload.get("project", ""),
                "progress": 0.25,
                "chunks_done": 0,
                "chunks_total": 1,
                "indexed": 0,
            }, status=202)
        elif self.path == "/api/index/policy":
            self._send_json(payload)
        elif self.path == "/api/index/report":
            self._send_json({"total_files": len(payload.get("files") or [])})
        elif self.path == "/api/journal/docs/reconcile":
            self._send_json({"removed_entries": 0})
        else:
            self._send_json({})

    def do_DELETE(self) -> None:  # noqa: N802
        if self.path.startswith("/api/code"):
            self._send_json({"deleted": 3, "catalog_removed": 1})
        elif self.path.startswith("/api/journal/docs"):
            self._send_json({"removed_entries": 2, "deleted_vectors": 4, "catalog_removed": 1})
        else:
            self._send_json({})


@pytest.fixture()
def isolated_daemon_env(tmp_path: Path):
    backend_state: dict[str, Any] = {}

    class _Handler(_LocalCliBackendHandler):
        state = backend_state

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    backend_port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    state_dir = tmp_path / "state"
    shim_dir = tmp_path / "shims"
    http_port = _free_port()
    raw_port = _free_port()
    env = {
        **os.environ,
        "RETRIEVAL_API_URL": f"http://127.0.0.1:{backend_port}",
        "RETRIEVAL_MCP_STATE_DIR": str(state_dir),
        "RETRIEVAL_MCP_TEST_PORT": str(http_port),
        "RETRIEVAL_MCP_TEST_RAW_PORT": str(raw_port),
        "RETRIEVAL_MCP_TEST_SHIM_DIR": str(shim_dir),
        "NO_PROXY": "127.0.0.1,localhost,::1",
        "no_proxy": "127.0.0.1,localhost,::1",
    }
    env.pop("RETRIEVAL_API_KEY", None)
    env.pop("RETRIVAL_API_KEY", None)

    yield env, state_dir, shim_dir, backend_state

    subprocess.run(
        [sys.executable, str(CLI), "stop", "--state-dir", str(state_dir)],
        env=env, capture_output=True, timeout=15, check=False,
    )
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


# --------------------------------------------------------------------------- #
# 1. Exact partition & build_local_mcp surface parity
# --------------------------------------------------------------------------- #

def test_remote_and_local_surfaces_form_exact_disjoint_partition_of_35_tools():
    remote_names = frozenset(REMOTE_DESCRIPTIONS.keys())
    local_names = daemon.LOCAL_TOOL_SURFACE_NAMES
    full_names = daemon.TOOL_SURFACE_NAMES

    assert len(remote_names) == 26
    assert len(local_names) == 9
    assert remote_names & local_names == frozenset()
    assert remote_names | local_names == full_names


def test_build_local_mcp_matches_plugin_and_repository_and_pinned_digests():
    from mcp_plugin import retrieval_mcp as plugin
    from mcp_server import server as repository_server

    plugin_local = daemon.build_local_mcp(plugin.mcp)
    repo_local = daemon.build_local_mcp(repository_server.mcp)

    plugin_tools = asyncio.run(plugin_local.list_tools())
    repo_tools = asyncio.run(repo_local.list_tools())

    plugin_surface = daemon.canonical_tool_surface(plugin_tools)
    repo_surface = daemon.canonical_tool_surface(repo_tools)

    assert {entry["name"] for entry in plugin_surface} == daemon.LOCAL_TOOL_SURFACE_NAMES
    assert plugin_surface == repo_surface
    for tool in plugin_tools:
        assert tool.outputSchema is None

    local_digests = daemon.tool_surface_field_digests(plugin_tools)
    for name in daemon.LOCAL_TOOL_SURFACE_NAMES:
        assert local_digests[name] == daemon.TOOL_SURFACE_FIELD_DIGESTS[name]


def test_cli_tool_argument_names_match_published_input_schemas():
    from mcp_plugin import retrieval_mcp as plugin

    tools_by_name = {t.name: t for t in asyncio.run(plugin.mcp.list_tools())}
    cases = [
        (["index", ".", "--incremental", "--no-gitignore", "--no-refresh", "--no-docs", "--exclude", "*.tmp"], "index_code"),
        (["index-status", "abc12345"], "index_code_status"),
        (["delete-code", "/tmp/repo"], "delete_code"),
        (["delete-docs", "/tmp/repo"], "delete_journal_docs"),
        (["download-pdf", "paper-1", "--save-path", "./out.pdf", "--overwrite"], "download_paper_pdf"),
        (["download", "paper-1", "paper-2", "--save-dir", "./out", "--artifacts", "both", "--overwrite"], "download_papers"),
        (["import-public", "/tmp/clone", "--domain", "ml", "--source-id", "demo"], "import_public_code_repo"),
    ]
    for argv, expected_tool in cases:
        parsed = daemon._parse_control_args(argv)
        tool_name, args = daemon._cli_tool_request(parsed)
        assert tool_name == expected_tool
        schema_props = set(tools_by_name[tool_name].inputSchema["properties"].keys())
        assert set(args.keys()) <= schema_props, f"{tool_name} extra keys: {set(args.keys()) - schema_props}"


def test_receipt_and_status_parsers_match_real_plugin_formatters():
    from mcp_plugin import retrieval_mcp as plugin

    job_id = "0123456789abcdef0123456789abcdef"
    started = (
        f"Indexing started in the background — job {job_id} [preparing] "
        "(scope='/srv/repo'). Local scanning..."
    )
    already = (
        f"Code indexing is already running for project '/srv/repo' — job "
        f"{job_id} [preparing]. Poll index_code_status(job_id={job_id!r});"
    )
    assert daemon._extract_code_job_id(started) == job_id
    assert daemon._extract_code_job_id(already) == job_id
    # A path containing 'job deadbeef' must not shadow the real job_id
    path_trap = (
        f"Code indexing is already running for project '/tmp/job deadbeef00' — job "
        f"{job_id} [preparing]. Poll index_code_status(job_id={job_id!r});"
    )
    assert daemon._extract_code_job_id(path_trap) == job_id
    assert daemon._extract_code_job_id("no job here") is None

    for status_name in ("preparing", "queued", "running", "completed", "failed", "cancelled"):
        line = "Job " + plugin._fmt_job_line({
            "job_id": job_id,
            "status": status_name,
            "project": "/srv/repo",
            "progress": 1.0 if status_name == "completed" else 0.5,
            "chunks_done": 1,
            "chunks_total": 1,
        })
        assert daemon._extract_code_job_state(line) == status_name
        # Prepended scope_notice above `Job <id> [...]` must still parse cleanly
        noticed = f"One-time duplicate summary.\n\n{line}"
        assert daemon._extract_code_job_state(noticed) == status_name
    assert daemon._extract_code_job_state("Job abc not found — it may have finished") is None


# --------------------------------------------------------------------------- #
# 2. P0 #2: index_code_status resolves import-... handles (plugin & repo, real HTTP)
# --------------------------------------------------------------------------- #

def test_index_code_status_resolves_public_import_handle_against_real_http(
    isolated_daemon_env, monkeypatch: pytest.MonkeyPatch,
):
    from mcp_plugin import retrieval_mcp as plugin
    from mcp_server import server as repo_server
    from mcp_server.backend import RetrievalClient

    env, _, _, _ = isolated_daemon_env
    backend_url = env["RETRIEVAL_API_URL"]
    handle = "import-deadbeef1234"
    entry = {"phase": "submitted", "source_id": "demo", "head": "abcdef1234567890", "job_id": "pub-9"}

    monkeypatch.setattr(plugin, "BASE_URL", backend_url)
    monkeypatch.setattr(plugin, "_CLIENT", None)
    monkeypatch.setitem(plugin._PUBLIC_IMPORTS, handle, entry)

    monkeypatch.setattr(repo_server, "_client", RetrievalClient(base_url=backend_url))
    monkeypatch.setitem(repo_server._PUBLIC_IMPORTS, handle, entry)

    async def _run():
        p_res = await plugin.index_code_status(handle)
        s_res = await repo_server.index_code_status(handle)
        await repo_server._client.aclose()
        return p_res, s_res

    plugin_result, server_result = asyncio.run(_run())
    for result in (plugin_result, server_result):
        assert f"Public code import {handle} [submitted] demo" in result
        assert "Public code job pub-9 [completed]" in result


def test_cli_keyboard_interrupt_returns_130(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    captured: list[str] = []
    monkeypatch.setattr(daemon, "_write_utf8_stderr", captured.append)

    def _interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(daemon, "_ensure_daemon", _interrupt)
    code = daemon.run_thin_cli(
        ["index-status", "--state-dir", str(tmp_path / "rt")],
        serve_command=[str(PLUGIN_SCRIPT)],
    )
    assert code == 130
    assert any("continues in the background" in line for line in captured)


# --------------------------------------------------------------------------- #
# 3. Real singleton daemon: full (35) + --local-only (9) + watcher + CLI
# --------------------------------------------------------------------------- #

def test_single_daemon_serves_full_and_local_only_and_thin_cli_subcommands(
    isolated_daemon_env, tmp_path: Path,
):
    env, state_dir, shim_dir, _backend_state = isolated_daemon_env
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    (repo_dir / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    out_dir = tmp_path / "downloads"

    # Boot the singleton daemon from a DIFFERENT working directory (`elsewhere`) so
    # daemon `os.getcwd()` != `repo_dir`. Any relative-path CLI or --local-only call
    # from `repo_dir` can now succeed ONLY if `client_cwd` truly crosses the raw handshake.
    r_boot = subprocess.run(
        [sys.executable, str(CLI), "start", "--state-dir", str(state_dir)],
        env=env, cwd=str(elsewhere), capture_output=True, text=True, timeout=30, check=True,
    )
    assert json.loads(r_boot.stdout)["running"] is True

    # A. Direct CLI `index --wait` with OMITTED path (defaults to '.' resolved against
    # CLI subprocess `cwd=repo_dir`, NOT the daemon's `elsewhere` cwd!)
    r_idx = subprocess.run(
        [sys.executable, str(CLI), "index", "--no-refresh", "--wait", "--poll-interval", "0.1"],
        env=env, cwd=str(repo_dir), capture_output=True, timeout=60, check=False,
    )
    stdout_idx = r_idx.stdout.decode("utf-8")
    assert r_idx.returncode == 0, f"stderr={r_idx.stderr.decode('utf-8', 'replace')} stdout={stdout_idx}"
    assert "scope=" in stdout_idx and "[completed]" in stdout_idx
    assert "sample_repo" in _backend_state.get("last_project", "").lower()
    assert "elsewhere" not in _backend_state.get("last_project", "").lower()

    # Verify CLI shim stayed lightweight (zero FastMCP / MCP SDK / httpx / anyio)
    shim_records = [json.loads(p.read_text(encoding="utf-8")) for p in shim_dir.glob("shim-*.json")]
    assert shim_records, "expected shim evidence from CLI invocation"
    for rec in shim_records:
        assert rec["full_server_loaded"] is False
        assert rec["mcp_sdk_loaded"] is False
        assert rec["httpx_loaded"] is False
        assert rec["anyio_loaded"] is False

    # Capture singleton daemon PID so we prove --local-only + full reuse the SAME daemon
    r_status = subprocess.run(
        [sys.executable, str(CLI), "status", "--state-dir", str(state_dir)],
        env=env, capture_output=True, text=True, timeout=15, check=True,
    )
    status_before = json.loads(r_status.stdout)
    assert status_before["running"] is True
    assert status_before["protocol_schema"] == daemon.DAEMON_PROTOCOL_SCHEMA_VERSION == 3
    daemon_pid = status_before["pid"]

    # B. Connect BOTH a default (35-tool) stdio client AND a --local-only (9-tool) stdio
    # client to the SAME singleton daemon!
    async def _check_both_surfaces():
        full_params = StdioServerParameters(
            command=sys.executable, args=[str(CLI)], env=env, cwd=str(repo_dir),
        )
        local_params = StdioServerParameters(
            command=sys.executable, args=[str(CLI), "--local-only"], env=env, cwd=str(repo_dir),
        )
        async with stdio_client(full_params) as (fr, fw), stdio_client(local_params) as (lr, lw):
            async with ClientSession(fr, fw) as full_sess, ClientSession(lr, lw) as local_sess:
                full_init = await full_sess.initialize()
                local_init = await local_sess.initialize()
                assert full_init.serverInfo.name == "retrieval"
                assert local_init.serverInfo.name == "retrieval-local"
                assert "Local-disk companion tools" in (local_init.instructions or "")

                full_tools = {t.name for t in (await full_sess.list_tools()).tools}
                local_tools = {t.name for t in (await local_sess.list_tools()).tools}
                assert full_tools == daemon.TOOL_SURFACE_NAMES
                assert local_tools == daemon.LOCAL_TOOL_SURFACE_NAMES
                assert len(local_tools) == 9

                # Call a local tool over --local-only session
                st = await local_sess.call_tool("index_code_status", {})
                assert not st.isError

    asyncio.run(_check_both_surfaces())

    # Confirm the singleton PID did NOT change (one shared daemon!)
    r_status_after = subprocess.run(
        [sys.executable, str(CLI), "status", "--state-dir", str(state_dir)],
        env=env, capture_output=True, text=True, timeout=15, check=True,
    )
    assert json.loads(r_status_after.stdout)["pid"] == daemon_pid

    # C. Unsupported tool_surface rejected explicitly over raw socket
    state = daemon._read_state(state_dir / daemon.STATE_FILE)
    assert state is not None
    with socket.create_connection(("127.0.0.1", state.raw_mcp_port_or_default), timeout=5) as sock:
        sock.sendall((json.dumps({
            "protocol": daemon.RAW_PROTOCOL,
            "instance_token": state.instance_token,
            "client_cwd": str(repo_dir),
            "tool_surface": "bogus",
        }) + "\n").encode("utf-8"))
        ack = json.loads(sock.makefile("rb").readline().decode("utf-8"))
        assert ack == {"ready": False, "reason": "unsupported_tool_surface"}

    # D. Direct CLI download-pdf, download (both), index-status, delete-code, delete-docs
    pdf_out = tmp_path / "single.pdf"
    r_dl_pdf = subprocess.run(
        [sys.executable, str(CLI), "download-pdf", "stub-paper-1", "--save-path", str(pdf_out)],
        env=env, capture_output=True, timeout=30, check=False,
    )
    assert r_dl_pdf.returncode == 0, r_dl_pdf.stderr.decode("utf-8", "replace")
    assert pdf_out.read_bytes().startswith(b"%PDF-")

    r_idx_status = subprocess.run(
        [sys.executable, str(CLI), "index-status"],
        env=env, capture_output=True, timeout=30, check=False,
    )
    assert r_idx_status.returncode == 0
    assert "index job" in r_idx_status.stdout.decode("utf-8").lower()

    r_dl = subprocess.run(
        [sys.executable, str(CLI), "download", "stub-paper-1", "--save-dir", str(out_dir), "--artifacts", "both"],
        env=env, capture_output=True, timeout=30, check=False,
    )
    assert r_dl.returncode == 0, r_dl.stderr.decode("utf-8", "replace")
    assert (out_dir / "stub-paper-1.pdf").read_bytes().startswith(b"%PDF-")
    assert "Unicode Title" in (out_dir / "stub-paper-1.md").read_text(encoding="utf-8")

    # E. CLI preflight validation (exit 2) & failed --wait job (exit 1)
    assert subprocess.run(
        [sys.executable, str(CLI), "delete-code"], env=env, capture_output=True, timeout=15, check=False,
    ).returncode == 2
    assert subprocess.run(
        [sys.executable, str(CLI), "delete-docs"], env=env, capture_output=True, timeout=15, check=False,
    ).returncode == 2
    assert subprocess.run(
        [sys.executable, str(CLI), "--local-only", "status"], env=env, capture_output=True, timeout=15, check=False,
    ).returncode == 2
    for bad_interval in ("0", "-1", "nan", "inf"):
        assert subprocess.run(
            [sys.executable, str(CLI), "index", str(repo_dir), "--poll-interval", bad_interval],
            env=env, capture_output=True, timeout=15, check=False,
        ).returncode == 2
    assert subprocess.run(
        [sys.executable, str(CLI), "download", *(f"p{i}" for i in range(11))],
        env=env, capture_output=True, timeout=15, check=False,
    ).returncode == 2

    # Bad RETRIEVAL_API_URL must fail cleanly with exit 1 (no uncaught traceback)
    bad_env = {**env, "RETRIEVAL_API_URL": "not-a-valid-url"}
    r_bad_url = subprocess.run(
        [sys.executable, str(CLI), "index-status"],
        env=bad_env, capture_output=True, timeout=15, check=False,
    )
    assert r_bad_url.returncode == 1
    assert "Traceback" not in r_bad_url.stderr.decode("utf-8", "replace")

    # Failed backend job during `index --wait` returns exit 1
    _backend_state["fail_job"] = True
    r_fail_idx = subprocess.run(
        [sys.executable, str(CLI), "index", str(repo_dir), "--no-refresh", "--wait", "--poll-interval", "0.1"],
        env=env, capture_output=True, timeout=60, check=False,
    )
    assert r_fail_idx.returncode == 1
    assert "[failed]" in r_fail_idx.stdout.decode("utf-8")
    _backend_state["fail_job"] = False

    r_del_code = subprocess.run(
        [sys.executable, str(CLI), "delete-code", str(repo_dir)],
        env=env, capture_output=True, timeout=30, check=False,
    )
    assert r_del_code.returncode == 0
    assert "Deleted code project" in r_del_code.stdout.decode("utf-8")

    r_del_docs = subprocess.run(
        [sys.executable, str(CLI), "delete-docs", str(repo_dir)],
        env=env, capture_output=True, timeout=30, check=False,
    )
    assert r_del_docs.returncode == 0
    assert "Deleted doc scope" in r_del_docs.stdout.decode("utf-8")

    # F. `import-public` CLI subcommand reaches real tool and reports clean non-git error (exit 1)
    r_imp = subprocess.run(
        [sys.executable, str(CLI), "import-public", str(repo_dir)],
        env=env, capture_output=True, timeout=30, check=False,
    )
    assert r_imp.returncode == 1
    assert "not a git repository" in r_imp.stderr.decode("utf-8", "replace").lower()

    # G. Top-level --state-dir works BEFORE subcommand without being overwritten by subparser
    r_top_sd = subprocess.run(
        [sys.executable, str(CLI), "--state-dir", str(state_dir), "status"],
        env=env, capture_output=True, text=True, timeout=15, check=True,
    )
    assert json.loads(r_top_sd.stdout)["pid"] == daemon_pid

    # H. Real end-to-end watcher resumption after daemon stop -> restart from `elsewhere`
    # -> --local-only session opened in `repo_dir` (daemon cwd != client cwd!).
    subprocess.run(
        [sys.executable, str(CLI), "stop", "--state-dir", str(state_dir)],
        env=env, capture_output=True, timeout=15, check=True,
    )
    r_reboot = subprocess.run(
        [sys.executable, str(CLI), "start", "--state-dir", str(state_dir)],
        env=env, cwd=str(elsewhere), capture_output=True, text=True, timeout=30, check=True,
    )
    assert json.loads(r_reboot.stdout)["running"] is True
    _backend_state["policy_gets"] = []
    _backend_state["inventory_gets"] = []
    _backend_state["auto_refresh"] = True

    async def _reopen_local_session():
        params = StdioServerParameters(
            command=sys.executable, args=[str(CLI), "--local-only"], env=env, cwd=str(repo_dir),
        )
        async with stdio_client(params) as (lr, lw):
            async with ClientSession(lr, lw) as sess:
                await sess.initialize()
                # Wait for _watch_code_scope to query BOTH policy (auto_refresh=True)
                # AND inventory baseline (only reached once the watcher actually starts!)
                for _ in range(40):
                    if _backend_state.get("policy_gets") and _backend_state.get("inventory_gets"):
                        break
                    await asyncio.sleep(0.1)

    asyncio.run(_reopen_local_session())
    assert any("sample_repo" in p.lower() for p in _backend_state.get("policy_gets", [])), (
        f"expected real watcher policy lookup for sample_repo after restart; got {_backend_state.get('policy_gets')}"
    )
    assert not any("elsewhere" in p.lower() for p in _backend_state.get("policy_gets", []))
    assert any("sample_repo" in p.lower() for p in _backend_state.get("inventory_gets", [])), (
        f"expected watcher to pass auto_refresh=True and load inventory baseline; got {_backend_state.get('inventory_gets')}"
    )


def test_stdio_server_local_only_direct_debug_mode(isolated_daemon_env, tmp_path: Path):
    env, _, _, _ = isolated_daemon_env

    async def _check():
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(PLUGIN_SCRIPT), "stdio-server", "--local-only"],
            env=env,
            cwd=str(tmp_path),
        )
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as sess:
                init = await sess.initialize()
                assert init.serverInfo.name == "retrieval-local"
                names = {t.name for t in (await sess.list_tools()).tools}
                assert names == daemon.LOCAL_TOOL_SURFACE_NAMES

    asyncio.run(_check())


def test_local_session_open_triggers_real_watcher_resume_hooks_and_skips_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """P0 #1 & P1-1: verify real `_resume_local_session_watcher()` in BOTH plugin and
    repository servers resolves bound `CLIENT_CWD` and invokes `_ensure_code_watcher` on
    `tool_surface="local"` (and NEVER on `tool_surface="full"` or empty `client_cwd`)."""
    from mcp_plugin import retrieval_mcp as plugin
    from mcp_server import server as repo_server

    plugin_calls: list[tuple[str, str]] = []
    server_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        plugin, "_ensure_code_watcher",
        lambda *, project, host, repo_root: plugin_calls.append((project, repo_root)),
    )
    monkeypatch.setattr(
        repo_server, "_ensure_code_watcher",
        lambda *, project, host, repo_root: server_calls.append((project, repo_root)),
    )
    local_mcp = daemon.build_local_mcp(plugin.mcp)
    state = daemon.DaemonState(pid=os.getpid(), instance_token="t" * 32, port=17871, started_at=0.0)
    target_cwd = str(tmp_path)

    def _both_hooks():
        plugin._resume_local_session_watcher()
        repo_server._resume_local_session_watcher()

    async def _scenario():
        async def _handler(reader, writer):
            await daemon._handle_raw_mcp_connection(
                reader, writer,
                mcp=plugin.mcp,
                local_mcp=local_mcp,
                on_local_session_start=_both_hooks,
                state=state,
                server_holder={"http_ready": True},
            )

        server = await asyncio.start_server(_handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            # 1. full surface must NOT trigger watcher resume
            r1, w1 = await asyncio.open_connection("127.0.0.1", port)
            w1.write((json.dumps({
                "protocol": daemon.RAW_PROTOCOL,
                "instance_token": state.instance_token,
                "client_cwd": target_cwd,
                "tool_surface": "full",
            }) + "\n").encode("utf-8"))
            await w1.drain()
            assert json.loads((await r1.readline()).decode("utf-8")) == {"ready": True}
            w1.close()
            await w1.wait_closed()
            await asyncio.sleep(0.05)
            assert plugin_calls == [] and server_calls == []

            # 2. local surface with empty client_cwd must NOT attach daemon's cwd
            r2, w2 = await asyncio.open_connection("127.0.0.1", port)
            w2.write((json.dumps({
                "protocol": daemon.RAW_PROTOCOL,
                "instance_token": state.instance_token,
                "client_cwd": "",
                "tool_surface": "local",
            }) + "\n").encode("utf-8"))
            await w2.drain()
            assert json.loads((await r2.readline()).decode("utf-8")) == {"ready": True}
            w2.close()
            await w2.wait_closed()
            await asyncio.sleep(0.05)
            assert plugin_calls == [] and server_calls == []

            # 3. local surface with real client_cwd triggers BOTH plugin & server hooks
            r3, w3 = await asyncio.open_connection("127.0.0.1", port)
            w3.write((json.dumps({
                "protocol": daemon.RAW_PROTOCOL,
                "instance_token": state.instance_token,
                "client_cwd": target_cwd,
                "tool_surface": "local",
            }) + "\n").encode("utf-8"))
            await w3.drain()
            assert json.loads((await r3.readline()).decode("utf-8")) == {"ready": True}
            w3.close()
            await w3.wait_closed()
            await asyncio.sleep(0.05)
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(_scenario())
    expected_scope = plugin._scope_path(target_cwd)
    assert plugin_calls == [(expected_scope, os.path.abspath(target_cwd))]
    assert server_calls == [(expected_scope, os.path.abspath(target_cwd))]
