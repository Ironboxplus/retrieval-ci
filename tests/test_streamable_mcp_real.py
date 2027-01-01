"""End-to-end and security-gate tests for the embedded Streamable HTTP `/mcp` server.

Exercises:
  - real uvicorn TCP server + real `mcp.client.streamable_http.streamablehttp_client`
    + `mcp.ClientSession` across all 26 remote tools (all 5 tool groups) WITH the
    production middleware stack (`McpBypassMiddleware(CORSMiddleware)`,
    `CompressedResponseMiddleware`, `McpBypassMiddleware(CompressedRequestMiddleware)`,
    optional `_internal_token_gate`, and SPA catch-all);
  - repeated lifespan entry/exit in one process (Opus P0 #1);
  - full 6-step `McpEndpoint` security gate (`404` wrong door, `401` non-LAN/loopback,
    `421` Host DNS rebinding / CRLF / Latin-1 superscript digit / wildcard bypass,
    `403` untrusted Origin with ZERO CORS reflection on POST and OPTIONS,
    `405` GET/HEAD/OPTIONS/DELETE/PUT with empty HEAD body, `503` uninitialized manager);
  - stripping of all spoofable identity headers (`X-Retrival-*`, `X-Internal-Token`)
    AND compatibility with `INTERNAL_TOKEN` + `INTERNAL_TOKEN_TRUST_LAN=0`;
  - strict absolute-path scope validation (rejecting `.`, `..`, `~`, relative, blank,
    control chars, drive-relative `\\foo`, incomplete UNC `//server`, device `\\\\?\\`);
  - explicit `anyio.fail_after` timeout enforcement over `httpx.ASGITransport`,
    non-rewriting of inner `TimeoutError`, `CancelledError` -> `outcome=cancelled`,
    and full traceback logging via `_InnerAsgiShim` on unhandled 500s;
  - multi-query ordering, partial error isolation, 5xx logging, and `scope_notice` dedup;
  - schema compaction, hidden `ctx`, zero `outputSchema`, and zero leak of excluded
    local-host tools, `save_path`, or `"current directory"`.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from app.api.compression import CompressedRequestMiddleware, CompressedResponseMiddleware
from app.api.identity import INTERNAL_API_PORT, PUBLIC_API_PORT, resolve_admin, resolve_owner
from app.mcp import (
    McpBypassMiddleware,
    REMOTE_MULTI_QUERY_TOOL_NAMES,
    REMOTE_TOOL_NAMES,
    install_streamable_mcp,
    mcp_lifespan,
)
from app.mcp import tools as mcp_tools_mod
from app.mcp.descriptions import REMOTE_DESCRIPTIONS, REMOTE_INSTRUCTIONS
from app.mcp.dispatch import resolve_remote_scope, run_remote_tool
from app.mcp.endpoint import _is_allowed_host
from core.internal_gate import gate_allows, is_private_lan
from mcp_server.formatting import ServerPlaybook, format_remote_scope_miss

EXCLUDED_TOKENS = (
    "index_code",
    "index_code_status",
    "journal_index_dir",
    "journal_index_status",
    "download_paper_pdf",
    "download_papers",
    "import_public_code_repo",
    "delete_code",
    "delete_journal_docs",
    "save_path",
    "current directory",
)


@pytest.fixture(autouse=True)
def _bypass_proxy_for_loopback(monkeypatch):
    """Ensure local HTTP_PROXY (e.g. 127.0.0.1:10808) never intercepts test TCP sockets."""
    for var in ("NO_PROXY", "no_proxy"):
        existing = os.environ.get(var, "")
        parts = {p.strip() for p in existing.split(",") if p.strip()}
        parts.update(("127.0.0.1", "localhost", "::1"))
        monkeypatch.setenv(var, ",".join(sorted(parts)))


def _build_stub_backend_app(
    state: dict[str, Any],
    *,
    internal_token: str = "",
    trust_lan: bool = True,
) -> FastAPI:
    """FastAPI app mounting the real production middleware stack, SPA catch-all, and
    the REST routes called by all 26 remote MCP tools."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with mcp_lifespan(app):
            yield

    app = FastAPI(lifespan=lifespan)

    # Mirror main.py's exact middleware order (innermost added first).
    app.add_middleware(
        McpBypassMiddleware,
        middleware_cls=CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(CompressedResponseMiddleware, minimum_size=1024)
    app.add_middleware(McpBypassMiddleware, middleware_cls=CompressedRequestMiddleware)

    if internal_token:
        @app.middleware("http")
        async def _internal_token_gate(request: Request, call_next):
            if gate_allows(
                method=request.method,
                path=request.url.path,
                client_host=request.client.host if request.client else None,
                token_header=request.headers.get("X-Internal-Token"),
                expected_token=internal_token,
                exempt=frozenset({"/health", "/healthz"}),
                trust_lan=trust_lan,
            ):
                return await call_next(request)
            return JSONResponse({"detail": "internal token required"}, status_code=401)

    state.setdefault("calls", [])
    state.setdefault("stats_delay_s", 0.0)
    state.setdefault("crash_stats", False)

    def _record(request: Request, name: str, payload: Any = None, *, require_admin: bool = False) -> str:
        user_id = request.headers.get("x-retrival-user-id")
        if require_admin:
            owner = resolve_admin(request, user_id, request.headers.get("x-retrival-user-tier"))
        else:
            owner = resolve_owner(request, user_id)
        state["calls"].append({
            "route": name,
            "owner": owner,
            "headers": {k.lower(): v for k, v in request.headers.items()},
            "payload": payload,
            "server": request.scope.get("server"),
            "client": request.scope.get("client"),
        })
        return owner

    @app.post("/api/search")
    async def api_search(request: Request):
        body = await request.json()
        _record(request, "/api/search", body)
        q = body.get("query", "")
        if q == "BOOM":
            raise HTTPException(status_code=500, detail="simulated search failure")
        if body.get("venue_tier") == "preprint":
            return {
                "papers": [{
                    "paper_id": "arxiv-2606.12345",
                    "title": f"arXiv hit for {q}",
                    "venue": "arXiv",
                    "year": 2026,
                    "score": 0.91,
                    "chunks": [{"content": f"preprint snippet {q}"}],
                }]
            }
        return {
            "papers": [{
                "paper_id": (body.get("paper_ids") or ["neurips-2025-001"])[0],
                "title": f"Paper hit for {q}",
                "venue": body.get("venue") or "NeurIPS",
                "year": body.get("year") or 2025,
                "score": 0.95,
                "chunks": [{"content": f"snippet for {q}"}],
            }]
        }

    @app.get("/api/papers/{paper_id}/fulltext")
    async def api_paper_fulltext(paper_id: str, request: Request):
        _record(request, "/api/papers/fulltext", {"paper_id": paper_id})
        return {"paper_id": paper_id, "content": f"# Full markdown for {paper_id}\nBody text."}

    @app.get("/api/documents/{doc_id}/markdown")
    async def api_doc_markdown(doc_id: str, request: Request):
        _record(request, "/api/documents/markdown", {"doc_id": doc_id})
        total = 1_500_000 if doc_id == "999999" else 120
        return Response(
            content=b"#",
            status_code=206,
            headers={"Content-Range": f"bytes 0-0/{total}"},
        )

    @app.get("/api/documents/{doc_id}/fulltext")
    async def api_doc_fulltext(doc_id: str, request: Request):
        _record(request, "/api/documents/fulltext", {"doc_id": doc_id})
        return {"doc_id": doc_id, "content": f"# Doc {doc_id}\nSmall body."}

    @app.post("/api/match-doc")
    async def api_match_doc(request: Request):
        body = await request.json()
        _record(request, "/api/match-doc", body)
        return {
            "papers": [{
                "paper_id": "iclr-2025-77",
                "title": "Matched Paper",
                "venue": "ICLR",
                "year": 2025,
                "score": 0.88,
                "coverage": 3,
                "matched": [{"paper_chunk": "closest section"}],
            }]
        }

    @app.post("/api/match-doc/jobs")
    async def api_match_jobs_create(request: Request):
        body = await request.json()
        _record(request, "/api/match-doc/jobs", body)
        return {"task_id": 42, "status": "pending"}

    @app.get("/api/match-doc/jobs/{task_id}")
    async def api_match_jobs_get(task_id: int, request: Request):
        _record(request, "/api/match-doc/jobs/get", {"task_id": task_id})
        if task_id == 42:
            return {"task_id": 42, "status": "running", "progress": 2, "total": 5}
        return {
            "task_id": task_id,
            "status": "completed",
            "result": {
                "papers": [{
                    "paper_id": "cvpr-2025-10",
                    "title": "Completed Match",
                    "venue": "CVPR",
                    "year": 2025,
                    "score": 0.92,
                    "coverage": 4,
                    "matched": [{"paper_chunk": "matched chunk"}],
                }]
            },
        }

    @app.post("/api/match-doc/jobs/{task_id}/cancel")
    async def api_match_jobs_cancel(task_id: int, request: Request):
        _record(request, "/api/match-doc/jobs/cancel", {"task_id": task_id})
        return {"task_id": task_id, "status": "cancelled", "progress": 1, "total": 5}

    @app.get("/api/conferences")
    async def api_conferences(request: Request):
        _record(request, "/api/conferences")
        return {"conferences": [{"title": "NeurIPS", "venue_tier": "A", "years": [2023, 2024, 2025]}]}

    @app.get("/api/stats")
    async def api_stats(request: Request):
        _record(request, "/api/stats")
        if state["crash_stats"]:
            raise RuntimeError("root_cause_boom")
        if state["stats_delay_s"] > 0:
            await asyncio.sleep(state["stats_delay_s"])
        return {
            "total_papers": 100000,
            "total_chunks": 5000000,
            "vector_index_size": 41643953,
            "embedding_model": "BAAI/bge-m3",
        }

    @app.post("/api/journal/entries")
    async def api_journal_record(request: Request):
        body = await request.json()
        _record(request, "/api/journal/entries/post", body)
        return {"entry": {"entry_id": "j-1"}, "chunk_count": 2, "indexed": True}

    @app.get("/api/journal/entries")
    async def api_journal_recent(
        request: Request, project_slug: str = Query(...), limit: int = 10,
    ):
        _record(request, "/api/journal/entries/get", {"project_slug": project_slug, "limit": limit})
        return {
            "total": 1,
            "entries": [{"entry_id": "j-1", "title": "latest", "source_kind": "memory", "client": "mcp"}],
        }

    @app.post("/api/journal/search")
    async def api_journal_search(request: Request):
        body = await request.json()
        _record(request, "/api/journal/search", body)
        if body.get("query") == "MISS":
            return {"hits": [], "notice": "empty scope", "scope_notice": "ONE-TIME NOTICE"}
        return {
            "scope_notice": "ONE-TIME NOTICE",
            "hits": [{
                "score": 0.87,
                "entry": {"entry_id": "j-1", "title": "note.md", "source_kind": "memory", "client": "mcp"},
                "chunks": [{"content": f"journal hit {body.get('query')}"}],
            }],
        }

    @app.post("/api/playbook/bullets")
    async def api_playbook_record(request: Request):
        body = await request.json()
        _record(request, "/api/playbook/bullets", body)
        return {
            "id": 7, "content": body["content"], "section": body["section"],
            "domain": body.get("domain"), "helpful": 1, "harmful": 0, "deduped": False,
        }

    @app.post("/api/playbook/search")
    async def api_playbook_search(request: Request):
        body = await request.json()
        _record(request, "/api/playbook/search", body)
        return {
            "bullets": [{
                "id": 7, "content": "Always use wait=True on Qdrant upsert.",
                "section": "failure_mode", "domain": body.get("domain"),
                "helpful": 2, "harmful": 0, "score": 0.93,
            }],
            "total": 1,
        }

    @app.get("/api/playbook/bullets")
    async def api_playbook_list(
        request: Request,
        project_slug: str | None = Query(default=None),
        domain: str | None = Query(default=None),
        limit: int = 200,
    ):
        _record(
            request, "/api/playbook/bullets/list",
            {"project_slug": project_slug, "domain": domain, "limit": limit},
        )
        return {
            "bullets": [{
                "id": 7, "content": "Always use wait=True on Qdrant upsert.",
                "section": "failure_mode", "domain": domain, "helpful": 2, "harmful": 0,
            }],
            "total": 1,
        }

    @app.post("/api/code/search")
    async def api_code_search(request: Request):
        body = await request.json()
        _record(request, "/api/code/search", body)
        if body.get("query") == "MISS":
            return {"hits": [], "scope_snapshot_state": "completed"}
        return {
            "hits": [{
                "path": "app/mcp/endpoint.py", "start_line": 10, "end_line": 20,
                "language": "python", "label": "McpEndpoint", "score": 0.94,
                "code": "class McpEndpoint:\n    pass",
            }],
            "scope_notice": "CODE NOTICE",
        }

    @app.post("/api/code/federated-search")
    async def api_code_federated(request: Request):
        body = await request.json()
        _record(request, "/api/code/federated-search", body, require_admin=bool(body.get("include_public")))
        return {
            "query": body.get("query"),
            "private": {"candidate_count": 1, "scope_snapshot_state": "completed"},
            "public": {"included": bool(body.get("include_public")), "candidate_count": 1, "selected_source_ids": ["qdrant"]},
            "hits": [{
                "origin": "public" if body.get("include_public") else "private",
                "source_id": "qdrant", "revision": "abcdef123456",
                "path": "lib/segment.rs", "start_line": 1, "end_line": 2,
                "language": "rust", "label": "search", "score": 0.9,
                "code": "fn search() {}",
            }],
        }

    @app.post("/api/code/duplicates")
    async def api_code_duplicates(request: Request):
        body = await request.json()
        _record(request, "/api/code/duplicates", body)
        return {"pairs": [], "scanned_files": 12, "scanned_chunks": 80, "truncated": False}

    @app.get("/api/index/inventory")
    async def api_inventory(request: Request, host: str | None = None, project_contains: str | None = None):
        _record(request, "/api/index/inventory", {"host": host, "project_contains": project_contains})
        return {
            "totals": {"users": 1, "hosts": 1, "projects": 1, "files": 10, "chunks": 40},
            "users": [{
                "owner_user_id": "internal-admin",
                "hosts": [{
                    "host": "workstation",
                    "projects": [{
                        "project": "C:/users/arc/prd/retrival",
                        "root_dir": "C:/users/arc/prd/retrival",
                        "file_count": 10,
                        "last_indexed_at": "2026-12-27T09:00:00Z",
                        "code_snapshot_state": "completed",
                    }],
                }],
            }],
        }

    @app.get("/api/public-code/sources")
    async def api_pub_sources(request: Request):
        _record(request, "/api/public-code/sources", require_admin=True)
        return [{
            "source_id": "qdrant", "domain": "databases", "relative_path": "databases/qdrant",
            "active_revision": "abcdef123456", "active_manifest_file_count": 100,
            "active_chunk_count": 500, "active_vector_count": 500,
            "update_policy": "manual", "update_interval_minutes": None, "last_check_error": None,
        }]

    @app.post("/api/public-code/sources")
    async def api_pub_add(request: Request):
        body = await request.json()
        _record(request, "/api/public-code/sources/add", body, require_admin=True)
        return {
            "source": {
                "source_id": body["source_id"], "domain": body["domain"],
                "relative_path": body["relative_path"], "active_revision": None,
                "active_manifest_file_count": 0, "active_chunk_count": 0,
                "active_vector_count": 0, "update_policy": body["update_policy"],
            },
            "index_job": (
                {"job_id": "pub-add-1", "operation": "index", "status": "queued", "progress": 0.0}
                if body.get("index_now") else None
            ),
        }

    @app.post("/api/public-code/sources/check-updates")
    async def api_pub_check(request: Request):
        body = await request.json()
        _record(request, "/api/public-code/check", body, require_admin=True)
        return {"job_id": "pub-chk-1", "operation": "check_updates", "status": "queued", "progress": 0.0}

    @app.post("/api/public-code/sources/index")
    async def api_pub_index(request: Request):
        body = await request.json()
        _record(request, "/api/public-code/index", body, require_admin=True)
        return {"job_id": "pub-idx-1", "operation": "index", "status": "queued", "progress": 0.0}

    @app.put("/api/public-code/sources/{source_id}/update-policy")
    async def api_pub_policy(source_id: str, request: Request):
        body = await request.json()
        _record(request, "/api/public-code/policy", {"source_id": source_id, **body}, require_admin=True)
        return {
            "source_id": source_id, "domain": "databases", "relative_path": f"databases/{source_id}",
            "active_revision": "abcdef123456", "update_policy": body["update_policy"],
            "update_interval_minutes": body.get("update_interval_minutes"),
        }

    @app.get("/api/public-code/jobs/{job_id}")
    async def api_pub_job(job_id: str, request: Request):
        _record(request, "/api/public-code/job", {"job_id": job_id}, require_admin=True)
        return {"job_id": job_id, "operation": "index", "status": "completed", "progress": 1.0}

    @app.get("/api/public-code/jobs")
    async def api_pub_jobs(request: Request, limit: int = 20):
        _record(request, "/api/public-code/jobs", {"limit": limit}, require_admin=True)
        return [{"job_id": "pub-idx-1", "operation": "index", "status": "completed", "progress": 1.0}]

    @app.post("/api/public-code/search")
    async def api_pub_search(request: Request):
        body = await request.json()
        _record(request, "/api/public-code/search", body, require_admin=True)
        if "nonexistent" in (body.get("source_ids") or []):
            return JSONResponse(
                status_code=422,
                content={"detail": "Unknown public-code source IDs: nonexistent"},
            )
        return {
            "query": body["query"], "selected_source_ids": ["qdrant"],
            "requested_mode": body["mode"], "effective_mode": body["mode"],
            "candidate_count": 1, "rerank_applied": False,
            "hits": [{
                "score": 0.91, "retrieval_score": 0.91, "source_id": "qdrant",
                "domain": "databases", "revision": "abcdef123456",
                "path": "lib/segment.rs", "start_line": 1, "end_line": 3,
                "language": "rust", "label": "search", "code": "fn search() {}",
            }],
        }

    @app.post("/api/code/match-papers")
    async def api_code_match_papers(request: Request):
        body = await request.json()
        _record(request, "/api/code/match-papers", body)
        return {
            "input_mode": "project" if body.get("project") else "code",
            "query_chunks_used": 2,
            "scope_snapshot_state": "completed",
            "papers": [{
                "paper_id": "iclr-2025-1", "doc_id": "1", "title": "Fast Retrieval",
                "venue": "ICLR", "year": 2025, "score": 0.72, "coverage": 2,
                "matched": [{"code_location": "a.py:1-10", "code_label": "f", "sim": 0.72, "paper_excerpt": "fast"}],
            }],
        }

    @app.post("/api/code/review-pitfalls")
    async def api_code_review_pitfalls(request: Request):
        body = await request.json()
        _record(request, "/api/code/review-pitfalls", body)
        return {
            "query_used": body.get("query") or "",
            "rerank_applied": True,
            "total_review_chunks": 2201,
            "coverage_note": "Searched 2,201 indexed OpenReview critique chunks.",
            "scope_snapshot_state": "completed",
            "reviews": [{
                "paper_id": "iclr-2024-9", "title": "Paper", "venue": "ICLR", "year": 2024,
                "score": 0.81, "categories": ["ablation"], "excerpt": "Missing ablation.",
            }],
        }

    @app.get("/api/research-radar/watches")
    async def api_radar_watches(request: Request):
        _record(request, "/api/research-radar/watches", {})
        return {"watches": [{"id": 7, "label": "DLM", "project": "/srv/project", "min_score": 0.5, "max_papers": 5, "enabled": True}], "total": 1}

    @app.post("/api/research-radar/watches", status_code=201)
    async def api_radar_upsert_watch(request: Request):
        body = await request.json()
        _record(request, "/api/research-radar/watches", body)
        return {"watch": {"id": 7, "label": body.get("label") or "DLM", "project": body.get("project"), "min_score": 0.5, "max_papers": 5, "enabled": True}}

    @app.delete("/api/research-radar/watches/{watch_id}")
    async def api_radar_delete_watch(watch_id: int, request: Request):
        _record(request, f"/api/research-radar/watches/{watch_id}", {})
        return {"deleted": True, "watch_id": watch_id}

    @app.post("/api/research-radar/run")
    async def api_radar_run(request: Request):
        body = await request.json()
        _record(request, "/api/research-radar/run", body)
        return {"delta_task_id": 100, "papers_scanned": 42, "watches_evaluated": 1, "watches_skipped": 0, "hits_found": 1, "already_completed": False, "hits": [{"paper_id": "arxiv-2612.00001", "title": "New DLM", "score": 0.77, "coverage": 2, "delta_task_id": 100}]}

    @app.get("/api/research-radar/hits")
    async def api_radar_hits(request: Request):
        _record(request, "/api/research-radar/hits", dict(request.query_params))
        return {"hits": [{"paper_id": "arxiv-2612.00001", "title": "New DLM", "score": 0.77, "coverage": 2, "delta_task_id": 100}], "total": 1}

    @app.post("/api/code/oss-reference")
    async def api_code_oss_ref(request: Request):
        body = await request.json()
        _record(request, "/api/code/oss-reference", body, require_admin=True)
        return {
            "input_mode": "project" if body.get("project") else "code",
            "query_chunks_used": 1, "rerank_applied": False, "scope_snapshot_state": "completed",
            "vendored_or_fork_copies": [],
            "reference_implementations": [{
                "source_id": "qdrant", "revision": "abcdef1234", "domain": "databases",
                "path": "lib/segment.rs", "matched_chunks": 1, "max_score": 0.88,
                "pairs": [{"local_location": "a.py:1-5", "oss_lines": "1-5", "oss_label": "seg", "score": 0.88}],
            }],
        }

    @app.post("/api/code/cross-project-reuse")
    async def api_code_cross_reuse(request: Request):
        body = await request.json()
        _record(request, "/api/code/cross-project-reuse", body)
        return {
            "scope_snapshot_state": "completed", "scanned_chunks": 5,
            "exact_copies": [], "similar_implementations": [], "excluded_clone_scopes": [],
        }

    @app.post("/api/code/test-gaps")
    async def api_code_test_gaps(request: Request):
        body = await request.json()
        _record(request, "/api/code/test-gaps", body)
        return {
            "scope_snapshot_state": "completed",
            "prod_files_scanned": 2, "prod_chunks_scanned": 4,
            "test_files_count": 1, "test_chunks_scanned": 2,
            "gaps": [{
                "path": "app/untested.py", "risk_score": 12.0,
                "tested_symbol_count": 0, "untested_symbol_count": 1,
                "max_test_similarity": 0.3,
                "untested_symbols": [{"name": "compute_x", "lines": "1-15"}],
                "recommended_template": {"reason": "nearest_tested_sibling", "sibling_path": "app/tested.py", "sibling_symbol": "compute_y", "similarity": 0.85, "test_files": ["tests/test_y.py"]},
            }],
        }

    @app.post("/api/code/health")
    async def api_code_health(request: Request):
        body = await request.json()
        _record(request, "/api/code/health", body)
        return {
            "scope_snapshot_state": "completed",
            "files_analyzed_7a": 10, "files_scanned_7b": 12,
            "misplaced_files": [], "misplaced_total": 0,
            "orphan_unreferenced": [{"path": "app/dead.py", "lines": "1-10", "kind": "function", "name": "zombie_fn"}],
            "orphan_unreferenced_total": 1, "test_only_orphan": [], "test_only_orphan_total": 0,
            "doc_staleness": [], "alerts": [],
        }

    install_streamable_mcp(app)

    # Mirror main.py's SPA catch-all AFTER /mcp registration to verify zero shadowing.
    @app.get("/{spa_path:path}", include_in_schema=False)
    async def stub_spa(spa_path: str):
        return PlainTextResponse(f"SPA:{spa_path}")

    return app


class _LanScopeOverrideASGI:
    """Thin test-only ASGI wrapper around real uvicorn so TCP requests from 127.0.0.1
    arrive with a simulated LAN peer & internal port (18080)."""

    def __init__(self, inner: Any, *, client: tuple[str, int], server_port: int) -> None:
        self._inner = inner
        self._client = client
        self._server_port = server_port

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope = dict(scope)
            scope["client"] = self._client
            scope["server"] = ("10.100.100.88", self._server_port)
        await self._inner(scope, receive, send)


def _start_uvicorn_server(asgi_app: Any) -> tuple[uvicorn.Server, threading.Thread, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = sock.getsockname()[1]

    config = uvicorn.Config(asgi_app, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10.0
    while not server.started:
        if time.monotonic() > deadline:
            raise TimeoutError("uvicorn test server did not start in time")
        time.sleep(0.02)
    return server, thread, port


def _stop_uvicorn_server(server: uvicorn.Server, thread: threading.Thread) -> None:
    server.should_exit = True
    thread.join(timeout=10.0)


def _init_payload() -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    }


def _mcp_headers(**extra: str) -> dict[str, str]:
    return {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        **extra,
    }


# --------------------------------------------------------------------------- #
# 1. Surface contract, schema compaction & local-tool leak audit
# --------------------------------------------------------------------------- #

def test_remote_mcp_surface_has_exact_26_tools_and_zero_local_leaks():
    state: dict[str, Any] = {}
    app = _build_stub_backend_app(state)
    mcp_srv = app.state.streamable_mcp

    # Excluded from OpenAPI schema
    assert "/mcp" not in app.openapi()["paths"]

    tools = asyncio.run(mcp_srv.list_tools())
    names = {t.name for t in tools}
    assert len(tools) == 33
    assert names == REMOTE_TOOL_NAMES == set(REMOTE_DESCRIPTIONS.keys())

    def _has_title(node: Any) -> bool:
        if not isinstance(node, dict):
            return False
        if isinstance(node.get("title"), str):
            return True
        for key in ("properties", "$defs", "definitions", "patternProperties"):
            if any(_has_title(child) for child in (node.get(key) or {}).values()):
                return True
        for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            if any(_has_title(child) for child in (node.get(key) or [])):
                return True
        for key in ("items", "additionalProperties", "not"):
            if _has_title(node.get(key)):
                return True
        return False

    for tool in tools:
        assert tool.outputSchema is None, f"{tool.name} should have structured_output=False"
        props = tool.inputSchema.get("properties") or {}
        assert "ctx" not in props, f"{tool.name} leaked ctx into schema"
        assert not _has_title(tool.inputSchema), f"{tool.name} retained schema title bloat"
        if tool.name in REMOTE_MULTI_QUERY_TOOL_NAMES:
            assert "list of independent queries" in props["query"].get("description", "")

        blob = ((tool.description or "") + "\n" + json.dumps(tool.inputSchema)).lower()
        for bad in EXCLUDED_TOKENS:
            assert bad not in blob, f"{tool.name} leaked excluded token {bad!r}"

    inst_low = REMOTE_INSTRUCTIONS.lower()
    for bad in EXCLUDED_TOKENS:
        assert bad not in inst_low, f"REMOTE_INSTRUCTIONS leaked {bad!r}"

    for state_name in (None, "preparing", "recovery_required", "unavailable"):
        text = format_remote_scope_miss(
            result_kind="code", query="foo", scope="C:/repo",
            scope_argument="repo_root", search_tool="search_code",
            scope_snapshot_state=state_name, active_index_job_id="job-1",
        ).lower()
        for bad in EXCLUDED_TOKENS:
            assert bad not in text, f"format_remote_scope_miss({state_name}) leaked {bad!r}"


# --------------------------------------------------------------------------- #
# 2. Strict scope validator, ServerPlaybook, Host & IP validators
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "bad",
    [
        None, "", "   ", ".", "..", "~", "~/repo", "~\\repo",
        "./sub", ".\\sub", "../up", "..\\up", "relative/dir", "bare_project",
        "/foo\x00bar", "/foo\nbar", "/foo\rbar",
        "/foo\x85", "/foo\u2028", "/foo\u2029", "/foo\u200b", "/foo\u00a0", "\t/srv/repo",
        "\\drive_relative\\path", "//", "///foo", "//server", "//server/",
        "\\\\?\\C:\\repo", "\\\\.\\pipe\\foo",
    ],
)
def test_resolve_remote_scope_rejects_invalid_inputs(bad):
    with pytest.raises(ValueError):
        resolve_remote_scope(bad, arg_name="scope_dir")


def test_resolve_remote_scope_invisible_char_error_is_specific():
    with pytest.raises(ValueError, match="control, invisible, or non-ASCII whitespace"):
        resolve_remote_scope("/srv/\u200brepo", arg_name="scope_dir")


def test_resolve_remote_scope_accepts_absolute_and_wildcard():
    assert resolve_remote_scope("C:\\Users\\Arc\\Prd\\retrival", arg_name="scope_dir") == "C:/users/arc/prd/retrival"
    assert resolve_remote_scope("/srv/project", arg_name="scope_dir") == "/srv/project"
    assert resolve_remote_scope("\\\\nas\\share\\repo", arg_name="scope_dir") == "//nas/share/repo"
    assert resolve_remote_scope("//nas/share/repo", arg_name="scope_dir") == "//nas/share/repo"
    assert resolve_remote_scope("*", arg_name="scope_dir", allow_wildcard=True) == "*"
    with pytest.raises(ValueError):
        resolve_remote_scope("*", arg_name="scope_dir", allow_wildcard=False)


def test_server_playbook_rejects_empty_and_wildcard_project():
    assert ServerPlaybook(None, project=None).project is None
    assert ServerPlaybook(None, project="/srv/repo").project == "/srv/repo"
    for bad in ("", "   ", "*"):
        with pytest.raises(ValueError):
            ServerPlaybook(None, project=bad)


def test_host_and_lan_validators_resist_adversarial_inputs():
    empty = frozenset()
    assert _is_allowed_host("10.100.100.88:18080", empty)
    assert _is_allowed_host("10.100.100.88", empty)
    assert _is_allowed_host("[::1]:18080", empty)
    assert _is_allowed_host("[fd00::88]:18080", empty)
    assert _is_allowed_host("localhost:18080", empty)
    assert _is_allowed_host("LOCALHOST", empty)
    assert not _is_allowed_host("evil.com", empty)
    assert not _is_allowed_host("evil.com:18080", empty)
    assert not _is_allowed_host("10.100.100.88:99999", empty)
    assert not _is_allowed_host("10.100.100.88:abc", empty)
    # Superscript Latin-1 digit ('²') & Arabic-Indic digit must NEVER raise ValueError (500)
    assert not _is_allowed_host("localhost:\u00b2", empty)
    assert not _is_allowed_host("localhost:\u0668\u0660", empty)
    # Control chars / CRLF before strip must be rejected
    assert not _is_allowed_host("localhost\r\n", empty)
    assert not _is_allowed_host("\r\nlocalhost", empty)
    # IPv6 zone ID rejected
    assert not _is_allowed_host("[fe80::1%eth0]:18080", empty)
    # Wildcard config `foo:*` must NOT accept literal `Host: foo:*`
    assert not _is_allowed_host("foo:*", frozenset({"foo:*"}))
    assert _is_allowed_host("foo:18080", frozenset({"foo:*"}))
    assert _is_allowed_host("retrieval.lab:18080", frozenset({"retrieval.lab"}))
    assert _is_allowed_host("retrieval.lab:18080", frozenset({"retrieval.lab:18080"}))
    assert not _is_allowed_host("retrieval.lab:9999", frozenset({"retrieval.lab:18080"}))
    # Unspecified addresses are never private LAN
    assert not is_private_lan("0.0.0.0")
    assert not is_private_lan("::")


# --------------------------------------------------------------------------- #
# 3. 6-step security gate + CORS bypass + Compression bypass + repeated lifespan
# --------------------------------------------------------------------------- #

def test_security_gate_cors_bypass_and_repeated_lifespan(monkeypatch):
    state: dict[str, Any] = {}
    app = _build_stub_backend_app(state)

    async def _send_asgi(
        *,
        path: str = "/mcp",
        method: str = "POST",
        server_port: int = INTERNAL_API_PORT,
        client_host: str = "10.100.100.99",
        host_header: str = "10.100.100.88:18080",
        extra_headers: dict[str, str] | None = None,
        raw_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> httpx.Response:
        if raw_headers is not None:
            # Direct raw ASGI invocation for duplicate headers / non-ASCII Latin-1 bytes
            sent: list[dict[str, Any]] = []

            async def _receive():
                return {"type": "http.request", "body": b"{}", "more_body": False}

            async def _send(msg):
                sent.append(msg)

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method,
                "scheme": "http",
                "path": path,
                "raw_path": path.encode("ascii"),
                "query_string": b"",
                "headers": raw_headers,
                "client": (client_host, 54321),
                "server": ("10.100.100.88", server_port),
            }
            await app(scope, _receive, _send)
            start = next(m for m in sent if m["type"] == "http.response.start")
            body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
            return httpx.Response(start["status"], headers=start.get("headers") or [], content=body)

        transport = httpx.ASGITransport(app=app, client=(client_host, 54321))
        headers = _mcp_headers(**(extra_headers or {}))
        headers["Host"] = host_header
        async with httpx.AsyncClient(
            transport=transport,
            base_url=f"http://10.100.100.88:{server_port}",
            trust_env=False,
        ) as cli:
            if method == "POST":
                return await cli.post(path, json=_init_payload(), headers=headers)
            return await cli.request(method, path, headers=headers)

    async def _scenario():
        # Before lifespan starts -> 503
        assert (await _send_asgi()).status_code == 503

        # Cycle 1 & Cycle 2: repeated lifespan runs MUST succeed (Opus P0 #1)
        for cycle in range(2):
            async with mcp_lifespan(app):
                # SPA catch-all still serves other paths without shadowing /mcp
                r_spa = await _send_asgi(path="/some-ui-route", method="GET")
                assert r_spa.status_code == 200 and r_spa.text == "SPA:some-ui-route"

                # 1. Wrong door (18181 public port) -> 404 even on OPTIONS preflight or bad Content-Encoding
                r_404 = await _send_asgi(server_port=PUBLIC_API_PORT)
                assert r_404.status_code == 404
                r_404_opt = await _send_asgi(
                    method="OPTIONS",
                    server_port=PUBLIC_API_PORT,
                    extra_headers={
                        "Origin": "https://evil.example",
                        "Access-Control-Request-Method": "POST",
                    },
                )
                assert r_404_opt.status_code == 404
                assert "access-control-allow-origin" not in r_404_opt.headers

                r_404_br = await _send_asgi(
                    server_port=PUBLIC_API_PORT,
                    client_host="127.0.0.1",
                    extra_headers={"Content-Encoding": "br"},
                )
                assert r_404_br.status_code == 404  # NOT 415

                # 2. Loopback, unspecified & public IP peers -> 401
                for bad_peer in ("127.0.0.1", "8.8.8.8", "0.0.0.0"):
                    r_401 = await _send_asgi(client_host=bad_peer)
                    assert r_401.status_code == 401

                # 3. DNS rebinding / Latin-1 superscript / duplicate Host -> 421 (never 500)
                r_421 = await _send_asgi(host_header="evil.attacker.com:18080")
                assert r_421.status_code == 421
                r_421_sup = await _send_asgi(raw_headers=[(b"host", b"localhost:\xb2")])
                assert r_421_sup.status_code == 421
                r_421_dup = await _send_asgi(raw_headers=[
                    (b"host", b"localhost:18080"), (b"host", b"10.100.100.88:18080"),
                ])
                assert r_421_dup.status_code == 421

                # MCP_ALLOWED_HOSTS allows explicit host via HTTP
                monkeypatch.setenv("MCP_ALLOWED_HOSTS", "retrieval.lab")
                r_ok_host = await _send_asgi(host_header="retrieval.lab:18080")
                assert r_ok_host.status_code == 200
                monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)

                # 4. Untrusted Origin on POST AND OPTIONS preflight -> 403, ZERO CORS reflection
                monkeypatch.delenv("MCP_ALLOWED_ORIGINS", raising=False)
                r_403 = await _send_asgi(extra_headers={"Origin": "https://evil.example"})
                assert r_403.status_code == 403
                assert "access-control-allow-origin" not in r_403.headers

                r_403_opt = await _send_asgi(
                    method="OPTIONS",
                    extra_headers={
                        "Origin": "https://evil.example",
                        "Access-Control-Request-Method": "POST",
                    },
                )
                assert r_403_opt.status_code == 403
                assert "access-control-allow-origin" not in r_403_opt.headers

                # Duplicate Origin header -> 403
                r_403_dup = await _send_asgi(raw_headers=[
                    (b"host", b"10.100.100.88:18080"),
                    (b"origin", b"https://a.example"),
                    (b"origin", b"https://b.example"),
                ])
                assert r_403_dup.status_code == 403

                # Trusted Origin allowed when explicitly configured, with exact ACAO + Vary,
                # and browser OPTIONS preflight returns 204 with CORS allow headers.
                monkeypatch.setenv("MCP_ALLOWED_ORIGINS", "https://trusted.lab")
                r_ok_preflight = await _send_asgi(
                    method="OPTIONS",
                    extra_headers={
                        "Origin": "https://trusted.lab",
                        "Access-Control-Request-Method": "POST",
                    },
                )
                assert r_ok_preflight.status_code == 204
                assert r_ok_preflight.headers.get("access-control-allow-origin") == "https://trusted.lab"
                assert "POST" in (r_ok_preflight.headers.get("access-control-allow-methods") or "")
                assert "origin" in (r_ok_preflight.headers.get("vary") or "").lower()
                assert r_ok_preflight.content == b""

                r_ok_origin = await _send_asgi(extra_headers={"Origin": "https://trusted.lab"})
                assert r_ok_origin.status_code == 200
                assert r_ok_origin.headers.get("access-control-allow-origin") == "https://trusted.lab"
                assert "origin" in (r_ok_origin.headers.get("vary") or "").lower()
                monkeypatch.delenv("MCP_ALLOWED_ORIGINS", raising=False)

                # 5. Non-POST methods -> 405 with Allow: POST; HEAD returns empty body
                for method in ("GET", "DELETE", "PUT", "OPTIONS"):
                    r_405 = await _send_asgi(method=method)
                    assert r_405.status_code == 405
                    assert r_405.headers.get("allow") == "POST"
                r_head = await _send_asgi(
                    method="HEAD",
                    raw_headers=[(b"host", b"10.100.100.88:18080")],
                )
                assert r_head.status_code == 405
                assert r_head.headers.get("allow") == "POST"
                assert r_head.content == b""

                # 6. Valid LAN POST initialize -> 200 JSON-RPC
                r_ok = await _send_asgi()
                assert r_ok.status_code == 200
                body = r_ok.json()
                assert body["result"]["serverInfo"]["name"] == "retrieval", f"cycle={cycle}"

        # After lifespan exits -> 503 again
        assert (await _send_asgi()).status_code == 503

    asyncio.run(_scenario())


def test_real_uvicorn_loopback_peer_rejected_with_401():
    """Real TCP connection from 127.0.0.1 on INTERNAL_API_PORT must return 401."""
    state: dict[str, Any] = {}
    app = _build_stub_backend_app(state)

    class _InternalPortOnlyASGI:
        def __init__(self, inner):
            self._inner = inner

        async def __call__(self, scope, receive, send):
            if scope["type"] == "http":
                scope = dict(scope)
                scope["server"] = ("127.0.0.1", INTERNAL_API_PORT)
            await self._inner(scope, receive, send)

    server, thread, port = _start_uvicorn_server(_InternalPortOnlyASGI(app))
    try:
        with httpx.Client(trust_env=False, timeout=5.0) as cli:
            resp = cli.post(
                f"http://127.0.0.1:{port}/mcp",
                json=_init_payload(),
                headers=_mcp_headers(),
            )
        assert resp.status_code == 401
    finally:
        _stop_uvicorn_server(server, thread)


# --------------------------------------------------------------------------- #
# 4. Real uvicorn + real `streamablehttp_client` full E2E across all 26 tools
# --------------------------------------------------------------------------- #

def test_real_streamable_http_client_all_26_tools_and_header_stripping(caplog):
    state: dict[str, Any] = {}
    app = _build_stub_backend_app(state)
    wrapped = _LanScopeOverrideASGI(
        app, client=("10.100.100.99", 54321), server_port=INTERNAL_API_PORT,
    )
    server, thread, port = _start_uvicorn_server(wrapped)

    async def _run_e2e():
        url = f"http://127.0.0.1:{port}/mcp"
        # Verify compressed response middleware works cleanly on >1KB tools/list
        async with httpx.AsyncClient(trust_env=False, timeout=10.0) as raw_cli:
            r_list = await raw_cli.post(
                url,
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                headers=_mcp_headers(**{"Accept-Encoding": "gzip"}),
            )
            assert r_list.status_code == 200
            assert r_list.headers.get("content-encoding") == "gzip"
            assert len(r_list.json()["result"]["tools"]) == 33

        # Deliberately inject spoofed identity headers on the MCP client connection
        spoofed_headers = {
            "X-Retrival-User-Id": "spoofed-alice",
            "X-Retrival-Username": "spoofed-name",
            "X-Retrival-User-Tier": "paying",
            "X-Internal-Token": "forged-token",
        }
        async with streamablehttp_client(url, headers=spoofed_headers) as (read, write, _):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                assert init.serverInfo.name == "retrieval"
                assert init.instructions == REMOTE_INSTRUCTIONS

                listed = await session.list_tools()
                assert {t.name for t in listed.tools} == REMOTE_TOOL_NAMES

                def _text(res) -> str:
                    assert not res.isError, f"unexpected error: {res.content}"
                    return "\n".join(getattr(c, "text", "") for c in res.content)

                # --- Group 1: Papers / arXiv / Reviews (9 tools) ---
                assert "Paper hit for rag" in _text(
                    await session.call_tool("search_papers", {"query": "rag", "top_k": 3})
                )
                multi_papers = _text(await session.call_tool(
                    "search_papers", {"query": ["alpha", "BOOM", "gamma"]},
                ))
                assert "Query 1/3: 'alpha'" in multi_papers
                assert "Query 2/3: 'BOOM'\nERROR: HTTPStatusError:" in multi_papers
                assert "Query 3/3: 'gamma'" in multi_papers
                assert multi_papers.index("Query 1/3") < multi_papers.index("Query 2/3") < multi_papers.index("Query 3/3")

                # Batch cap: >10 queries rejected fail-closed on remote /mcp
                too_many = await session.call_tool(
                    "search_papers", {"query": [f"q{i}" for i in range(11)]},
                )
                assert too_many.isError and "at most 10 queries" in too_many.content[0].text

                assert "arXiv hit" in _text(
                    await session.call_tool("search_arxiv", {"query": "scaling"})
                )
                assert "neurips-2025-001" in _text(
                    await session.call_tool("search_within_paper", {"paper_id": "neurips-2025-001", "query": "loss"})
                )
                assert "# Full markdown" in _text(
                    await session.call_tool("get_paper_markdown", {"paper_id": "neurips-2025-001"})
                )
                assert "# Doc 123" in _text(
                    await session.call_tool("get_paper_markdown", {"paper_id": "doc:123"})
                )
                oversized = _text(
                    await session.call_tool("get_paper_markdown", {"paper_id": "doc:999999"})
                )
                assert "inline limit" in oversized
                assert "save_path" not in oversized.lower()
                assert "/api/documents/999999/markdown" in oversized

                assert "Matched Paper" in _text(
                    await session.call_tool("match_document", {"text": "abstract text"})
                )
                assert "Exact match job 42" in _text(
                    await session.call_tool("match_paper", {"paper_id": "neurips-2025-001"})
                )
                assert "Exact match job 42 [running]" in _text(
                    await session.call_tool("match_paper_status", {"task_id": 42})
                )
                assert "Exact match job 42 [cancelled]" in _text(
                    await session.call_tool("match_paper_status", {"task_id": 42, "cancel": True})
                )
                assert "Completed Match" in _text(
                    await session.call_tool("match_paper_status", {"task_id": 99})
                )
                assert "NeurIPS" in _text(await session.call_tool("list_conferences", {}))
                assert "41643953" in _text(await session.call_tool("corpus_stats", {}))

                # --- Group 2: Journal (3 tools) ---
                assert "Recorded journal entry j-1" in _text(await session.call_tool(
                    "journal_record", {"body": "fixed bug", "scope_dir": "C:\\Users\\Arc\\Prd\\retrival"},
                ))
                j_multi = _text(await session.call_tool(
                    "journal_search", {"query": ["q1", "q2"], "scope_dir": "/srv/project"},
                ))
                assert j_multi.count("ONE-TIME NOTICE") == 1
                j_miss = _text(await session.call_tool(
                    "journal_search", {"query": "MISS", "scope_dir": "/srv/project"},
                ))
                assert "journal_index_dir" not in j_miss
                assert "index_inventory()" in j_miss
                assert "Recent journal entries" in _text(await session.call_tool(
                    "journal_recent", {"scope_dir": "/srv/project"},
                ))

                # --- Group 3: ACE Playbook (5 tools) ---
                assert "Playbook added new bullet" in _text(await session.call_tool(
                    "ace_smart_reflect", {"code": "Always wait=True", "scope_dir": "/srv/project"},
                ))
                assert "Nothing to reflect" in _text(await session.call_tool(
                    "ace_smart_reflect", {"code": "   ", "scope_dir": "/srv/project"},
                ))
                assert "Always use wait=True" in _text(await session.call_tool(
                    "ace_context_aware", {"query": "qdrant", "scope_dir": "/srv/project"},
                ))
                assert "Playbook guidelines" in _text(await session.call_tool(
                    "ace_enhance_prompt", {"prompt": "upsert batch", "scope_dir": "/srv/project"},
                ))
                assert "Playbook guidelines" in _text(await session.call_tool(
                    "ace_smart_generate", {"prompt": "upsert", "scope_dir": "/srv/project", "auto_enhance": True},
                ))
                assert "enhanced prompt" in _text(await session.call_tool(
                    "ace_smart_generate", {"prompt": "upsert", "scope_dir": "/srv/project", "auto_enhance": False},
                ))
                assert "Playbook (1 bullets)" in _text(await session.call_tool(
                    "ace_playbook", {"scope_dir": "/srv/project"},
                ))
                assert "Playbook (1 bullets)" in _text(await session.call_tool(
                    "ace_playbook", {"scope_dir": "*"},
                ))
                wildcard_call = [c for c in state["calls"] if c["route"] == "/api/playbook/bullets/list"][-1]
                assert wildcard_call["payload"]["project_slug"] is None

                # --- Group 4: Code KB (3 tools) ---
                c_hit = _text(await session.call_tool(
                    "search_code", {"query": "McpEndpoint", "repo_root": "/srv/project"},
                ))
                assert "CODE NOTICE" in c_hit and "McpEndpoint" in c_hit
                c_miss = _text(await session.call_tool(
                    "search_code", {"query": "MISS", "repo_root": "/srv/project"},
                ))
                assert "index_code" not in c_miss and "index_inventory()" in c_miss
                assert "Federated code matches" in _text(await session.call_tool(
                    "search_code", {"query": "search", "repo_root": "*", "sources": "private"},
                ))
                assert "Federated code matches" in _text(await session.call_tool(
                    "search_code", {"query": "search", "repo_root": ["/srv/a", "/srv/b"], "sources": "private"},
                ))
                assert "Federated code matches" in _text(await session.call_tool(
                    "search_code", {"query": "search", "repo_root": "*", "sources": "all"},
                ))
                assert "qdrant@abcdef1234" in _text(await session.call_tool(
                    "search_code", {"query": "search", "sources": "public"},
                ))
                # Unknown public source_id returns helpful valid list
                bad_pub = await session.call_tool(
                    "search_code", {"query": "search", "sources": "public", "source_ids": ["nonexistent"]},
                )
                assert bad_pub.isError and "Valid source_ids: qdrant" in bad_pub.content[0].text
                # Invalid flag combinations & scopes rejected cleanly
                for bad_args in (
                    {"query": "x"},
                    {"query": "x", "sources": "public", "repo_root": "/srv/a"},
                    {"query": "x", "sources": "public", "path_glob": "src/**"},
                    {"query": "x", "sources": "private", "repo_root": "/srv/a", "source_ids": ["qdrant"]},
                    {"query": "x", "sources": "private", "repo_root": []},
                ):
                    res = await session.call_tool("search_code", bad_args)
                    assert res.isError, f"expected error for {bad_args}"

                rel_scope = await session.call_tool("journal_recent", {"scope_dir": "."})
                assert rel_scope.isError

                assert "No duplicate file pairs" in _text(await session.call_tool(
                    "find_duplicate_code", {"repo_root": "/srv/project", "exclude_globs": []},
                ))
                dup_call = [c for c in state["calls"] if c["route"] == "/api/code/duplicates"][-1]
                assert dup_call["payload"]["exclude_globs"] == []
                assert "Inventory:" in _text(await session.call_tool("index_inventory", {}))

                # --- Group 5: Public Code Admin (6 tools) ---
                assert "Public code sources: 1 configured" in _text(
                    await session.call_tool("list_public_code_sources", {})
                )
                added = _text(await session.call_tool(
                    "add_public_code_source", {
                        "source_id": "newrepo", "domain": "databases",
                        "upstream_url": "https://github.com/org/newrepo.git",
                        "relative_path": "databases/newrepo", "index_now": True,
                    },
                ))
                assert "newrepo" in added and "pub-add-1" in added
                assert "pub-chk-1" in _text(await session.call_tool("check_public_code_updates", {}))
                assert "pub-idx-1" in _text(await session.call_tool("index_public_code_sources", {}))
                assert "scheduled/60m" in _text(await session.call_tool(
                    "set_public_code_update_policy",
                    {"source_id": "qdrant", "update_policy": "scheduled", "update_interval_minutes": 60},
                ))
                assert "pub-idx-1 [completed]" in _text(await session.call_tool(
                    "public_code_job_status", {"job_id": "pub-idx-1"},
                ))
                assert "pub-idx-1 [completed]" in _text(await session.call_tool(
                    "public_code_job_status", {},
                ))

                # --- Group 6: Code & Research Intelligence (7 tools) ---
                assert "Fast Retrieval" in _text(await session.call_tool(
                    "match_code_to_papers", {"repo_root": "/srv/project"},
                ))
                assert "Missing ablation" in _text(await session.call_tool(
                    "check_review_pitfalls", {"query": "diffusion decoding"},
                ))
                assert "Research Radar watch(es)" in _text(await session.call_tool(
                    "manage_research_radar", {"action": "watch", "repo_root": "/srv/project", "label": "DLM"},
                ))
                assert "New DLM" in _text(await session.call_tool(
                    "research_radar", {"action": "run"},
                ))
                assert "New DLM" in _text(await session.call_tool(
                    "research_radar", {"action": "latest"},
                ))
                assert "Removed Research Radar watch id=7" in _text(await session.call_tool(
                    "manage_research_radar", {"action": "unwatch", "watch_id": 7},
                ))
                assert "qdrant@abcdef1234" in _text(await session.call_tool(
                    "find_oss_reference", {"repo_root": "/srv/project", "sources": "all"},
                ))
                assert "app/untested.py" in _text(await session.call_tool(
                    "find_untested_code", {"repo_root": "/srv/project"},
                ))
                assert "zombie_fn" in _text(await session.call_tool(
                    "analyze_code_health", {"repo_root": "/srv/project"},
                ))
                # Strict cross-validation & remote-scope guards on new remote tools
                for bad_oss in (
                    {"repo_root": "/srv/project", "sources": "private", "source_ids": ["qdrant"]},
                    {"code": "def f(): pass", "sources": "all"},
                    {"repo_root": "/srv/project", "code": "def f(): pass", "sources": "public"},
                    {"repo_root": ".", "sources": "private"},
                ):
                    r_bad = await session.call_tool("find_oss_reference", bad_oss)
                    assert r_bad.isError, f"expected error for find_oss_reference({bad_oss})"
                for tool_name, bad_payload in (
                    ("find_untested_code", {"repo_root": "."}),
                    ("analyze_code_health", {"repo_root": "~/repo"}),
                    ("match_code_to_papers", {"repo_root": "."}),
                ):
                    r_bad = await session.call_tool(tool_name, bad_payload)
                    assert r_bad.isError, f"expected scope error for {tool_name}({bad_payload})"

    try:
        with caplog.at_level(logging.INFO, logger="app.mcp.dispatch"):
            asyncio.run(_run_e2e())
    finally:
        _stop_uvicorn_server(server, thread)

    # Verify identity header stripping & inner identity encoding across every call
    assert state["calls"], "expected captured backend calls"
    for call in state["calls"]:
        assert call["owner"] == "internal-admin"
        assert "x-retrival-user-id" not in call["headers"]
        assert "x-retrival-username" not in call["headers"]
        assert "x-retrival-user-tier" not in call["headers"]
        assert "x-internal-token" not in call["headers"]
        assert call["headers"].get("accept-encoding") == "identity"
        assert call["headers"].get("content-encoding") != "zstd"

    assert any(
        rec.levelno == logging.ERROR and "mcp.tool.upstream_5xx" in rec.message
        for rec in caplog.records
    )


# --------------------------------------------------------------------------- #
# 5. INTERNAL_TOKEN + trust_lan=0 compatibility
# --------------------------------------------------------------------------- #

def test_internal_token_with_trust_lan_false_succeeds_when_authorized(monkeypatch):
    monkeypatch.setenv("INTERNAL_TOKEN", "secret-tok-123")
    state: dict[str, Any] = {}
    app = _build_stub_backend_app(state, internal_token="secret-tok-123", trust_lan=False)
    wrapped = _LanScopeOverrideASGI(
        app, client=("10.100.100.99", 54321), server_port=INTERNAL_API_PORT,
    )
    server, thread, port = _start_uvicorn_server(wrapped)

    async def _run():
        async with streamablehttp_client(
            f"http://127.0.0.1:{port}/mcp",
            headers={"X-Internal-Token": "secret-tok-123"},
        ) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool("corpus_stats", {})

    try:
        res = asyncio.run(_run())
    finally:
        _stop_uvicorn_server(server, thread)

    assert not res.isError
    assert "41643953" in res.content[0].text


# --------------------------------------------------------------------------- #
# 6. Timeout, unhandled 500 traceback, inner TimeoutError & CancelledError
# --------------------------------------------------------------------------- #

def test_anyio_fail_after_enforces_timeout_over_asgi_transport(monkeypatch):
    state: dict[str, Any] = {"stats_delay_s": 0.8}
    app = _build_stub_backend_app(state)
    monkeypatch.setattr(mcp_tools_mod, "TIMEOUT_INTERACTIVE_S", 0.1)

    wrapped = _LanScopeOverrideASGI(
        app, client=("10.100.100.99", 54321), server_port=INTERNAL_API_PORT,
    )
    server, thread, port = _start_uvicorn_server(wrapped)

    async def _call_slow():
        async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                # Measure ONLY the timed-out call_tool, never the initialize handshake.
                t0 = time.perf_counter()
                res = await session.call_tool("corpus_stats", {})
                return res, time.perf_counter() - t0

    try:
        res, elapsed = asyncio.run(_call_slow())
    finally:
        _stop_uvicorn_server(server, thread)

    assert res.isError
    assert "timed out after 0.1s" in res.content[0].text
    assert elapsed < 0.7


def test_unhandled_500_logs_full_traceback_via_inner_shim(caplog):
    state: dict[str, Any] = {"crash_stats": True}
    app = _build_stub_backend_app(state)
    wrapped = _LanScopeOverrideASGI(
        app, client=("10.100.100.99", 54321), server_port=INTERNAL_API_PORT,
    )
    server, thread, port = _start_uvicorn_server(wrapped)

    async def _call_crash():
        async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool("corpus_stats", {})

    try:
        with caplog.at_level(logging.ERROR, logger="app.mcp.dispatch"):
            res = asyncio.run(_call_crash())
    finally:
        _stop_uvicorn_server(server, thread)

    assert res.isError
    assert any(
        "mcp.asgi.unhandled" in rec.message and rec.exc_info is not None
        and "root_cause_boom" in str(rec.exc_info[1])
        for rec in caplog.records
    )


def test_run_remote_tool_preserves_inner_timeout_and_logs_cancellation(caplog):
    app = FastAPI()

    class _FakeReq:
        scope = {"client": ("10.100.100.99", 55555), "server": ("10.100.100.88", INTERNAL_API_PORT)}

    class _FakeCtx:
        class request_context:
            request = _FakeReq()

    async def _raise_inner_timeout(_client):
        raise TimeoutError("upstream qdrant lock wait")

    async def _hang(_client):
        await asyncio.sleep(5.0)

    async def _scenario():
        with pytest.raises(TimeoutError, match="upstream qdrant lock wait"):
            await run_remote_tool(
                app, _FakeCtx(), tool_name="corpus_stats", timeout_s=10.0, fn=_raise_inner_timeout,
            )

        task = asyncio.create_task(run_remote_tool(
            app, _FakeCtx(), tool_name="corpus_stats", timeout_s=10.0, fn=_hang,
        ))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with caplog.at_level(logging.INFO, logger="app.mcp.dispatch"):
        asyncio.run(_scenario())

    messages = [rec.message for rec in caplog.records]
    assert any("outcome=TimeoutError" in m for m in messages)
    assert any("outcome=cancelled" in m for m in messages)
    assert not any("outcome=ok" in m for m in messages)


# --------------------------------------------------------------------------- #
# 7. Real production FastAPI routers + real SQLite E2E over Streamable HTTP
# --------------------------------------------------------------------------- #

def test_real_fastapi_routers_end_to_end_over_streamable_http(monkeypatch):
    """Mount the REAL production `playbook`, `journal`, and `index_catalog` routers
    backed by a real SQLite database (no stub route handlers) to catch any route path
    or Pydantic request/response schema drift."""
    import hashlib
    import math
    from contextlib import contextmanager as _cm

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.api.routes import index_catalog as index_catalog_route
    from app.api.routes import journal as journal_route
    from app.api.routes import playbook as playbook_route
    from app.services.index_catalog.repository import IndexCatalogRepository
    from app.services.index_catalog.service import IndexCatalogService
    from app.services.journal.repository import JournalRepository
    from app.services.journal.service import JournalService
    from app.services.playbook.service import PlaybookService
    from core.db.database import Base

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_local = sessionmaker(bind=engine, expire_on_commit=False)

    @_cm
    def _sf():
        sess = session_local()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()

    def _det_embed(texts):
        out = []
        for text in texts:
            vec = [0.0] * 16
            for tok in text.lower().split():
                vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 16] += 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            out.append([x / norm for x in vec] if norm else vec)
        return out

    class _NoopJournalVectorStore:
        def upsert_chunks(self, *_args, **_kwargs):
            return 0

        def delete_entries(self, *_args, **_kwargs):
            return 0

    pb_svc = PlaybookService(embed_fn=_det_embed, session_factory=_sf)
    cat_svc = IndexCatalogService(repository=IndexCatalogRepository(session_factory=_sf))
    j_repo = JournalRepository(session_factory=_sf)
    j_repo.ensure_fts_aligned()
    j_svc = JournalService(
        repository=j_repo,
        vector_store=_NoopJournalVectorStore(),
        embed_fn=lambda texts, include_sparse, **_kw: (_det_embed(texts), None),
        catalog=cat_svc,
    )

    monkeypatch.setattr(playbook_route, "get_playbook_service", lambda: pb_svc)
    monkeypatch.setattr(journal_route, "get_journal_service", lambda: j_svc)
    monkeypatch.setattr(journal_route, "get_index_catalog_service", lambda: cat_svc)
    monkeypatch.setattr(journal_route, "claim_scope_notice", lambda *_a, **_kw: None)
    monkeypatch.setattr(index_catalog_route, "get_index_catalog_service", lambda: cat_svc)

    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        async with mcp_lifespan(app):
            yield

    real_app = FastAPI(lifespan=_lifespan)
    real_app.add_middleware(
        McpBypassMiddleware,
        middleware_cls=CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    real_app.add_middleware(CompressedResponseMiddleware, minimum_size=1024)
    real_app.add_middleware(McpBypassMiddleware, middleware_cls=CompressedRequestMiddleware)
    real_app.include_router(playbook_route.router, prefix="/api/playbook")
    real_app.include_router(journal_route.router, prefix="/api/journal")
    real_app.include_router(index_catalog_route.router, prefix="/api/index")
    install_streamable_mcp(real_app)

    wrapped = _LanScopeOverrideASGI(
        real_app, client=("10.100.100.99", 54321), server_port=INTERNAL_API_PORT,
    )
    server, thread, port = _start_uvicorn_server(wrapped)

    async def _run_real():
        async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()

                def _text(res) -> str:
                    assert not res.isError, f"unexpected error: {res.content}"
                    return "\n".join(getattr(c, "text", "") for c in res.content)

                scope = "/srv/realproj"
                # Real PlaybookService + real /api/playbook/* Pydantic schemas
                assert "added new bullet" in _text(await session.call_tool(
                    "ace_smart_reflect",
                    {"code": "Always pin wait=True on Qdrant upserts", "scope_dir": scope, "domain": "qdrant"},
                ))
                assert "Always pin wait=True" in _text(await session.call_tool(
                    "ace_context_aware", {"query": "qdrant upsert", "scope_dir": scope},
                ))
                assert "Playbook guidelines" in _text(await session.call_tool(
                    "ace_enhance_prompt", {"prompt": "write qdrant upsert", "scope_dir": scope},
                ))
                assert "Always pin wait=True" in _text(await session.call_tool(
                    "ace_smart_generate", {"prompt": "write qdrant upsert", "scope_dir": scope},
                ))
                assert "Playbook (1 bullets)" in _text(await session.call_tool(
                    "ace_playbook", {"scope_dir": scope},
                ))
                assert "Playbook (1 bullets)" in _text(await session.call_tool(
                    "ace_playbook", {"scope_dir": "*"},
                ))

                # Real JournalService + real SQLite FTS5 + real /api/journal/* routes
                assert "Recorded journal entry" in _text(await session.call_tool(
                    "journal_record",
                    {"body": "Migrated all 6 Qdrant collections to turbo8 bits1_5.", "title": "qdrant-note", "scope_dir": scope},
                ))
                recent = _text(await session.call_tool(
                    "journal_recent", {"scope_dir": scope, "limit": 5},
                ))
                assert "qdrant-note" in recent
                found = _text(await session.call_tool(
                    "journal_search", {"query": "turbo8", "scope_dir": scope, "mode": "keyword"},
                ))
                assert "qdrant-note" in found
                missed = _text(await session.call_tool(
                    "journal_search", {"query": "NONEXISTENT_XYZ_TOKEN", "scope_dir": scope, "mode": "keyword"},
                ))
                assert "No matching journal entries" in missed and "journal_index_dir" not in missed

                # Real IndexCatalogService + real /api/index/inventory route
                inv = _text(await session.call_tool("index_inventory", {}))
                assert "No indexed files reported yet" in inv

    try:
        asyncio.run(_run_real())
    finally:
        _stop_uvicorn_server(server, thread)
        engine.dispose()
