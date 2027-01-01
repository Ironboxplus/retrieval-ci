"""API route & auth tests for /api/code/* intelligence and /api/research-radar/*."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import code_intelligence as ci_routes
from app.api.routes import research_radar as rr_routes
from app.services.code_kb.duplicates import ScopeChangedDuringScan
from app.services.pipeline.arxiv_stages import NotADeltaRun
from app.services.research_radar.radar import ResearchRadarService
from core.storage.qdrant_store import QdrantRetrievalUpstreamError
from tests.catalog_sqlite import CatalogDb


def _make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(ci_routes.router, prefix="/api/code")
    app.include_router(rr_routes.router, prefix="/api/research-radar")
    return app


def test_oss_reference_enforces_admin_fail_closed_403(monkeypatch):
    client = TestClient(_make_app(), base_url="http://10.100.100.88:8000")
    resp = client.post(
        "/api/code/oss-reference",
        json={"code": "def foo(): return 1"},
        headers={"X-Retrival-User-Id": "u1", "X-Retrival-User-Tier": "paying"},
    )
    assert resp.status_code == 403


def test_research_radar_watch_crud_and_all_owners_admin_gate(tmp_path, monkeypatch):
    db = CatalogDb(tmp_path / "rr_api.db")
    svc = ResearchRadarService(session_factory=db.session)
    monkeypatch.setattr(rr_routes, "get_research_radar_service", lambda: svc)
    monkeypatch.setattr(rr_routes, "load_delta_new_paper_ids", lambda tid: [])

    client = TestClient(_make_app(), base_url="http://10.100.100.88:8000")
    u1_headers = {"X-Retrival-User-Id": "u1", "X-Retrival-User-Tier": "paying"}
    u2_headers = {"X-Retrival-User-Id": "u2", "X-Retrival-User-Tier": "paying"}

    r_create = client.post(
        "/api/research-radar/watches",
        json={"topic_query": "diffusion llm", "label": "DLM"},
        headers=u1_headers,
    )
    assert r_create.status_code == 201
    wid = r_create.json()["watch"]["id"]

    # Foreign delete MUST return 404 (never 403 oracle).
    r_foreign = client.delete(f"/api/research-radar/watches/{wid}", headers=u2_headers)
    assert r_foreign.status_code == 404

    # all_owners=True MUST require admin (403 for paying user).
    r_all = client.post(
        "/api/research-radar/run",
        json={"delta_task_id": 1, "all_owners": True},
        headers=u1_headers,
    )
    assert r_all.status_code == 403

    # Owner delete succeeds cleanly.
    r_del = client.delete(f"/api/research-radar/watches/{wid}", headers=u1_headers)
    assert r_del.status_code == 200 and r_del.json()["deleted"] is True


def test_match_papers_rejects_both_project_and_code_with_422():
    client = TestClient(_make_app(), base_url="http://10.100.100.88:18080")
    resp = client.post(
        "/api/code/match-papers",
        json={"project": "/repo", "code": "def f(): pass"},
        headers={"X-Retrival-User-Id": "u1"},
    )
    assert resp.status_code == 422


def test_intelligence_error_status_mapping(monkeypatch):
    client = TestClient(_make_app(), base_url="http://10.100.100.88:8000")
    headers = {"X-Retrival-User-Id": "u1", "X-Retrival-User-Tier": "admin"}

    # Unauthenticated request returns 401
    r401 = client.post("/api/code/match-papers", json={"code": "def f(): return 1"})
    assert r401.status_code == 401

    # ScopeChangedDuringScan maps to 409 Conflict (never unhandled 500)
    monkeypatch.setattr(
        ci_routes, "match_code_to_papers",
        lambda **_kw: (_ for _ in ()).throw(ScopeChangedDuringScan("scope mutated")),
    )
    r409 = client.post("/api/code/match-papers", json={"project": "/repo"}, headers=headers)
    assert r409.status_code == 409

    # QdrantRetrievalUpstreamError maps to 503
    monkeypatch.setattr(
        ci_routes, "check_review_pitfalls",
        lambda **_kw: (_ for _ in ()).throw(QdrantRetrievalUpstreamError("dense", RuntimeError("timeout"))),
    )
    r503 = client.post("/api/code/review-pitfalls", json={"query": "x"}, headers=headers)
    assert r503.status_code == 503

    # NotADeltaRun maps to 404
    monkeypatch.setattr(
        rr_routes, "load_delta_new_paper_ids",
        lambda tid: (_ for _ in ()).throw(NotADeltaRun(f"task {tid} is not a delta")),
    )
    r404 = client.post("/api/research-radar/run", json={"delta_task_id": 999}, headers=headers)
    assert r404.status_code == 404

    # Non-completed delta task returns 409 Conflict
    monkeypatch.setattr(
        rr_routes, "validate_completed_delta_task",
        lambda _sf, tid: (False, f"not_completed:arXiv delta task {tid} is running, not completed"),
    )
    r_not_done = client.post("/api/research-radar/run", json={"delta_task_id": 888}, headers=headers)
    assert r_not_done.status_code == 409

    # Native qdrant_client UnexpectedResponse maps to 503
    from qdrant_client.http.exceptions import UnexpectedResponse
    monkeypatch.setattr(
        ci_routes, "check_review_pitfalls",
        lambda **_kw: (_ for _ in ()).throw(
            UnexpectedResponse(status_code=503, reason_phrase="Unavailable", content=b"down", headers={})
        ),
    )
    r503_native = client.post("/api/code/review-pitfalls", json={"query": "x"}, headers=headers)
    assert r503_native.status_code == 503

    # Native gRPC RpcError (Qdrant gRPC DEADLINE_EXCEEDED on .88) maps to 503
    import grpc

    class _FakeGrpcTimeout(grpc.RpcError):
        pass

    monkeypatch.setattr(
        ci_routes, "scan_cross_private_reuse",
        lambda **_kw: (_ for _ in ()).throw(_FakeGrpcTimeout("DEADLINE_EXCEEDED")),
    )
    r503_grpc = client.post("/api/code/cross-project-reuse", json={"project": "/repo"}, headers=headers)
    assert r503_grpc.status_code == 503
