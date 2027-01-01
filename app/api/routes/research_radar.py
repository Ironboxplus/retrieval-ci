"""REST routes for Module 4A: Daily arXiv Research Radar.

Mounted under ``/api/research-radar`` (cleanly outside ``/api/code/*`` so gateway
``DELETE /api/code/{rest:path}`` forwarding can never accidentally expose watch deletes).
All blocking SQLite/Qdrant work is offloaded via ``asyncio.to_thread``.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.api.identity import resolve_admin, resolve_owner
from app.services.pipeline.arxiv_stages import NotADeltaRun
from app.services.research_radar.radar import (
    get_research_radar_service,
    load_delta_new_paper_ids,
    validate_completed_delta_task,
)
from core.indexing.embedders.bge_m3_core import InputTooLong
from core.storage.qdrant_store import QdrantRetrievalUpstreamError

try:
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
    _QDRANT_ERRS: list[type[Exception]] = [
        QdrantRetrievalUpstreamError,
        UnexpectedResponse,
        ResponseHandlingException,
    ]
except Exception:  # pragma: no cover - optional client package
    _QDRANT_ERRS = [QdrantRetrievalUpstreamError]

try:
    import grpc as _grpc
    _QDRANT_ERRS.append(_grpc.RpcError)
except Exception:  # pragma: no cover - optional grpcio
    pass

_QDRANT_UPSTREAM_ERRORS: tuple[type[Exception], ...] = tuple(_QDRANT_ERRS)

router = APIRouter()
_UserId = Header(default=None, alias="X-Retrival-User-Id")
_Tier = Header(default=None, alias="X-Retrival-User-Tier")


async def _run_radar(operation):
    try:
        return await asyncio.to_thread(operation)
    except HTTPException:
        raise
    except NotADeltaRun as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (InputTooLong, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except _QDRANT_UPSTREAM_ERRORS as exc:
        raise HTTPException(status_code=503, detail=f"Qdrant retrieval unavailable: {exc}") from exc


class ResearchRadarWatchCreateRequest(BaseModel):
    project: str | None = Field(default=None, max_length=2000)
    topic_query: str | None = Field(default=None, max_length=4000)
    label: str | None = Field(default=None, max_length=200)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    max_papers: int = Field(default=5, ge=1, le=50)
    enabled: bool = True


class ResearchRadarRunRequest(BaseModel):
    delta_task_id: int | None = Field(default=None, ge=1)
    all_owners: bool = False
    force: bool = False


@router.get("/watches")
async def list_radar_watches(
    request: Request,
    include_disabled: bool = False,
    user_id: str | None = _UserId,
) -> dict[str, Any]:
    owner = resolve_owner(request, user_id)

    def _work() -> dict[str, Any]:
        watches = get_research_radar_service().list_watches(
            owner, include_disabled=include_disabled,
        )
        return {"watches": watches, "total": len(watches)}

    return await _run_radar(_work)


@router.post("/watches", status_code=201)
async def upsert_radar_watch(
    body: ResearchRadarWatchCreateRequest,
    request: Request,
    user_id: str | None = _UserId,
) -> dict[str, Any]:
    owner = resolve_owner(request, user_id)

    def _work() -> dict[str, Any]:
        watch = get_research_radar_service().upsert_watch(
            owner_user_id=owner,
            project=body.project,
            topic_query=body.topic_query,
            label=body.label,
            min_score=body.min_score,
            max_papers=body.max_papers,
            enabled=body.enabled,
        )
        return {"watch": watch}

    return await _run_radar(_work)


@router.delete("/watches/{watch_id}")
async def delete_radar_watch(
    watch_id: int,
    request: Request,
    user_id: str | None = _UserId,
) -> dict[str, Any]:
    """Delete caller's own watch (404 for unknown or another owner's watch — never 403 oracle)."""
    owner = resolve_owner(request, user_id)

    def _work() -> dict[str, Any]:
        deleted = get_research_radar_service().delete_watch(
            owner_user_id=owner, watch_id=watch_id,
        )
        if not deleted:
            raise HTTPException(status_code=404, detail="watch not found")
        return {"deleted": True, "watch_id": watch_id}

    return await _run_radar(_work)


@router.post("/run")
async def run_radar(
    body: ResearchRadarRunRequest,
    request: Request,
    user_id: str | None = _UserId,
    tier: str | None = _Tier,
) -> dict[str, Any]:
    """Run Research Radar against a completed arXiv delta task (latest if omitted).

    ``all_owners=False`` runs ONLY the caller's watches (``resolve_owner``).
    ``all_owners=True`` requires ``resolve_admin`` (fail-closed 403).
    """
    owner = resolve_owner(request, user_id)
    if body.all_owners:
        resolve_admin(request, user_id, tier)

    def _work() -> dict[str, Any]:
        svc = get_research_radar_service()
        tid = body.delta_task_id
        if tid is None:
            tid = svc.latest_completed_delta_task_id()
            if tid is None:
                raise HTTPException(
                    status_code=404, detail="no completed arXiv delta task found",
                )
        else:
            ok, reason = validate_completed_delta_task(svc._session_factory, tid)
            if not ok:
                code = 409 if reason.startswith("not_completed:") else 404
                raise HTTPException(status_code=code, detail=reason.split(":", 1)[-1])
        new_ids = load_delta_new_paper_ids(tid)
        res = svc.run_for_delta(
            delta_task_id=tid,
            new_paper_ids=new_ids,
            owner_user_id=(None if body.all_owners else owner),
            all_owners=body.all_owners,
            force=body.force,
            embed_priority="interactive",
        )
        return asdict(res)

    return await _run_radar(_work)


@router.get("/hits")
async def list_radar_hits(
    request: Request,
    watch_id: int | None = Query(default=None, ge=1),
    project: str | None = Query(default=None, max_length=2000),
    delta_task_id: int | None = Query(default=None, ge=1),
    limit: int = Query(default=20, ge=1, le=200),
    user_id: str | None = _UserId,
) -> dict[str, Any]:
    owner = resolve_owner(request, user_id)

    def _work() -> dict[str, Any]:
        hits = get_research_radar_service().list_hits(
            owner,
            watch_id=watch_id,
            project=project,
            delta_task_id=delta_task_id,
            limit=limit,
        )
        return {"hits": hits, "total": len(hits)}

    return await _run_radar(_work)
