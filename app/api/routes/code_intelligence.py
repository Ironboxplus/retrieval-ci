"""REST routes for Code & Research Intelligence (Modules 1–3 alerts/staleness,
Module 4B/4C code-to-papers & review pitfalls, Module 5A/5B reuse & OSS reference,
Module 6 test gaps, Module 7 code health).

Mounted under ``/api/code`` (LAN/internal compute plane; not exposed on the BWH
public edge). All blocking DB/Qdrant/embed work is offloaded via ``asyncio.to_thread``.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.api.identity import resolve_admin, resolve_owner
from app.services.code_kb.analysis_store import CodeAnalysisStore
from app.services.code_kb.code_health import (
    DEFAULT_FOREIGN_SHARE,
    DEFAULT_MARGIN,
    DEFAULT_MAX_CHUNKS as HEALTH_DEFAULT_MAX_CHUNKS,
    DEFAULT_MIN_DIR_FILES,
    SERVER_MAX_CHUNKS as HEALTH_SERVER_MAX_CHUNKS,
    analyze_code_health,
)
from app.services.code_kb.doc_staleness import scan_doc_staleness
from app.services.code_kb.duplicates import ScopeChangedDuringScan
from app.services.code_kb.reuse import (
    PRIVATE_REUSE_DEFAULT_MAX_CHUNKS,
    PRIVATE_REUSE_MAX_CHUNKS_CAP,
    find_oss_reference,
    scan_cross_private_reuse,
)
from app.services.code_kb.scope_access import scope_aliases
from app.services.code_kb.test_gaps import (
    DEFAULT_MAX_PROD_CHUNKS,
    DEFAULT_MAX_TEST_CHUNKS,
    DEFAULT_MIN_LINES,
    DEFAULT_SEMANTIC_THRESHOLD,
    SERVER_MAX_PROD_CHUNKS,
    SERVER_MAX_TEST_CHUNKS,
    find_untested_code,
)
from app.services.public_code.source_catalog import PublicSourceSelectionError
from app.services.research_radar.code_to_papers import (
    DEFAULT_SIM_THRESHOLD as C2P_DEFAULT_SIM,
    MAX_CODE_CHUNKS_CAP,
    match_code_to_papers,
)
from app.services.research_radar.review_pitfalls import check_review_pitfalls
from app.services.scope_paths import canonicalize_scope_path, is_windows_scope
from core.code_kb.snippet_chunker import MAX_SNIPPET_CHARS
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


async def _run_intel(operation):
    """Run blocking intelligence service off the event loop with consistent HTTP error mapping."""
    try:
        return await asyncio.to_thread(operation)
    except HTTPException:
        raise
    except ScopeChangedDuringScan as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (PublicSourceSelectionError, InputTooLong, ValueError) as exc:
        msg = str(exc)
        status = 404 if msg.startswith("unknown public-code source:") else 422
        raise HTTPException(status_code=status, detail=msg) from exc
    except _QDRANT_UPSTREAM_ERRORS as exc:
        raise HTTPException(status_code=503, detail=f"Qdrant retrieval unavailable: {exc}") from exc


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------

class DocStalenessRequest(BaseModel):
    project: str = Field(..., min_length=1, max_length=2000)
    include_archive: bool = False
    max_docs: int = Field(default=80, ge=1, le=200)


class CodeToPapersRequest(BaseModel):
    project: str | None = Field(default=None, max_length=2000)
    path_glob: str | None = Field(default=None, max_length=500)
    code: str | None = Field(default=None, max_length=MAX_SNIPPET_CHARS)
    language: str | None = Field(default=None, max_length=50)
    include_papers: bool = True
    include_arxiv: bool = True
    venue: str | None = Field(default=None, max_length=200)
    year: int | list[int] | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    max_code_chunks: int = Field(default=16, ge=1, le=MAX_CODE_CHUNKS_CAP)
    per_chunk_k: int = Field(default=20, ge=5, le=50)
    sim_threshold: float = Field(default=C2P_DEFAULT_SIM, ge=0.0, le=1.0)
    agg: Literal["coverage", "maxsim"] = "coverage"


class ReviewPitfallsRequest(BaseModel):
    query: str | None = Field(default=None, max_length=8000)
    project: str | None = Field(default=None, max_length=2000)
    path_glob: str | None = Field(default=None, max_length=500)
    venue: str | None = Field(default=None, max_length=200)
    year: int | list[int] | None = None
    top_k: int = Field(default=10, ge=1, le=30)
    rerank: bool = True


class CrossPrivateReuseRequest(BaseModel):
    project: str = Field(..., min_length=1, max_length=2000)
    path_glob: str | None = Field(default=None, max_length=500)
    threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    min_shared_chunks: int = Field(default=2, ge=1, le=50)
    max_pairs: int = Field(default=20, ge=1, le=200)
    max_chunks: int = Field(
        default=PRIVATE_REUSE_DEFAULT_MAX_CHUNKS, ge=1, le=PRIVATE_REUSE_MAX_CHUNKS_CAP,
    )
    exclude_globs: list[str] | None = Field(default=None, max_length=100)


class OssReferenceRequest(BaseModel):
    project: str | None = Field(default=None, max_length=2000)
    path_glob: str | None = Field(default=None, max_length=500)
    code: str | None = Field(default=None, max_length=MAX_SNIPPET_CHARS)
    source_ids: list[str] = Field(default_factory=list, max_length=100)
    domains: list[str] = Field(default_factory=list, max_length=50)
    language: str | None = Field(default=None, max_length=50)
    threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    top_k: int = Field(default=10, ge=1, le=50)
    max_chunks: int = Field(default=16, ge=1, le=24)
    rerank: bool = False


class TestGapRequest(BaseModel):
    project: str = Field(..., min_length=1, max_length=2000)
    path_glob: str | None = Field(default=None, max_length=500)
    min_lines: int = Field(default=DEFAULT_MIN_LINES, ge=1, le=500)
    semantic_threshold: float = Field(default=DEFAULT_SEMANTIC_THRESHOLD, ge=0.0, le=1.0)
    max_results: int = Field(default=20, ge=1, le=100)
    max_prod_chunks: int = Field(default=DEFAULT_MAX_PROD_CHUNKS, ge=50, le=SERVER_MAX_PROD_CHUNKS)
    max_test_chunks: int = Field(default=DEFAULT_MAX_TEST_CHUNKS, ge=50, le=SERVER_MAX_TEST_CHUNKS)
    exclude_globs: list[str] | None = Field(default=None, max_length=100)
    test_globs: list[str] | None = Field(default=None, max_length=50)


class CodeHealthRequest(BaseModel):
    project: str = Field(..., min_length=1, max_length=2000)
    path_glob: str | None = Field(default=None, max_length=500)
    include_misplaced: bool = True
    include_dead_code: bool = True
    include_doc_staleness: bool = True
    include_alerts: bool = True
    max_results: int = Field(default=20, ge=1, le=100)
    max_chunks: int = Field(default=HEALTH_DEFAULT_MAX_CHUNKS, ge=100, le=HEALTH_SERVER_MAX_CHUNKS)
    min_dir_files: int = Field(default=DEFAULT_MIN_DIR_FILES, ge=2, le=50)
    foreign_share_threshold: float = Field(default=DEFAULT_FOREIGN_SHARE, ge=0.0, le=1.0)
    margin_threshold: float = Field(default=DEFAULT_MARGIN, ge=0.0, le=1.0)
    exclude_globs: list[str] | None = Field(default=None, max_length=100)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/analysis/alerts")
async def list_scope_alerts(
    request: Request,
    project: str = Query(..., min_length=1, max_length=2000),
    user_id: str | None = _UserId,
) -> dict[str, Any]:
    """Read-only inspection of persisted background analysis alerts for one scope."""
    owner = resolve_owner(request, user_id)

    def _work() -> dict[str, Any]:
        canonical = canonicalize_scope_path(project)
        alerts = CodeAnalysisStore().list_alerts(owner, canonical)
        return {"project": canonical, "alerts": alerts, "total": len(alerts)}

    return await _run_intel(_work)


@router.post("/doc-staleness")
async def check_doc_staleness(
    body: DocStalenessRequest,
    request: Request,
    user_id: str | None = _UserId,
) -> dict[str, Any]:
    """On-demand doc–code path staleness scan against SQLite IndexCatalog (0 Qdrant queries)."""
    owner = resolve_owner(request, user_id)

    def _work() -> dict[str, Any]:
        canonical = canonicalize_scope_path(body.project)
        aliases = scope_aliases(owner=owner, project=canonical)
        res = scan_doc_staleness(
            owner_user_id=owner,
            project=canonical,
            aliases=aliases,
            case_sensitive=not is_windows_scope(canonical),
            include_archive=body.include_archive,
            max_docs=body.max_docs,
        )
        return {
            "project": canonical,
            "findings": [f.to_json() for f in res.findings],
            "checked_code_files": res.checked_code_files,
            "checked_docs": res.checked_docs,
            "skipped_reason": res.skipped_reason,
            "notice": res.notice,
        }

    return await _run_intel(_work)


@router.post("/match-papers")
async def code_match_papers(
    body: CodeToPapersRequest,
    request: Request,
    user_id: str | None = _UserId,
) -> dict[str, Any]:
    """Map an indexed code repo/path_glob or raw code snippet to top papers & arXiv."""
    owner = resolve_owner(request, user_id)

    def _work() -> dict[str, Any]:
        res = match_code_to_papers(
            owner_user_id=owner,
            project=body.project,
            path_glob=body.path_glob,
            code=body.code,
            language=body.language,
            include_papers=body.include_papers,
            include_arxiv=body.include_arxiv,
            venue=body.venue,
            year=body.year,
            top_k=body.top_k,
            max_code_chunks=body.max_code_chunks,
            per_chunk_k=body.per_chunk_k,
            sim_threshold=body.sim_threshold,
            agg=body.agg,
        )
        return asdict(res)

    return await _run_intel(_work)


@router.post("/review-pitfalls")
async def code_review_pitfalls(
    body: ReviewPitfallsRequest,
    request: Request,
    user_id: str | None = _UserId,
) -> dict[str, Any]:
    """Retrieve OpenReview reviewer critique examples relevant to a method or code scope."""
    owner = resolve_owner(request, user_id)

    def _work() -> dict[str, Any]:
        res = check_review_pitfalls(
            owner_user_id=owner,
            query=body.query,
            project=body.project,
            path_glob=body.path_glob,
            venue=body.venue,
            year=body.year,
            top_k=body.top_k,
            rerank=body.rerank,
        )
        return asdict(res)

    return await _run_intel(_work)


@router.post("/cross-project-reuse")
async def code_cross_project_reuse(
    body: CrossPrivateReuseRequest,
    request: Request,
    user_id: str | None = _UserId,
) -> dict[str, Any]:
    """On-demand detection of code duplicated across the caller's other private repositories."""
    owner = resolve_owner(request, user_id)

    def _work() -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if body.exclude_globs is not None:
            kwargs["exclude_globs"] = body.exclude_globs
        res = scan_cross_private_reuse(
            owner_user_id=owner,
            project=body.project,
            path_glob=body.path_glob,
            threshold=body.threshold,
            min_shared_chunks=body.min_shared_chunks,
            max_pairs=body.max_pairs,
            max_chunks=body.max_chunks,
            **kwargs,
        )
        return asdict(res)

    return await _run_intel(_work)


@router.post("/oss-reference")
async def code_oss_reference(
    body: OssReferenceRequest,
    request: Request,
    user_id: str | None = _UserId,
    tier: str | None = _Tier,
) -> dict[str, Any]:
    """Compare private code or a snippet against curated active OSS repositories.

    Admin-gated fail-closed (mirrors /api/code/federated-search include_public=true).
    """
    owner = resolve_owner(request, user_id)
    resolve_admin(request, user_id, tier)

    def _work() -> dict[str, Any]:
        res = find_oss_reference(
            owner_user_id=owner,
            project=body.project,
            path_glob=body.path_glob,
            code=body.code,
            source_ids=body.source_ids,
            domains=body.domains,
            language=body.language,
            threshold=body.threshold,
            top_k=body.top_k,
            max_chunks=body.max_chunks,
            rerank=body.rerank,
        )
        return asdict(res)

    return await _run_intel(_work)


@router.post("/test-gaps")
async def code_test_gaps(
    body: TestGapRequest,
    request: Request,
    user_id: str | None = _UserId,
) -> dict[str, Any]:
    """Find untested production symbols and recommend nearest already-tested sibling templates."""
    owner = resolve_owner(request, user_id)

    def _work() -> dict[str, Any]:
        res = find_untested_code(
            owner_user_id=owner,
            project=body.project,
            path_glob=body.path_glob,
            min_lines=body.min_lines,
            semantic_threshold=body.semantic_threshold,
            max_results=body.max_results,
            max_prod_chunks=body.max_prod_chunks,
            max_test_chunks=body.max_test_chunks,
            exclude_globs=body.exclude_globs,
            test_globs=body.test_globs,
        )
        return asdict(res)

    return await _run_intel(_work)


@router.post("/health")
async def code_health(
    body: CodeHealthRequest,
    request: Request,
    user_id: str | None = _UserId,
) -> dict[str, Any]:
    """Analyze misplaced files, full-scope dead-code candidates, doc staleness, and alerts."""
    owner = resolve_owner(request, user_id)

    def _work() -> dict[str, Any]:
        res = analyze_code_health(
            owner_user_id=owner,
            project=body.project,
            path_glob=body.path_glob,
            include_misplaced=body.include_misplaced,
            include_dead_code=body.include_dead_code,
            include_doc_staleness=body.include_doc_staleness,
            include_alerts=body.include_alerts,
            max_results=body.max_results,
            max_chunks=body.max_chunks,
            min_dir_files=body.min_dir_files,
            foreign_share_threshold=body.foreign_share_threshold,
            margin_threshold=body.margin_threshold,
            exclude_globs=body.exclude_globs,
        )
        return asdict(res)

    return await _run_intel(_work)
