"""Module 4C: OpenReview Pitfall Checker over ``reviews`` (``reviews_turbo8``).

Honest, zero-LLM critique retrieval:
  - Queries ``CorpusStore`` with ``filter_dict={"source_type": "review", ...}`` (works
    identically under ``mixed`` and ``split`` layouts).
  - Never confuses hybrid RRF scores (~0.03) with dense cosine scores (~0.50):
      * ``rerank=True``: ``CorpusStore.hybrid_search`` -> ``bge-reranker-v2-m3`` ->
        relevance floor ``>= 0.25``; if reranker fails open, falls back to dense
        ``CorpusStore.search`` + ``>= 0.50``.
      * ``rerank=False``: dense ``CorpusStore.search`` directly -> ``>= 0.50``.
  - Clips query text to the BGE-M3 chunk token budget so long method proposals never
    trigger ``InputTooLong``.
  - Presents matched reviews as concrete critique **examples** with deterministic facet
    tags and explicit corpus coverage metadata (``total_review_chunks``, matched venues)
    rather than misleading population statistics over ~2,201 review chunks.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from app.services.code_kb.duplicates import _SpanClaims
from app.services.code_kb.scope_access import open_guarded_code_scope
from app.services.search_grouping import normalize_year_filter
from core.cache import stats_cache
from core.code_kb.duplicate_rollup import DEFAULT_EXCLUDE_GLOBS, is_excluded
from core.db.database import get_db_session
from core.db.models import Paper
from core.storage.corpus_store import CorpusStore, build_search_store
from core.storage.qdrant_store import sparse_dict_to_qdrant

logger = logging.getLogger("research_radar.review_pitfalls")

RERANK_FLOOR = 0.25
DENSE_FLOOR = 0.50
MAX_QUERY_CHARS = 6000
_REVIEW_COUNT_CACHE_KEY = "reviews:point_count"
_REVIEW_COUNT_TTL_S = 300.0

_CRITIQUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ablation", re.compile(r"\b(ablation|ablate|component[s]? contribution|without\s+\w+\s+module)\b", re.I)),
    ("baseline_comparison", re.compile(r"\b(baseline[s]?|prior work|sota|state[- ]of[- ]the[- ]art|missing comparison|unfair comparison)\b", re.I)),
    ("scalability_efficiency", re.compile(r"\b(latency|throughput|memory overhead|computational cost|scalability|wall[- ]clock|flops|runtime)\b", re.I)),
    ("theory_rigor", re.compile(r"\b(proof|theorem|assumption[s]?|convergence|bound[s]?|theoretical|justification)\b", re.I)),
    ("evaluation_dataset", re.compile(r"\b(benchmark[s]?|dataset[s]?|statistical significance|error bar|variance|seed[s]?|out[- ]of[- ]distribution)\b", re.I)),
    ("failure_boundary", re.compile(r"\b(limitation[s]?|failure case|edge case|sensitivity|hyperparameter|degrade[sd]?|brittle)\b", re.I)),
    ("reproducibility", re.compile(r"\b(reproduc|implementation detail|code release|hyperparameter[s]?|missing detail)\b", re.I)),
    ("novelty_positioning", re.compile(r"\b(novelty|incremental|limited contribution|closely related|delta over)\b", re.I)),
)


@dataclass
class ReviewPitfallsResult:
    query_used: str
    reviews: list[dict[str, Any]] = field(default_factory=list)
    rerank_applied: bool = False
    total_review_chunks: int | None = None
    matched_venues: list[str] = field(default_factory=list)
    coverage_note: str = ""
    scope_snapshot_state: str = "completed"
    active_index_job_id: str | None = None
    recovery_required: bool = False
    notice: str | None = None


def _default_embed_dual(text: str) -> tuple[list[float], dict[str, float] | None]:
    from core.indexing.embedders import embed_texts
    res = embed_texts([text], priority="interactive")
    dense = res.dense[0].tolist()
    sparse = res.sparse[0] if res.sparse else None
    return dense, sparse


def _clip_to_budget(text: str) -> str:
    clipped = " ".join((text or "").split())[:MAX_QUERY_CHARS]
    if not clipped:
        return ""
    try:
        from core.indexing.embedding_profile import ascii_within_limit, get_profile
        from core.indexing.token_budget import token_offsets

        profile = get_profile()
        limit = max(64, profile.chunk_max_tokens - 16)
        if ascii_within_limit(clipped, limit):
            return clipped
        offsets = token_offsets(clipped, profile)
        if len(offsets) > limit:
            clipped = clipped[:offsets[limit - 1][1]]
    except Exception:  # noqa: BLE001 - safe char fallback when tokenizer unavailable in light unit tests
        pass
    return clipped


def _tag_critique_facets(text: str) -> list[str]:
    return [name for name, pat in _CRITIQUE_PATTERNS if pat.search(text)]


def _extract_project_summary_query(scope: Any, *, path_glob: str | None) -> str:
    """Build a compact textual summary from top non-test code chunks / docstrings."""
    vs = scope.service.vector_store
    store = vs.store
    base_filter: dict[str, Any] = {
        "owner_user_id": scope.owner_user_id,
        "project": scope.aliases[0] if len(scope.aliases) == 1 else list(scope.aliases),
    }
    paths: list[str] | None = None
    if path_glob or scope.path_prefix:
        matched, _ = vs.matching_paths(
            owner_user_id=scope.owner_user_id,
            project=list(scope.aliases),
            pattern=path_glob,
            case_sensitive=scope.case_sensitive,
            path_prefix=scope.path_prefix,
        )
        paths = [
            p for p in matched
            if not is_excluded(p, DEFAULT_EXCLUDE_GLOBS, case_sensitive=scope.case_sensitive)
        ][:200]
        if not paths:
            return ""
    qf = store._build_filter({**base_filter, **({"path": paths} if paths is not None else {})})
    claims = _SpanClaims()
    snippets: list[tuple[int, str]] = []
    with scope.guard.batch():
        rows, _ = store.client.scroll(
            vs.collection_name,
            scroll_filter=qf,
            limit=128,
            offset=None,
            with_payload=["path", "start_line", "end_line", "label", "project", "code"],
            with_vectors=False,
        )
    for row in rows:
        payload = row.payload or {}
        path = str(payload.get("path") or "")
        if not path or is_excluded(path, DEFAULT_EXCLUDE_GLOBS, case_sensitive=scope.case_sensitive):
            continue
        low = "/" + path.replace("\\", "/").lstrip("/").lower()
        if not path_glob and any(seg in low for seg in ("/tests/", "/test/", "/test_", "_test.")):
            continue
        start_line = int(payload.get("start_line") or 0)
        end_line = int(payload.get("end_line") or 0)
        label = str(payload.get("label") or "")
        proj = str(payload.get("project") or "")
        pnorm = path if scope.case_sensitive else path.casefold()
        if not claims.admit((pnorm, start_line, end_line, label), proj):
            continue
        code = str(payload.get("code") or "").strip()
        if len(code) < 80:
            continue
        snippets.append((len(code), f"{path} ({label}): {code[:500]}"))
    snippets.sort(key=lambda item: -item[0])
    return "\n".join(text for _sz, text in snippets[:6])


def _enrich_review_papers(session_factory: Callable[[], Any], paper_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    ids = list(dict.fromkeys(str(p) for p in paper_ids if p))
    if not ids:
        return {}
    out: dict[str, dict[str, Any]] = {}
    with session_factory() as session:
        for start in range(0, len(ids), 400):
            batch = ids[start:start + 400]
            rows = session.query(Paper.paper_id, Paper.title, Paper.venue, Paper.year).filter(
                Paper.paper_id.in_(batch)
            ).all()
            for pid, title, venue, year in rows:
                out[pid] = {"title": title or "", "venue": venue or "", "year": year}
    return out


class _ReviewCountUnavailable(RuntimeError):
    """Sentinel so StaleWhileRevalidateCache does not cache transient None failures."""


def _cached_review_count(corpus_store: CorpusStore) -> int | None:
    if isinstance(corpus_store, CorpusStore):
        cache_key = f"{_REVIEW_COUNT_CACHE_KEY}:{corpus_store.collection_name}"
    else:
        cache_key = f"{_REVIEW_COUNT_CACHE_KEY}:obj:{id(corpus_store)}"

    def _compute() -> int:
        val = corpus_store.review_point_count()
        if val is None:
            raise _ReviewCountUnavailable()
        return int(val)

    try:
        return stats_cache.get(cache_key, _compute, ttl=_REVIEW_COUNT_TTL_S)
    except _ReviewCountUnavailable:
        return None
    except Exception:  # noqa: BLE001
        return None


def check_review_pitfalls(
    *,
    owner_user_id: str,
    query: str | None = None,
    project: str | None = None,
    path_glob: str | None = None,
    venue: str | None = None,
    year: int | list[int] | None = None,
    top_k: int = 10,
    rerank: bool = True,
    corpus_store_getter: Callable[[], CorpusStore] = build_search_store,
    embed_dual_fn: Callable[[str], tuple[list[float], dict[str, float] | None]] | None = None,
    reranker_getter: Callable[[], Any] | None = None,
    session_factory: Callable[[], Any] = get_db_session,
    scope_opener: Callable[..., Any] = open_guarded_code_scope,
) -> ReviewPitfallsResult:
    """Retrieve relevant OpenReview critique examples with deterministic facet tags."""
    if not (query and query.strip()) and not project:
        raise ValueError("at least one of query or project must be provided")
    if not 1 <= top_k <= 30:
        raise ValueError("top_k must be between 1 and 30")

    query_parts: list[str] = []
    if query and query.strip():
        query_parts.append(query.strip())

    if project:
        scope = scope_opener(owner_user_id, project, allow_ancestor=True)
        if not scope.allowed:
            return ReviewPitfallsResult(
                query_used=(query or "").strip(),
                scope_snapshot_state=scope.decision.scope_snapshot_state,
                active_index_job_id=scope.decision.active_job_id,
                recovery_required=scope.decision.recovery_required,
                notice="Code scope is temporarily withheld while indexing or awaiting recovery.",
            )
        proj_summary = _extract_project_summary_query(scope, path_glob=path_glob)
        scope.guard.finish()
        if proj_summary:
            query_parts.append(proj_summary)

    final_query = _clip_to_budget("\n".join(query_parts))
    if not final_query:
        return ReviewPitfallsResult(
            query_used="",
            notice="No query text could be constructed from the request or code scope.",
        )

    corpus_store = corpus_store_getter()
    total_reviews = _cached_review_count(corpus_store)

    filter_dict: dict[str, Any] = {"source_type": "review"}
    if venue and venue.strip():
        filter_dict["venue"] = venue.strip()
    norm_year = normalize_year_filter(year)
    if norm_year is not None:
        filter_dict["year"] = norm_year

    embedder = embed_dual_fn or _default_embed_dual
    dense_vec, sparse_vec = embedder(final_query)

    pool_k = min(max(top_k * 4, 20), 50)
    rerank_applied = False
    scored_rows: list[tuple[float, dict[str, Any]]] = []

    if rerank:
        used_hybrid = bool(sparse_vec and corpus_store.supports_sparse)
        if used_hybrid:
            candidates = corpus_store.hybrid_search(
                dense_vector=dense_vec,
                sparse_vector=sparse_dict_to_qdrant(sparse_vec),
                top_k=pool_k,
                prefetch_limit=max(pool_k * 2, 40),
                filter_dict=filter_dict,
            )
        else:
            candidates = corpus_store.search(dense_vec, top_k=pool_k, filter_dict=filter_dict)

        reranker_ok = False
        if candidates:
            try:
                rr = reranker_getter() if reranker_getter is not None else None
                if rr is None:
                    from core.retrieval.reranker import get_shared_reranker
                    rr = get_shared_reranker()
                rr_scores = rr.score_pairs(final_query, [str(c.get("content") or "") for c in candidates])
                finite_scores = [float(s) for s in rr_scores]
                if len(finite_scores) == len(candidates) and all(math.isfinite(s) for s in finite_scores):
                    scored_rows = [
                        (s, row) for s, row in zip(finite_scores, candidates)
                        if s >= RERANK_FLOOR
                    ]
                    rerank_applied = True
                    reranker_ok = True
            except Exception as exc:  # noqa: BLE001 - fall back to dense cosine cleanly
                logger.warning("review_pitfalls rerank failed (%s); falling back to dense", type(exc).__name__)

        if candidates and not reranker_ok:
            dense_rows = (
                corpus_store.search(dense_vec, top_k=pool_k, filter_dict=filter_dict)
                if used_hybrid else candidates
            )
            scored_rows = [
                (float(r.get("score") or 0.0), r) for r in dense_rows
                if float(r.get("score") or 0.0) >= DENSE_FLOOR
            ]
    else:
        dense_rows = corpus_store.search(dense_vec, top_k=pool_k, filter_dict=filter_dict)
        scored_rows = [
            (float(r.get("score") or 0.0), r) for r in dense_rows
            if float(r.get("score") or 0.0) >= DENSE_FLOOR
        ]

    # Deduplicate by paper_id (keeping best-scoring critique chunk per paper)
    scored_rows.sort(key=lambda item: item[0], reverse=True)
    deduped: list[tuple[float, dict[str, Any]]] = []
    seen_papers: set[str] = set()
    for score, row in scored_rows:
        meta = row.get("metadata") or {}
        pid = str(meta.get("paper_id") or row.get("id") or "")
        if pid in seen_papers:
            continue
        seen_papers.add(pid)
        deduped.append((score, row))
        if len(deduped) >= top_k:
            break

    paper_meta = _enrich_review_papers(
        session_factory,
        [str((r.get("metadata") or {}).get("paper_id") or "") for _s, r in deduped],
    )

    reviews_out: list[dict[str, Any]] = []
    venues_seen: list[str] = []
    for score, row in deduped:
        meta = row.get("metadata") or {}
        pid = str(meta.get("paper_id") or "")
        pm = paper_meta.get(pid) or {}
        v_name = str(meta.get("venue") or pm.get("venue") or "")
        if v_name and v_name not in venues_seen:
            venues_seen.append(v_name)
        content = str(row.get("content") or "")
        reviews_out.append({
            "paper_id": pid,
            "title": pm.get("title") or str(meta.get("title") or pid),
            "venue": v_name,
            "year": meta.get("year") if meta.get("year") is not None else pm.get("year"),
            "score": round(float(score), 4),
            "score_type": "rerank" if rerank_applied else "dense_cosine",
            "categories": _tag_critique_facets(content),
            "excerpt": content[:700],
        })

    count_label = f"{total_reviews:,}" if total_reviews is not None else "an unknown number of"
    coverage_note = (
        f"Searched {count_label} indexed OpenReview critique chunks (qualitative examples, "
        "not a statistically representative survey across all venues)."
    )
    if len(reviews_out) < 3:
        coverage_note += (
            " Few high-relevance matches cleared the relevance floor; this topic may have "
            "limited OpenReview review coverage in the current index."
        )

    return ReviewPitfallsResult(
        query_used=final_query[:400],
        reviews=reviews_out,
        rerank_applied=rerank_applied,
        total_review_chunks=total_reviews,
        matched_venues=venues_seen,
        coverage_note=coverage_note,
    )
