"""Module 4B: Map a private code repo/file/snippet to the closest papers & arXiv preprints.

Key design guardrails:
  - Uses pure-Python ``core/code_kb/snippet_chunker.py`` for raw ``code`` inputs (never
    in-process native tree-sitter, obeying AGENTS.md §2.4) and caps raw code at 64,000 chars.
  - For ``project`` inputs, reuses ALREADY-STORED BGE-M3 dense vectors from ``code_chunks``
    via ``open_guarded_code_scope`` (honoring ``path_prefix``, ``path_glob``, ``_SpanClaims``,
    and ``scope.guard.finish()`` BEFORE touching paper collections).
  - Always sets ``"source_type": "paper"`` on ``CorpusStore`` ``filter_dict`` (NEVER
    ``query_filter=``) so ``upload``, ``webpage``, and ``review`` points never leak into
    matches under either ``mixed`` or ``split`` layout.
  - Bounded outer concurrency (``max_workers=2``) over ``CorpusStore.search`` (dense
    cosine scale -> clean ``sim_threshold=0.42``), aggregated per paper via
    ``app/services/match_doc/aggregator.py::aggregate_matches`` and SQL-enriched.
"""
from __future__ import annotations

import inspect
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence

import numpy as np

from app.models.schemas import PREPRINT_TIER, SearchResult
from app.services.code_kb.duplicates import _SpanClaims
from app.services.code_kb.scope_access import open_guarded_code_scope
from app.services.match_doc.aggregator import aggregate_matches
from app.services.search_grouping import normalize_year_filter
from core.code_kb.duplicate_rollup import DEFAULT_EXCLUDE_GLOBS, is_excluded
from core.code_kb.snippet_chunker import MAX_SNIPPET_CHARS, chunk_code_snippet
from core.db.database import get_db_session
from core.db.models import Paper
from core.storage.corpus_store import CorpusStore, build_search_store

logger = logging.getLogger("research_radar.code_to_papers")

DEFAULT_SIM_THRESHOLD = 0.42
MAX_CODE_CHUNKS_CAP = 24
_DEFAULT_PER_CHUNK_K = 20
_MAX_CONCURRENT_QDRANT = 2
_MIN_CHUNK_CHARS = 100
# Multi-chunk aggregation over 16 chunks × 2 collections (`papers` + `arxiv`) has natural
# cross-chunk voting redundancy. On .88 (2027-01-01 A/B on dlm_fact & qdrant_store.py),
# lowering per-chunk rescore pool from 400 to 160 (oversampling 8.0 vs 20.0 at limit=20)
# cut wall-clock latency 2.2-2.7x (32.0s->12.0s, 25.0s->11.4s) while preserving 5/5 Top-5
# and 9/10 Top-10 overlap (primary search_papers/search_arxiv stay at pool=400).
_CODE_TO_PAPERS_MIN_RESCORE_POOL = 160


@dataclass(frozen=True)
class _CodeQueryChunk:
    idx: int
    location: str
    label: str
    snippet: str
    vector: list[float]


@dataclass
class CodeToPapersResult:
    input_mode: str  # "project" | "code"
    papers: list[dict[str, Any]] = field(default_factory=list)
    query_chunks_used: int = 0
    scope_snapshot_state: str = "completed"
    active_index_job_id: str | None = None
    recovery_required: bool = False
    notice: str | None = None
    resolved_scope: str | None = None
    resolved_path_prefix: str | None = None


def _default_embed_dense(texts: Sequence[str]) -> list[list[float]]:
    from core.indexing.embedders import embed_texts
    return [v.tolist() for v in embed_texts(list(texts), priority="interactive").dense]


def _extract_dense_list(raw: Any) -> list[float] | None:
    vec = raw.get("dense") if isinstance(raw, dict) else raw
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    return arr.tolist()


def _to_search_results(raw_rows: Sequence[dict[str, Any]]) -> list[SearchResult]:
    out: list[SearchResult] = []
    for row in raw_rows:
        meta = dict(row.get("metadata") or {})
        out.append(SearchResult(
            chunk_id=str(row.get("id") or ""),
            doc_id=str(meta.get("doc_id") or ""),
            content=str(row.get("content") or ""),
            score=float(row.get("score") or 0.0),
            doc_title=str(meta.get("title") or ""),
            source="dense",
            metadata=meta,
        ))
    return out


def _enrich_paper_meta(session_factory: Callable[[], Any], paper_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    ids = list(dict.fromkeys(str(p) for p in paper_ids if p))
    if not ids:
        return {}
    out: dict[str, dict[str, Any]] = {}
    with session_factory() as session:
        for start in range(0, len(ids), 400):
            batch = ids[start:start + 400]
            rows = session.query(
                Paper.paper_id, Paper.title, Paper.venue, Paper.year, Paper.arxiv_id, Paper.withdrawn,
            ).filter(Paper.paper_id.in_(batch)).all()
            for pid, title, venue, year, arxiv_id, withdrawn in rows:
                out[pid] = {
                    "title": title or "",
                    "venue": venue or "",
                    "year": year,
                    "arxiv_id": arxiv_id,
                    "withdrawn": bool(withdrawn),
                }
    return out


def _build_corpus_filter(
    *,
    include_papers: bool,
    include_arxiv: bool,
    venue: str | None,
    year: int | list[int] | None,
) -> dict[str, Any]:
    if not include_papers and not include_arxiv:
        raise ValueError("at least one of include_papers or include_arxiv must be True")
    fdict: dict[str, Any] = {
        "source_type": "paper",
        "__exclude__": {"withdrawn": True},
    }
    if include_papers and not include_arxiv:
        fdict["__exclude__"]["venue_tier"] = [PREPRINT_TIER]
    elif include_arxiv and not include_papers:
        fdict["venue_tier"] = PREPRINT_TIER
    if venue and venue.strip():
        fdict["venue"] = venue.strip()
    norm_year = normalize_year_filter(year)
    if norm_year is not None:
        fdict["year"] = norm_year
    return fdict


def _sample_project_chunks(
    scope: Any,
    *,
    path_glob: str | None,
    max_code_chunks: int,
) -> list[_CodeQueryChunk]:
    vs = scope.service.vector_store
    store = vs.store
    with_vectors: Any = ["dense"] if store.supports_sparse else True
    base_filter: dict[str, Any] = {
        "owner_user_id": scope.owner_user_id,
        "project": scope.aliases[0] if len(scope.aliases) == 1 else list(scope.aliases),
    }

    path_groups: list[list[str] | None]
    if path_glob or scope.path_prefix:
        matched, _total = vs.matching_paths(
            owner_user_id=scope.owner_user_id,
            project=list(scope.aliases),
            pattern=path_glob,
            case_sensitive=scope.case_sensitive,
            path_prefix=scope.path_prefix,
        )
        filtered = [
            p for p in matched
            if not is_excluded(p, DEFAULT_EXCLUDE_GLOBS, case_sensitive=scope.case_sensitive)
        ]
        if not filtered:
            return []
        path_groups = [filtered[i:i + 200] for i in range(0, min(len(filtered), 1000), 200)]
    else:
        path_groups = [None]

    claims = _SpanClaims()
    candidates: list[tuple[int, str, int, int, str, str, list[float]]] = []
    scan_cap = max(max_code_chunks * 12, 256)
    scanned = 0
    for group in path_groups:
        if scanned >= scan_cap:
            break
        qf = store._build_filter({**base_filter, **({"path": group} if group is not None else {})})
        offset: Any = None
        while scanned < scan_cap:
            with scope.guard.batch():
                rows, offset = store.client.scroll(
                    vs.collection_name,
                    scroll_filter=qf,
                    limit=128,
                    offset=offset,
                    with_payload=["path", "start_line", "end_line", "label", "project", "code"],
                    with_vectors=with_vectors,
                )
            for row in rows:
                scanned += 1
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
                code = str(payload.get("code") or "")
                if len(code.strip()) < _MIN_CHUNK_CHARS:
                    continue
                vec = _extract_dense_list(row.vector)
                if vec is None:
                    continue
                # Prefer docstring/comment-rich and substantial algorithmic chunks.
                richness = len(code) + (300 if ('"""' in code or "'''" in code or "//" in code) else 0)
                candidates.append((richness, path, start_line, end_line, label, code, vec))
            if offset is None:
                break

    if not candidates:
        return []
    # Round-robin across files sorted by richness so one giant file doesn't monopolize queries.
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    by_file: dict[str, list[tuple[int, str, int, int, str, str, list[float]]]] = {}
    for item in candidates:
        by_file.setdefault(item[1], []).append(item)

    chosen: list[_CodeQueryChunk] = []
    file_order = list(by_file.keys())
    round_idx = 0
    while len(chosen) < max_code_chunks:
        progressed = False
        for fpath in file_order:
            bucket = by_file[fpath]
            if round_idx < len(bucket):
                _r, path, s_ln, e_ln, label, code, vec = bucket[round_idx]
                chosen.append(_CodeQueryChunk(
                    idx=len(chosen),
                    location=f"{path}:{s_ln}-{e_ln}",
                    label=label,
                    snippet=" ".join(code.split())[:180],
                    vector=vec,
                ))
                progressed = True
                if len(chosen) >= max_code_chunks:
                    break
        if not progressed:
            break
        round_idx += 1
    return chosen


def match_code_to_papers(
    *,
    owner_user_id: str,
    project: str | None = None,
    path_glob: str | None = None,
    code: str | None = None,
    language: str | None = None,
    include_papers: bool = True,
    include_arxiv: bool = True,
    venue: str | None = None,
    year: int | list[int] | None = None,
    top_k: int = 10,
    max_code_chunks: int = 16,
    per_chunk_k: int = _DEFAULT_PER_CHUNK_K,
    sim_threshold: float = DEFAULT_SIM_THRESHOLD,
    agg: Literal["coverage", "maxsim"] = "coverage",
    corpus_store_getter: Callable[[], CorpusStore] = build_search_store,
    embed_fn: Callable[[Sequence[str]], list[list[float]]] | None = None,
    session_factory: Callable[[], Any] = get_db_session,
    scope_opener: Callable[..., Any] = open_guarded_code_scope,
) -> CodeToPapersResult:
    """Map an indexed code repo/path_glob OR raw code snippet to closest research papers."""
    if bool(project) == bool(code):
        raise ValueError("pass exactly one of project or code (not both, not neither)")
    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50")
    if agg not in ("coverage", "maxsim"):
        raise ValueError(f"agg must be 'coverage' or 'maxsim', got {agg!r}")
    capped_chunks = max(1, min(int(max_code_chunks), MAX_CODE_CHUNKS_CAP))
    capped_per_chunk_k = max(5, min(int(per_chunk_k), 50))
    if not 0.0 <= sim_threshold <= 1.0:
        raise ValueError("sim_threshold must be within [0, 1]")

    corpus_filter = _build_corpus_filter(
        include_papers=include_papers,
        include_arxiv=include_arxiv,
        venue=venue,
        year=year,
    )

    resolved_scope: str | None = None
    resolved_prefix: str | None = None
    if project:
        scope = scope_opener(owner_user_id, project, allow_ancestor=True)
        if scope.resolved_ancestor:
            resolved_scope = scope.project
            resolved_prefix = scope.path_prefix
        if not scope.allowed:
            return CodeToPapersResult(
                input_mode="project",
                scope_snapshot_state=scope.decision.scope_snapshot_state,
                active_index_job_id=scope.decision.active_job_id,
                recovery_required=scope.decision.recovery_required,
                resolved_scope=resolved_scope,
                resolved_path_prefix=resolved_prefix,
                notice=(
                    "Code scope is temporarily withheld while indexing or awaiting recovery; "
                    "retry once the scope completes."
                ),
            )
        query_chunks = _sample_project_chunks(
            scope, path_glob=path_glob, max_code_chunks=capped_chunks,
        )
        # Validate private scope consistency right after scroll (never inside finally).
        scope.guard.finish()
        input_mode = "project"
    else:
        assert code is not None
        if len(code) > MAX_SNIPPET_CHARS:
            raise ValueError(f"code exceeds maximum length of {MAX_SNIPPET_CHARS:,} characters")
        snippets = chunk_code_snippet(code, language=language, max_chunks=capped_chunks)
        emb = embed_fn or _default_embed_dense
        vectors = emb([sc.content for sc in snippets])
        query_chunks = [
            _CodeQueryChunk(
                idx=i,
                location=f"snippet:{sc.start_line}-{sc.end_line}",
                label=sc.label,
                snippet=" ".join(sc.code.split())[:180],
                vector=vec,
            )
            for i, (sc, vec) in enumerate(zip(snippets, vectors))
        ]
        input_mode = "code"

    if not query_chunks:
        return CodeToPapersResult(
            input_mode=input_mode,
            query_chunks_used=0,
            resolved_scope=resolved_scope,
            resolved_path_prefix=resolved_prefix,
            notice="No eligible non-boilerplate code chunks matched the selection.",
        )

    corpus_store = corpus_store_getter()
    _search_params = inspect.signature(corpus_store.search).parameters
    _supports_pool = (
        "min_rescore_pool" in _search_params
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in _search_params.values())
    )

    def _query_one(qc: _CodeQueryChunk) -> list[SearchResult]:
        extra = {"min_rescore_pool": _CODE_TO_PAPERS_MIN_RESCORE_POOL} if _supports_pool else {}
        raw = corpus_store.search(
            qc.vector, top_k=capped_per_chunk_k, filter_dict=corpus_filter, **extra,
        )
        return _to_search_results(raw)

    with ThreadPoolExecutor(max_workers=_MAX_CONCURRENT_QDRANT, thread_name_prefix="code2paper") as pool:
        per_chunk_results = list(pool.map(_query_one, query_chunks))

    aggregated = aggregate_matches(
        per_chunk_results,
        agg=agg,
        sim_threshold=sim_threshold,
        max_papers=top_k,
    )
    meta_map = _enrich_paper_meta(session_factory, [p.paper_id for p in aggregated])

    papers_out: list[dict[str, Any]] = []
    for p in aggregated:
        m = meta_map.get(p.paper_id) or {}
        if m.get("withdrawn"):
            continue
        evidence = []
        for span in p.matched[:3]:
            qc = query_chunks[span.query_chunk_idx] if span.query_chunk_idx < len(query_chunks) else None
            evidence.append({
                "code_location": qc.location if qc else "",
                "code_label": qc.label if qc else "",
                "sim": round(float(span.sim), 4),
                "paper_excerpt": span.paper_chunk[:240],
            })
        papers_out.append({
            "paper_id": p.paper_id,
            "doc_id": p.doc_id,
            "title": p.title or m.get("title") or p.paper_id,
            "venue": p.venue or m.get("venue") or "",
            "year": p.year if p.year is not None else m.get("year"),
            "arxiv_id": m.get("arxiv_id"),
            "score": round(float(p.score), 4),
            "coverage": int(p.coverage),
            "matched": evidence,
        })

    return CodeToPapersResult(
        input_mode=input_mode,
        papers=papers_out,
        query_chunks_used=len(query_chunks),
        resolved_scope=resolved_scope,
        resolved_path_prefix=resolved_prefix,
    )
