"""Module 5: Cross-Private Reuse (5A) & Public Code Industrial Reference (5B).

5A — Cross-Private Repo Reuse (``scan_cross_private_reuse``):
  - On-demand only (never burdens background ``CodeAnalysisScheduler``).
  - Pure-SQL clone/worktree/backup filter: computes ``content_hash`` Jaccard overlap
    via a single ``json_each`` SQL query against ``index_catalog``, ignoring NULL and
    empty-file SHA-256 (``e3b0c442...``), excluding any sibling project with
    ``jaccard >= 0.30`` (plus all ``scopes_share_files`` scopes and decision-10
    ``incomplete_scope_projects``). Fails closed when catalog visibility is unavailable.
  - Queries ``code_chunks`` via ``query=ref.point_id`` (0 vector transfer,
    ``_PRIVATE_QUERY_BATCH = 8``, NO ``limit=`` to ``_dense_search_params()``), separates
    ``exact_copies`` (SQL exact hash + ``>= 0.995``) from ``similar_implementations``.

5B — Public Code Industrial Reference (``find_oss_reference``):
  - Route/caller MUST enforce ``resolve_admin`` (fail-closed 403, even for ``sources="all"``).
  - Resolves active ``(source_id, revision)`` pairs via ``PublicCodeRepository.resolve_search_scope``
    (short-circuiting cleanly when empty, never calling ``build_scope_pair_filter(())``).
  - Reuses ``PublicCodeVectorStore.search(mode="dense")`` in a bounded
    ``ThreadPoolExecutor(max_workers=2)`` over ``<= 24`` query vectors (NEVER 32-way
    ``query_batch_points`` over an 88-branch filter!).
  - Supports ``project`` mode (reusing stored ``code_chunks`` dense vectors via
    ``open_guarded_code_scope`` + ``guard.finish()`` before public queries) OR raw
    ``code`` mode (pure-Python ``snippet_chunker.py`` + BGE-M3 dense embed).
  - Separates ``vendored_or_fork_copies`` (``>= 0.995``) from ``reference_implementations``.
"""
from __future__ import annotations

import inspect
import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from qdrant_client.http import models as qmodels
from sqlalchemy import func, select

from app.services.code_kb.duplicates import (
    DEFAULT_THRESHOLD,
    ScopeChangedDuringScan,
    _SpanClaims,
)
from app.services.code_kb.scope_access import (
    incomplete_scope_projects,
    open_guarded_code_scope,
    scope_aliases,
)
from app.services.index_catalog.service import get_index_catalog_service
from app.services.code_kb.jobs import get_existing_code_index_queue
from app.services.public_code import get_public_code_search_service
from app.services.scope_paths import canonicalize_scope_path, is_windows_scope, scopes_share_files
from core.code_kb.duplicate_rollup import DEFAULT_EXCLUDE_GLOBS, is_excluded
from core.code_kb.snippet_chunker import MAX_SNIPPET_CHARS, chunk_code_snippet
from core.code_kb.symbols import normalize_language
from core.db.database import get_db_session
from core.db.models import IndexCatalog

logger = logging.getLogger("code_kb.reuse")

EMPTY_FILE_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
CLONE_JACCARD_THRESHOLD = 0.30
EXACT_COPY_THRESHOLD = 0.995
PRIVATE_REUSE_DEFAULT_MAX_CHUNKS = 32
PRIVATE_REUSE_MAX_CHUNKS_CAP = 128
_PRIVATE_QUERY_BATCH = 8
_PRIVATE_SCROLL_PAGE = 500
_PRIVATE_QDRANT_TIMEOUT_S = 60
_OSS_MAX_CHUNKS_CAP = 24
_OSS_MAX_CONCURRENT = 2
# On .88 (2027-01-01 A/B on qdrant_store.py & dlm_fact against 5.15M public_code_chunks_turbo8),
# lowering per-chunk rescore pool from 400 to 100 (oversampling 10.0 vs 40.0 at limit=10)
# cut latency 3.3-13x (40.1s->12.0s, 64.9s->4.9s) with 10/10 and 3/3 exact Top-K overlap
# (search_code(sources="public") keeps the deployment default pool=400).
_OSS_MIN_RESCORE_POOL = 100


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


def _canonical_safe(project: str) -> str:
    try:
        return canonicalize_scope_path(project) or project
    except ValueError:
        return project


# ---------------------------------------------------------------------------
# Module 5A: Cross-Private Repo Reuse
# ---------------------------------------------------------------------------

@dataclass
class CrossPrivateReuseResult:
    exact_copies: list[dict[str, Any]] = field(default_factory=list)
    similar_implementations: list[dict[str, Any]] = field(default_factory=list)
    excluded_clone_scopes: list[str] = field(default_factory=list)
    excluded_incomplete_scopes: list[str] = field(default_factory=list)
    scanned_chunks: int = 0
    truncated: bool = False
    scope_snapshot_state: str = "completed"
    active_index_job_id: str | None = None
    recovery_required: bool = False
    notice: str | None = None


def _detect_clone_and_related_projects_sql(
    session_factory: Callable[[], Any],
    *,
    owner_user_id: str,
    source_project: str,
    source_aliases: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Pure-SQL lookup returning ``(related_raw_projects, clone_canonical_projects)`` plus
    all raw spellings of detected clone/worktree/backup repos (Jaccard >= 0.30)."""
    alias_set = set(source_aliases) | {source_project}
    with session_factory() as session:
        all_owner_projects = [
            row[0] for row in session.query(IndexCatalog.project).filter(
                IndexCatalog.owner_user_id == owner_user_id,
                IndexCatalog.kind == "code",
                IndexCatalog.deleted_at.is_(None),
            ).distinct().all()
            if row[0]
        ]
        related_raw = [
            p for p in all_owner_projects
            if p in alias_set or scopes_share_files(source_project, p)
        ]
        related_set = set(related_raw)

        src_hashes = {
            h for (h,) in session.query(IndexCatalog.content_hash).filter(
                IndexCatalog.owner_user_id == owner_user_id,
                IndexCatalog.kind == "code",
                IndexCatalog.project.in_(list(alias_set)),
                IndexCatalog.deleted_at.is_(None),
                IndexCatalog.content_hash.isnot(None),
                IndexCatalog.content_hash != "",
                IndexCatalog.content_hash != EMPTY_FILE_SHA256,
            ).distinct().all()
            if h
        }
        if not src_hashes:
            return related_raw, []

        # Single json_each query: count shared non-empty content_hashes per other project.
        hash_tbl = func.json_each(json.dumps(sorted(src_hashes))).table_valued("value")
        shared_rows = session.query(
            IndexCatalog.project,
            func.count(func.distinct(IndexCatalog.content_hash)),
        ).filter(
            IndexCatalog.owner_user_id == owner_user_id,
            IndexCatalog.kind == "code",
            IndexCatalog.deleted_at.is_(None),
            IndexCatalog.content_hash.in_(select(hash_tbl.c.value)),
        ).group_by(IndexCatalog.project).all()

        # Group shared counts & raw spellings by canonical project.
        canon_to_raws: dict[str, set[str]] = {}
        for p in all_owner_projects:
            canon_to_raws.setdefault(_canonical_safe(p), set()).add(p)

        cand_canons: dict[str, int] = {}
        for proj, shared_n in shared_rows:
            if proj in related_set:
                continue
            c = _canonical_safe(proj)
            cand_canons[c] = max(cand_canons.get(c, 0), int(shared_n or 0))

        if not cand_canons:
            return related_raw, []

        min_shared = 2 if len(src_hashes) <= 5 else 3
        eligible_canons = [c for c, n in cand_canons.items() if n >= min_shared]
        if not eligible_canons:
            return related_raw, []

        eligible_raws = [p for c in eligible_canons for p in canon_to_raws.get(c, ())]
        total_rows = session.query(
            IndexCatalog.project,
            func.count(func.distinct(IndexCatalog.content_hash)),
        ).filter(
            IndexCatalog.owner_user_id == owner_user_id,
            IndexCatalog.kind == "code",
            IndexCatalog.deleted_at.is_(None),
            IndexCatalog.project.in_(eligible_raws),
            IndexCatalog.content_hash.isnot(None),
            IndexCatalog.content_hash != "",
            IndexCatalog.content_hash != EMPTY_FILE_SHA256,
        ).group_by(IndexCatalog.project).all()

        canon_totals: dict[str, int] = {}
        for proj, tot in total_rows:
            c = _canonical_safe(proj)
            canon_totals[c] = max(canon_totals.get(c, 0), int(tot or 0))

    clone_canons: list[str] = []
    clone_raws: list[str] = []
    src_n = len(src_hashes)
    for c in eligible_canons:
        shared = cand_canons[c]
        other_n = canon_totals.get(c, shared)
        union_n = max(1, src_n + other_n - shared)
        if (shared / union_n) >= CLONE_JACCARD_THRESHOLD:
            clone_canons.append(c)
            clone_raws.extend(sorted(canon_to_raws.get(c, ())))

    return list(dict.fromkeys([*related_raw, *clone_raws])), sorted(clone_canons)


def _find_exact_hash_reuse_sql(
    session_factory: Callable[[], Any],
    *,
    owner_user_id: str,
    source_project: str,
    source_aliases: Sequence[str],
    excluded_raw_projects: Sequence[str],
    path_glob: str | None,
    path_prefix: str | None,
    case_sensitive: bool,
    exclude_globs: Sequence[str],
) -> tuple[list[dict[str, Any]], set[tuple[str, str, str]]]:
    """0-Qdrant exact-file reuse across ALL non-clone, non-incomplete private repos via
    ``IndexCatalog.content_hash``.

    Returns ``(all_exact_copy_entries, all_exact_pair_keys)`` (unsliced so callers can
    deduplicate against Qdrant semantic matches before slicing ``[:max_pairs]``).
    Strips ``path_prefix + "/"`` before applying ``path_glob``, matching
    ``IndexCatalogRepository.matching_code_paths``.
    """
    from app.services.scope_paths import normalize_relative_path as _norm_rel
    from app.services.scope_paths import path_matches as _path_matches

    norm_glob = _norm_rel(path_glob) if path_glob else None
    pref_norm = path_prefix.strip("/") if path_prefix else None
    pref_cmp = (pref_norm if case_sensitive else pref_norm.casefold()) if pref_norm else None

    excluded_set = set(excluded_raw_projects) | set(source_aliases) | {source_project}
    with session_factory() as session:
        src_rows = session.query(
            IndexCatalog.rel_path, IndexCatalog.content_hash, IndexCatalog.chunk_count,
        ).filter(
            IndexCatalog.owner_user_id == owner_user_id,
            IndexCatalog.kind == "code",
            IndexCatalog.project.in_(list(dict.fromkeys([source_project, *source_aliases]))),
            IndexCatalog.deleted_at.is_(None),
            IndexCatalog.chunk_count > 0,
            IndexCatalog.content_hash.isnot(None),
            IndexCatalog.content_hash != "",
            IndexCatalog.content_hash != EMPTY_FILE_SHA256,
        ).all()

        hash_to_src: dict[str, list[tuple[str, int]]] = {}
        seen_src_keys: set[tuple[str, str]] = set()
        for rel_path, chash, ccount in src_rows:
            if not rel_path or not chash:
                continue
            if is_excluded(rel_path, exclude_globs, case_sensitive=case_sensitive):
                continue
            sub_rel = rel_path
            if pref_cmp is not None:
                cmp_p = rel_path if case_sensitive else rel_path.casefold()
                if cmp_p == pref_cmp:
                    sub_rel = ""
                elif cmp_p.startswith(pref_cmp + "/"):
                    sub_rel = rel_path[len(pref_cmp) + 1:]
                else:
                    continue
            if norm_glob:
                if not sub_rel or not _path_matches(sub_rel, norm_glob, case_sensitive=case_sensitive):
                    continue
            pnorm = rel_path if case_sensitive else rel_path.casefold()
            if (pnorm, chash) in seen_src_keys:
                continue
            seen_src_keys.add((pnorm, chash))
            hash_to_src.setdefault(chash, []).append((rel_path, int(ccount)))

        if not hash_to_src:
            return [], set()

        hash_tbl = func.json_each(json.dumps(sorted(hash_to_src))).table_valued("value")
        other_rows = session.query(
            IndexCatalog.project, IndexCatalog.rel_path, IndexCatalog.content_hash, IndexCatalog.chunk_count,
        ).filter(
            IndexCatalog.owner_user_id == owner_user_id,
            IndexCatalog.kind == "code",
            IndexCatalog.deleted_at.is_(None),
            IndexCatalog.chunk_count > 0,
            IndexCatalog.content_hash.in_(select(hash_tbl.c.value)),
        ).all()

    seen_pairs: set[tuple[str, str, str]] = set()
    exact_entries: list[dict[str, Any]] = []
    for t_proj_raw, t_path, chash, t_chunks in other_rows:
        if not t_proj_raw or not t_path or t_proj_raw in excluded_set:
            continue
        if scopes_share_files(source_project, t_proj_raw):
            continue
        t_canon = _canonical_safe(t_proj_raw)
        t_cs = not is_windows_scope(t_canon)
        if is_excluded(t_path, exclude_globs, case_sensitive=t_cs):
            continue
        t_norm = t_path if t_cs else t_path.casefold()
        for s_path, s_chunks in hash_to_src.get(chash, ()):
            s_norm = s_path if case_sensitive else s_path.casefold()
            pkey = (s_norm, t_canon, t_norm)
            if pkey in seen_pairs:
                continue
            seen_pairs.add(pkey)
            shared = max(1, min(s_chunks, int(t_chunks)))
            exact_entries.append({
                "local_path": s_path,
                "other_project": t_canon,
                "other_path": t_path,
                "shared_chunks": shared,
                "max_score": 1.0,
                "mean_score": 1.0,
                "match_source": "exact_hash",
                "examples": [],
            })
    exact_entries.sort(key=lambda e: (-e["shared_chunks"], e["local_path"], e["other_project"]))
    return exact_entries, seen_pairs


def _stratify_private_refs(
    refs: list[tuple[Any, str, int, int, str]],
    *,
    cap: int,
    min_shared_chunks: int,
    case_sensitive: bool,
) -> tuple[list[tuple[Any, str, int, int, str]], bool]:
    """Select up to ``cap`` representative chunks across distinct source files.

    Pass 1 takes up to ``per_file = max(2, min_shared_chunks)`` longest chunks per file so
    ``min_shared_chunks`` remains reachable across many files; Pass 2 fills any remaining
    budget round-robin across leftover chunks so narrow single/few-file scans use the full
    requested ``cap``.
    """
    if len(refs) <= cap:
        return refs, False
    by_file: dict[str, list[tuple[Any, str, int, int, str]]] = {}
    for item in refs:
        pnorm = item[1] if case_sensitive else item[1].casefold()
        by_file.setdefault(pnorm, []).append(item)
    for items in by_file.values():
        items.sort(key=lambda r: (-(r[3] - r[2]), r[2]))
    per_file = max(2, int(min_shared_chunks))
    ordered_files = sorted(
        by_file.values(),
        key=lambda items: (-(min(len(items), per_file)), -(items[0][3] - items[0][2]), items[0][1]),
    )
    selected: list[tuple[Any, str, int, int, str]] = []
    cursors: list[int] = [0] * len(ordered_files)
    # Pass 1: take up to `per_file` chunks from each file.
    for idx, items in enumerate(ordered_files):
        if len(selected) >= cap:
            break
        take = min(per_file, len(items), cap - len(selected))
        selected.extend(items[:take])
        cursors[idx] = take
    # Pass 2: round-robin fill leftover chunks until `cap` is reached or exhausted.
    while len(selected) < cap:
        progressed = False
        for idx, items in enumerate(ordered_files):
            if len(selected) >= cap:
                break
            c = cursors[idx]
            if c < len(items):
                selected.append(items[c])
                cursors[idx] = c + 1
                progressed = True
        if not progressed:
            break
    return selected, True


def scan_cross_private_reuse(
    *,
    owner_user_id: str,
    project: str,
    path_glob: str | None = None,
    threshold: float = 0.90,
    min_shared_chunks: int = 2,
    max_pairs: int = 20,
    max_chunks: int = PRIVATE_REUSE_DEFAULT_MAX_CHUNKS,
    exclude_globs: Sequence[str] = DEFAULT_EXCLUDE_GLOBS,
    session_factory: Callable[[], Any] = get_db_session,
    scope_opener: Callable[..., Any] = open_guarded_code_scope,
    catalog_getter: Callable[[], Any] = get_index_catalog_service,
    queue_getter: Callable[[], Any] = get_existing_code_index_queue,
) -> CrossPrivateReuseResult:
    """Find files in ``project`` that duplicate files in OTHER private scopes of ``owner``.

    Combines 100%-coverage exact-hash reuse via SQLite ``IndexCatalog`` (<0.5s, 0 Qdrant RPCs)
    with bounded stratified Qdrant semantic NN queries (default ``max_chunks=32``, cap ``128``,
    batch size 8) so scans finish cleanly in seconds even against a 5M+ chunk collection.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0, 1]")
    if min_shared_chunks < 1:
        raise ValueError("min_shared_chunks must be >= 1")
    if max_pairs < 1 or max_pairs > 200:
        raise ValueError("max_pairs must be between 1 and 200")
    capped_chunks = max(1, min(int(max_chunks), PRIVATE_REUSE_MAX_CHUNKS_CAP))

    scope = scope_opener(owner_user_id, project, allow_ancestor=True)
    if not scope.allowed:
        return CrossPrivateReuseResult(
            scope_snapshot_state=scope.decision.scope_snapshot_state,
            active_index_job_id=scope.decision.active_job_id,
            recovery_required=scope.decision.recovery_required,
            notice="Code scope is temporarily withheld while indexing or awaiting recovery.",
        )

    # Decision-10: discover incomplete sibling scopes under the owner fence; fail closed on None.
    service = scope.service
    if hasattr(service, "scope_snapshot"):
        with service.scope_snapshot(owner_user_id=owner_user_id):
            inc = incomplete_scope_projects(
                owner_user_id=owner_user_id,
                queue=queue_getter(),
                catalog_getter=catalog_getter,
            )
    else:
        inc = incomplete_scope_projects(
            owner_user_id=owner_user_id,
            queue=queue_getter(),
            catalog_getter=catalog_getter,
        )
    if inc is None:
        return CrossPrivateReuseResult(
            scope_snapshot_state="unavailable",
            notice=(
                "Cross-project reuse scan withheld because Index Catalog visibility "
                "cannot be verified."
            ),
        )

    incomplete_raws: list[str] = []
    for raw_inc in inc:
        try:
            incomplete_raws.extend(
                scope_aliases(owner=owner_user_id, project=raw_inc, catalog_getter=catalog_getter)
            )
        except ValueError:
            incomplete_raws.append(raw_inc)

    related_and_clone_raws, clone_canons = _detect_clone_and_related_projects_sql(
        session_factory,
        owner_user_id=owner_user_id,
        source_project=scope.project,
        source_aliases=scope.aliases,
    )
    excluded_projects = list(dict.fromkeys([*scope.aliases, *related_and_clone_raws, *incomplete_raws]))

    # Step 1: 0-Qdrant exact-file hash reuse across 100% of files in <0.5s.
    sql_exact, seen_exact_keys = _find_exact_hash_reuse_sql(
        session_factory,
        owner_user_id=owner_user_id,
        source_project=scope.project,
        source_aliases=scope.aliases,
        excluded_raw_projects=excluded_projects,
        path_glob=path_glob,
        path_prefix=scope.path_prefix,
        case_sensitive=scope.case_sensitive,
        exclude_globs=exclude_globs,
    )

    vs = service.vector_store
    store = vs.store
    base_src_filter: dict[str, Any] = {
        "owner_user_id": owner_user_id,
        "project": scope.aliases[0] if len(scope.aliases) == 1 else list(scope.aliases),
    }

    path_groups: list[list[str] | None]
    if path_glob or scope.path_prefix:
        matched, _ = vs.matching_paths(
            owner_user_id=owner_user_id,
            project=list(scope.aliases),
            pattern=path_glob,
            case_sensitive=scope.case_sensitive,
            path_prefix=scope.path_prefix,
        )
        filtered = [
            p for p in matched
            if not is_excluded(p, exclude_globs, case_sensitive=scope.case_sensitive)
        ]
        if not filtered:
            scope.guard.finish()
            return CrossPrivateReuseResult(
                exact_copies=sql_exact[:max_pairs],
                excluded_clone_scopes=clone_canons,
                excluded_incomplete_scopes=sorted(set(inc)),
                notice=None if sql_exact else "No indexed files matched path_glob/prefix.",
            )
        path_groups = [filtered[i:i + 200] for i in range(0, len(filtered), 200)]
    else:
        path_groups = [None]

    # Scroll up to `scroll_cap` source chunk refs (payload-only, no vectors) then stratify to `capped_chunks`.
    claims = _SpanClaims()
    raw_refs: list[tuple[Any, str, int, int, str]] = []
    scroll_cap = max(capped_chunks * 8, 1000)
    scroll_truncated = False
    for group in path_groups:
        if scroll_truncated:
            break
        qf = store._build_filter({**base_src_filter, **({"path": group} if group is not None else {})})
        offset: Any = None
        while not scroll_truncated:
            with scope.guard.batch():
                rows, offset = store.client.scroll(
                    vs.collection_name,
                    scroll_filter=qf,
                    limit=_PRIVATE_SCROLL_PAGE,
                    offset=offset,
                    with_payload=["path", "start_line", "end_line", "label", "project"],
                    with_vectors=False,
                )
            for row in rows:
                payload = row.payload or {}
                path = str(payload.get("path") or "")
                if not path or is_excluded(path, exclude_globs, case_sensitive=scope.case_sensitive):
                    continue
                s_ln = int(payload.get("start_line") or 0)
                e_ln = int(payload.get("end_line") or 0)
                label = str(payload.get("label") or "")
                proj = str(payload.get("project") or "")
                pnorm = path if scope.case_sensitive else path.casefold()
                if not claims.admit((pnorm, s_ln, e_ln, label), proj):
                    continue
                if len(raw_refs) >= scroll_cap:
                    scroll_truncated = True
                    break
                raw_refs.append((row.id, path, s_ln, e_ln, label))
            if offset is None:
                break

    refs, strat_truncated = _stratify_private_refs(
        raw_refs,
        cap=capped_chunks,
        min_shared_chunks=min_shared_chunks,
        case_sensitive=scope.case_sensitive,
    )
    truncated = scroll_truncated or strat_truncated

    if not refs:
        scope.guard.finish()
        return CrossPrivateReuseResult(
            exact_copies=sql_exact[:max_pairs],
            excluded_clone_scopes=clone_canons,
            excluded_incomplete_scopes=sorted(set(inc)),
        )

    other_filter = store._build_filter({
        "owner_user_id": owner_user_id,
        "__exclude__": {"project": excluded_projects},
    })
    using = "dense" if store.supports_sparse else None
    # Pass NO `limit` to avoid MIN_RESCORE_POOL batch blowup (duplicates.py:225).
    search_params = store._dense_search_params()
    supports_batch_timeout = "timeout" in inspect.signature(store.client.query_batch_points).parameters

    # Rollup key: (src_path_norm, target_canonical_project, target_path_norm)
    # -> (display_local_path, display_other_path, {src_pid: best match}).
    # Keying by src_pid already prevents target Windows case-spelling double-counting.
    per_pair: dict[tuple[str, str, str], tuple[str, str, dict[Any, dict[str, Any]]]] = {}
    for start in range(0, len(refs), _PRIVATE_QUERY_BATCH):
        window = refs[start:start + _PRIVATE_QUERY_BATCH]
        requests = [
            qmodels.QueryRequest(
                query=pid,
                using=using,
                filter=other_filter,
                limit=6,
                score_threshold=threshold,
                with_payload=["path", "start_line", "end_line", "label", "project"],
                params=search_params,
            )
            for pid, _path, _s, _e, _lbl in window
        ]
        with scope.guard.batch():
            if supports_batch_timeout:
                responses = store.client.query_batch_points(
                    collection_name=vs.collection_name,
                    requests=requests,
                    timeout=_PRIVATE_QDRANT_TIMEOUT_S,
                )
            else:
                responses = store.client.query_batch_points(
                    collection_name=vs.collection_name,
                    requests=requests,
                )
        for (src_pid, src_path, src_s, src_e, src_lbl), resp in zip(window, responses):
            src_path_norm = src_path if scope.case_sensitive else src_path.casefold()
            for pt in resp.points:
                payload = pt.payload or {}
                t_proj_raw = str(payload.get("project") or "")
                t_path = str(payload.get("path") or "")
                if not t_proj_raw or not t_path:
                    continue
                if scopes_share_files(scope.project, t_proj_raw):
                    continue
                t_canon = _canonical_safe(t_proj_raw)
                t_case_sensitive = not is_windows_scope(t_canon)
                if is_excluded(t_path, exclude_globs, case_sensitive=t_case_sensitive):
                    continue
                t_path_norm = t_path if t_case_sensitive else t_path.casefold()
                t_s = int(payload.get("start_line") or 0)
                t_e = int(payload.get("end_line") or 0)
                t_lbl = str(payload.get("label") or "")
                score = float(pt.score or 0.0)
                pkey = (src_path_norm, t_canon, t_path_norm)
                entry_pair = per_pair.get(pkey)
                if entry_pair is None:
                    bucket: dict[Any, dict[str, Any]] = {}
                    per_pair[pkey] = (src_path, t_path, bucket)
                else:
                    bucket = entry_pair[2]
                prev = bucket.get(src_pid)
                if prev is None or score > prev["score"]:
                    bucket[src_pid] = {
                        "local_lines": f"{src_s}-{src_e}",
                        "local_label": src_lbl,
                        "other_lines": f"{t_s}-{t_e}",
                        "other_label": t_lbl,
                        "score": round(score, 4),
                    }
    scope.guard.finish()

    exact: list[dict[str, Any]] = list(sql_exact)
    similar: list[dict[str, Any]] = []
    for (src_norm, other_project, other_norm), (local_path, other_path, bucket) in per_pair.items():
        if (src_norm, other_project, other_norm) in seen_exact_keys:
            continue
        if len(bucket) < min_shared_chunks:
            continue
        examples = sorted(bucket.values(), key=lambda x: x["score"], reverse=True)
        max_score = examples[0]["score"]
        mean_score = round(sum(e["score"] for e in examples) / len(examples), 4)
        entry = {
            "local_path": local_path,
            "other_project": other_project,
            "other_path": other_path,
            "shared_chunks": len(bucket),
            "max_score": max_score,
            "mean_score": mean_score,
            "examples": examples[:3],
        }
        if max_score >= EXACT_COPY_THRESHOLD:
            exact.append(entry)
        else:
            similar.append(entry)

    exact.sort(key=lambda x: (-x["shared_chunks"], -x["max_score"], x["local_path"], x["other_project"], x["other_path"]))
    similar.sort(key=lambda x: (-x["shared_chunks"], -x["max_score"], x["local_path"], x["other_project"], x["other_path"]))

    notice = (
        f"Cross-project scan stopped at max_chunks={capped_chunks}; pass path_glob to focus."
        if truncated else None
    )
    return CrossPrivateReuseResult(
        exact_copies=exact[:max_pairs],
        similar_implementations=similar[:max_pairs],
        excluded_clone_scopes=clone_canons,
        excluded_incomplete_scopes=sorted(set(inc)),
        scanned_chunks=len(refs),
        truncated=truncated,
        notice=notice,
    )


# ---------------------------------------------------------------------------
# Module 5B: Public Code Industrial Reference (find_oss_reference)
# ---------------------------------------------------------------------------

@dataclass
class OssReferenceResult:
    input_mode: str  # "project" | "code"
    vendored_or_fork_copies: list[dict[str, Any]] = field(default_factory=list)
    reference_implementations: list[dict[str, Any]] = field(default_factory=list)
    selected_source_ids: list[str] = field(default_factory=list)
    query_chunks_used: int = 0
    rerank_applied: bool = False
    scope_snapshot_state: str = "completed"
    active_index_job_id: str | None = None
    recovery_required: bool = False
    notice: str | None = None


def find_oss_reference(
    *,
    owner_user_id: str,
    project: str | None = None,
    path_glob: str | None = None,
    code: str | None = None,
    source_ids: Sequence[str] = (),
    domains: Sequence[str] = (),
    language: str | None = None,
    threshold: float = 0.78,
    top_k: int = 10,
    max_chunks: int = 16,
    rerank: bool = False,
    public_search_service_getter: Callable[[], Any] = get_public_code_search_service,
    embed_fn: Callable[[Sequence[str]], list[list[float]]] | None = None,
    reranker_getter: Callable[[], Any] | None = None,
    scope_opener: Callable[..., Any] = open_guarded_code_scope,
) -> OssReferenceResult:
    """Compare private code or a snippet against curated active OSS repositories.

    Caller MUST enforce ``resolve_admin`` before invoking this service.
    """
    if bool(project) == bool(code):
        raise ValueError("pass exactly one of project or code (not both, not neither)")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0, 1]")
    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50")
    capped_chunks = max(1, min(int(max_chunks), _OSS_MAX_CHUNKS_CAP))

    pub_service = public_search_service_getter()
    pub_repo = pub_service._repository
    pub_vs = pub_service._vector_store
    pub_scope = pub_repo.resolve_search_scope(
        source_ids=tuple(source_ids), domains=tuple(domains),
    )
    if not pub_scope.active_revisions:
        return OssReferenceResult(
            input_mode="project" if project else "code",
            selected_source_ids=list(pub_scope.source_ids),
            notice="No active indexed public code repositories matched the selection.",
        )

    eff_language: str | None = None
    if language and language.strip():
        norm_lang = normalize_language(language.strip())
        eff_language = norm_lang if norm_lang != "generic" else language.strip().lower()

    # Gather query chunks + dense vectors (0 re-embedding for project mode!).
    query_chunks: list[tuple[int, str, str, str, list[float]]] = []  # (idx, loc, label, code, vec)
    if project:
        scope = scope_opener(owner_user_id, project, allow_ancestor=True)
        if not scope.allowed:
            return OssReferenceResult(
                input_mode="project",
                selected_source_ids=list(pub_scope.source_ids),
                scope_snapshot_state=scope.decision.scope_snapshot_state,
                active_index_job_id=scope.decision.active_job_id,
                recovery_required=scope.decision.recovery_required,
                notice="Code scope is temporarily withheld while indexing or awaiting recovery.",
            )
        vs = scope.service.vector_store
        store = vs.store
        with_vectors: Any = ["dense"] if store.supports_sparse else True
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
                scope.guard.finish()
                return OssReferenceResult(
                    input_mode="project",
                    selected_source_ids=list(pub_scope.source_ids),
                    notice="No indexed files matched path_glob/prefix.",
                )
        qf = store._build_filter({**base_filter, **({"path": paths} if paths is not None else {})})
        claims = _SpanClaims()
        by_file: dict[str, list[tuple[int, str, str, str, list[float]]]] = {}
        offset: Any = None
        scanned = 0
        while scanned < 256:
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
                p = str(payload.get("path") or "")
                if not p or is_excluded(p, DEFAULT_EXCLUDE_GLOBS, case_sensitive=scope.case_sensitive):
                    continue
                s_ln = int(payload.get("start_line") or 0)
                e_ln = int(payload.get("end_line") or 0)
                lbl = str(payload.get("label") or "")
                proj = str(payload.get("project") or "")
                pnorm = p if scope.case_sensitive else p.casefold()
                if not claims.admit((pnorm, s_ln, e_ln, lbl), proj):
                    continue
                c_txt = str(payload.get("code") or "")
                if len(c_txt.strip()) < 60:
                    continue
                vec = _extract_dense_list(row.vector)
                if vec is not None:
                    by_file.setdefault(p, []).append((len(c_txt), f"{p}:{s_ln}-{e_ln}", lbl, c_txt, vec))
            if offset is None:
                break
        scope.guard.finish()

        # Round-robin across files so one large file does not monopolize capped_chunks.
        for bucket in by_file.values():
            bucket.sort(key=lambda item: -item[0])
        file_order = sorted(by_file.keys(), key=lambda fp: -by_file[fp][0][0])
        r_idx = 0
        while len(query_chunks) < capped_chunks:
            progressed = False
            for fp in file_order:
                bucket = by_file[fp]
                if r_idx < len(bucket):
                    _sz, loc, lbl, c_txt, vec = bucket[r_idx]
                    query_chunks.append((len(query_chunks), loc, lbl, c_txt, vec))
                    progressed = True
                    if len(query_chunks) >= capped_chunks:
                        break
            if not progressed:
                break
            r_idx += 1
        input_mode = "project"
    else:
        assert code is not None
        if len(code) > MAX_SNIPPET_CHARS:
            raise ValueError(f"code exceeds maximum length of {MAX_SNIPPET_CHARS:,} characters")
        snippets = chunk_code_snippet(code, language=eff_language, max_chunks=capped_chunks)
        emb = embed_fn or _default_embed_dense
        vectors = emb([sc.content for sc in snippets])
        query_chunks = [
            (i, f"snippet:{sc.start_line}-{sc.end_line}", sc.label, sc.code, vec)
            for i, (sc, vec) in enumerate(zip(snippets, vectors))
        ]
        input_mode = "code"

    if not query_chunks:
        return OssReferenceResult(
            input_mode=input_mode,
            selected_source_ids=list(pub_scope.source_ids),
            notice="No eligible code chunks to compare against public code.",
        )

    # Bounded max_workers=2 single-query calls via PublicCodeVectorStore.search(mode="dense")
    # (NEVER 32-way query_batch_points over an 88-branch filter!).
    per_chunk_k = 10
    _pub_search_params = inspect.signature(pub_vs.search).parameters
    _supports_pool = (
        "min_rescore_pool" in _pub_search_params
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in _pub_search_params.values())
    )

    def _search_one(
        item: tuple[int, str, str, str, list[float]],
    ) -> tuple[int, str, str, str, list[dict[str, Any]]]:
        q_idx, loc, lbl, c_txt, vec = item
        extra = {"min_rescore_pool": _OSS_MIN_RESCORE_POOL} if _supports_pool else {}
        hits = pub_vs.search(
            dense_vector=vec,
            top_k=per_chunk_k,
            active_revisions=pub_scope.active_revisions,
            mode="dense",
            source_ids=pub_scope.source_ids,
            language=eff_language,
            **extra,
        )
        return q_idx, loc, lbl, c_txt, hits

    with ThreadPoolExecutor(max_workers=_OSS_MAX_CONCURRENT, thread_name_prefix="ossref") as pool:
        results = list(pool.map(_search_one, query_chunks))

    # Aggregate by (source_id, revision, domain, oss_path)
    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for q_idx, loc, lbl, c_txt, hits in results:
        for h in hits:
            score = float(h.get("score") or 0.0)
            if score < threshold:
                continue
            key = (
                str(h.get("source_id") or ""),
                str(h.get("revision") or ""),
                str(h.get("domain") or ""),
                str(h.get("path") or ""),
            )
            if not key[0] or not key[3]:
                continue
            entry = grouped.setdefault(key, {
                "source_id": key[0],
                "revision": key[1],
                "domain": key[2],
                "path": key[3],
                "language": str(h.get("language") or ""),
                "matched_chunks": 0,
                "max_score": 0.0,
                "scores": [],
                "pairs": [],
                "_seen_local": set(),
                "_best_local_code": "",
                "_best_oss_code": "",
            })
            if q_idx not in entry["_seen_local"]:
                entry["_seen_local"].add(q_idx)
                entry["matched_chunks"] += 1
            entry["scores"].append(score)
            oss_code = str(h.get("code") or h.get("content") or "")
            if score > entry["max_score"]:
                entry["max_score"] = score
                entry["_best_local_code"] = c_txt
                entry["_best_oss_code"] = oss_code
            entry["pairs"].append({
                "local_location": loc,
                "local_label": lbl,
                "oss_lines": f"{int(h.get('start_line') or 0)}-{int(h.get('end_line') or 0)}",
                "oss_label": str(h.get("label") or ""),
                "score": round(score, 4),
                "oss_code": oss_code[:500],
            })

    # Split vendored/fork copies from genuine reference implementations BEFORE reranking
    # so vendored copies never consume the rerank budget!
    vendored_raw: list[dict[str, Any]] = []
    references_raw: list[dict[str, Any]] = []
    for entry in grouped.values():
        if entry["max_score"] >= EXACT_COPY_THRESHOLD:
            vendored_raw.append(entry)
        else:
            references_raw.append(entry)

    vendored_raw.sort(key=lambda e: (-e["matched_chunks"], -e["max_score"], e["source_id"], e["path"]))
    references_raw.sort(key=lambda e: (-e["matched_chunks"], -e["max_score"], e["source_id"], e["path"]))

    rerank_applied = False
    if rerank and references_raw:
        try:
            rr = reranker_getter() if reranker_getter is not None else None
            if rr is None:
                from core.retrieval.reranker import get_shared_reranker
                rr = get_shared_reranker()
            top_rr = references_raw[:min(len(references_raw), max(top_k * 2, 16))]
            # Group by `_best_local_code` so multiple references sharing one local chunk
            # are scored in a single batched `score_pairs` call!
            by_query: dict[str, list[dict[str, Any]]] = {}
            for item in top_rr:
                by_query.setdefault(item["_best_local_code"][:1500], []).append(item)
            staged_scores: list[tuple[dict[str, Any], float]] = []
            for q_code, items in by_query.items():
                raw_scores = rr.score_pairs(q_code, [it["_best_oss_code"][:2500] for it in items])
                finite = [float(s) for s in raw_scores]
                if len(finite) != len(items) or not all(math.isfinite(s) for s in finite):
                    raise RuntimeError("reranker returned invalid score count or non-finite values")
                for it, sc in zip(items, finite):
                    staged_scores.append((it, round(sc, 4)))
            for it, sc in staged_scores:
                it["rerank_score"] = sc
            rerank_applied = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("find_oss_reference rerank failed (%s); preserving dense order", type(exc).__name__)

    def _finalize(raw_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for entry in raw_list:
            scores = entry.pop("scores")
            entry.pop("_seen_local", None)
            entry.pop("_best_local_code", None)
            entry.pop("_best_oss_code", None)
            entry["max_score"] = round(float(entry["max_score"]), 4)
            entry["mean_score"] = round(sum(scores) / len(scores), 4)
            entry["pairs"] = sorted(entry["pairs"], key=lambda p: p["score"], reverse=True)[:3]
            out.append(entry)
        return out

    vendored = _finalize(vendored_raw)
    references = _finalize(references_raw)
    if rerank_applied:
        references.sort(key=lambda e: (-float(e.get("rerank_score", -1.0)), -e["matched_chunks"], -e["max_score"]))

    return OssReferenceResult(
        input_mode=input_mode,
        vendored_or_fork_copies=vendored[:top_k],
        reference_implementations=references[:top_k],
        selected_source_ids=list(pub_scope.source_ids),
        query_chunks_used=len(query_chunks),
        rerank_applied=rerank_applied,
    )
