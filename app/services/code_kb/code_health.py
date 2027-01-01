r"""Module 7: Architectural Erosion (Misplaced Files) & AI Dead-Code Candidates
(``analyze_code_health``).

7A — Misplaced Files (online ``np.float32`` file centroids, 0 Qdrant search RPCs):
  - Deduplicates live ``IndexCatalog`` files across hosts/aliases.
  - Excludes non-code files, root files, test files, conventional architectural-layer
    directories (``routes/``, ``api/``, ``schemas/``, ``models/``, ``types/``, ``scripts/``,
    ``migrations/``, ``utils/``, etc.), and boilerplate package stems (``__init__.py``,
    ``schemas.py``, ``models.py``, ``index.ts``, ``mod.rs``, etc.).
  - Accumulates L2-normalized file centroids online during scrolling (~4 KB/file RAM!),
    evaluates ``F @ F.T`` with diagonal ``-inf`` (excluding self-file completely),
    uses ``top_neighbors = 5`` and top-K ``home_sim`` (apples-to-apples vs foreign dir),
    requiring ``dir_size >= min_dir_files (3)``, ``foreign_count >= 4``,
    ``foreign_share >= 0.75``, ``home_sim < 0.65``, ``foreign_sim >= 0.76``, and
    ``foreign_sim - home_sim >= 0.10``.
  - ``path_glob`` / ``scope.path_prefix`` filter ONLY which files are reported, NEVER
    hiding foreign directories from ``F``.

7B — Orphan / AI Dead-Code Candidates (fail-closed honesty, same-file + full-scope refs):
  - Checks deduplicated FULL-scope live chunk sum ``total_ref_chunks`` against
    ``max_chunks`` (default ``10_000``). If ``total_ref_chunks > max_chunks``, skips 7B
    honestly (``dead_code_skipped_reason = "scope_exceeds_max_chunks"``) even when
    ``path_glob`` is given — partial reference scans would fabricate cross-module orphans.
  - Never shares 7A's excluded file set with 7B's reference universe $R$: $R$ includes
    ``routes/``, ``api/``, ``scripts/``, ``main.py``, configs, AND ``tests/``.
  - Uses ``core/code_kb/symbols.py`` top-level ``SymbolDef``s (skipping ``is_entrypoint``,
    ``is_exported``, framework decorators, ``STOP_SYMBOL_NAMES``, ``len < 6``).
  - Checks BOTH same-file calls (``file_syms.has_same_file_reference(sym)``) AND
    cross-file whole-identifier regex ``(?<![A-Za-z0-9_])name(?![A-Za-z0-9_])`` streamed
    over raw ``code`` across ALL $R \setminus \{\text{defining file}\}$ (preserving
    ``mod.sym``, ``relationship("Model")``, ``getattr``, CLI entrypoints).
  - Separates ``orphan_unreferenced`` vs ``test_only_orphan`` with explicit verification caveat.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Callable, Sequence

import numpy as np

from app.services.code_kb.analysis_store import CodeAnalysisStore
from app.services.code_kb.doc_staleness import scan_doc_staleness
from app.services.code_kb.duplicates import ScopeChangedDuringScan, _SpanClaims
from app.services.code_kb.scope_access import open_guarded_code_scope
from app.services.code_kb.test_gaps import (
    _CatalogFileEntry,
    _NON_PROD_SPECIAL_SEGMENTS,
    _load_deduped_catalog_files,
    _matches_prefix_and_glob,
    _unit_vec,
    is_fixture_or_helper_path,
    is_source_code_path,
    is_test_path,
)
from app.services.scope_paths import normalize_relative_path, stored_relative_path_identity
from core.code_kb.duplicate_rollup import DEFAULT_EXCLUDE_GLOBS, is_excluded
from core.code_kb.symbols import (
    STOP_SYMBOL_NAMES,
    SymbolDef,
    extract_symbols_from_chunks,
    normalize_language,
)
from core.db.database import get_db_session

logger = logging.getLogger("code_kb.code_health")

DEFAULT_MAX_CHUNKS = 10_000
SERVER_MAX_CHUNKS = 25_000
DEFAULT_MIN_DIR_FILES = 3
DEFAULT_FOREIGN_SHARE = 0.75
DEFAULT_HOME_SIM_CEIL = 0.65
DEFAULT_FOREIGN_SIM_FLOOR = 0.76
DEFAULT_MARGIN = 0.10
_TOP_NEIGHBORS = 5
_MIN_FOREIGN_COUNT = 4
_MATMUL_TILE_ROWS = 256
_SCROLL_PAGE = 500
_DEAD_CODE_MIN_LEN = 6
_PAYLOAD_FIELDS_7A = ["path", "start_line", "end_line", "label", "project"]
_PAYLOAD_FIELDS_7B = ["path", "language", "start_line", "end_line", "label", "project", "code"]

ARCHITECTURAL_LAYER_DIRS: frozenset[str] = frozenset({
    "routes", "routers", "api", "endpoints", "controllers", "handlers", "views",
    "schemas", "models", "types", "interfaces", "dto", "migrations", "alembic",
    "scripts", "bin", "cmd", "cli", "tools", "deploy", "config", "configs",
    "settings", "utils", "helpers", "common", "shared", "middleware",
    "fixtures", "mocks", "examples", "docs", "benchmarks",
})

BOILERPLATE_FILENAMES: frozenset[str] = frozenset({
    "__init__.py", "conftest.py", "schemas.py", "models.py", "types.py",
    "types.ts", "config.py", "constants.py", "index.ts", "index.js",
    "mod.rs", "lib.rs", "main.py", "main.go", "main.rs", "app.py",
})

_EXTRA_FRAMEWORK_DECORATORS: tuple[str, ...] = (
    "command", "hook", "listens_for", "middleware", "exception_handler",
    "tool", "resource", "prompt", "callback", "plugin", "endpoint",
    "signal", "receiver", "schedule",
)

DEAD_CODE_CAVEAT = (
    "Candidates are static cross-file reference findings; verify dynamic dispatch, "
    "reflection (`getattr`/string imports), CLI/framework entrypoints, and external "
    "library callers before deleting."
)


@dataclass
class CodeHealthResult:
    misplaced_files: list[dict[str, Any]] = field(default_factory=list)
    misplaced_total: int = 0
    orphan_unreferenced: list[dict[str, Any]] = field(default_factory=list)
    orphan_unreferenced_total: int = 0
    test_only_orphan: list[dict[str, Any]] = field(default_factory=list)
    test_only_orphan_total: int = 0
    doc_staleness: list[dict[str, Any]] = field(default_factory=list)
    doc_staleness_skipped_reason: str | None = None
    alerts: list[dict[str, Any]] = field(default_factory=list)
    files_analyzed_7a: int = 0
    files_scanned_7b: int = 0
    dead_code_skipped_reason: str | None = None
    dead_code_caveat: str = DEAD_CODE_CAVEAT
    truncated: bool = False
    scope_snapshot_state: str = "completed"
    active_index_job_id: str | None = None
    recovery_required: bool = False
    resolved_scope: str | None = None
    resolved_path_prefix: str | None = None
    notice: str | None = None


def _is_layer_dir(rel_path: str) -> bool:
    parts = [seg.lower() for seg in rel_path.replace("\\", "/").split("/")[:-1] if seg]
    return any(seg in ARCHITECTURAL_LAYER_DIRS for seg in parts)


def _parent_dir(rel_path: str) -> str:
    parent = str(PurePosixPath(rel_path.replace("\\", "/")).parent)
    return "" if parent in (".", "") else parent


def _run_misplaced_files_7a(
    scope: Any,
    catalog_files: Sequence[_CatalogFileEntry],
    *,
    path_glob: str | None,
    exclude_globs: Sequence[str],
    min_dir_files: int,
    foreign_share_threshold: float,
    margin_threshold: float,
    max_chunks: int,
    max_results: int,
) -> tuple[list[dict[str, Any]], int, int, bool]:
    """Compute online L2-normalized file centroids and detect semantically misplaced files."""
    eligible: list[_CatalogFileEntry] = []
    for e in catalog_files:
        if is_excluded(e.display_path, exclude_globs, case_sensitive=scope.case_sensitive):
            continue
        if not is_source_code_path(e.display_path):
            continue
        if is_test_path(e.display_path, case_sensitive=scope.case_sensitive):
            continue
        if is_fixture_or_helper_path(e.display_path):
            continue
        if PurePosixPath(e.display_path).name.lower() in BOILERPLATE_FILENAMES:
            continue
        pdir = _parent_dir(e.display_path)
        if not pdir or _is_layer_dir(e.display_path):
            continue
        eligible.append(e)

    # Group by normalized parent directory (`e.pnorm`) so Windows mixed-case directory
    # spellings never split one directory into two; drop dirs with < min_dir_files BEFORE scrolling.
    by_dir: dict[str, list[_CatalogFileEntry]] = {}
    dir_display: dict[str, str] = {}
    for e in eligible:
        d_key = _parent_dir(e.pnorm)
        if not d_key:
            continue
        by_dir.setdefault(d_key, []).append(e)
        dir_display.setdefault(d_key, _parent_dir(e.display_path) or d_key)
    valid_dirs = {d: files for d, files in by_dir.items() if len(files) >= min_dir_files}
    if len(valid_dirs) < 2:
        return [], 0, 0, False

    # Prioritize directories containing files matching requested path_prefix/path_glob
    # before budgeting max_chunks so large unrelated dirs cannot drop the requested dir!
    def _dir_matches_target(files: Sequence[_CatalogFileEntry]) -> bool:
        if not path_glob and not scope.path_prefix:
            return False
        return any(
            _matches_prefix_and_glob(
                f.display_path,
                path_prefix=scope.path_prefix,
                path_glob=path_glob,
                case_sensitive=scope.case_sensitive,
            )
            for f in files
        )

    ordered_dirs = sorted(
        valid_dirs.items(),
        key=lambda kv: (0 if _dir_matches_target(kv[1]) else 1, -len(kv[1]), kv[0]),
    )
    selected: list[_CatalogFileEntry] = []
    budget = 0
    truncated = False
    for _d, files in ordered_dirs:
        dir_chunks = sum(f.chunk_count for f in files)
        if selected and budget + dir_chunks > max_chunks:
            truncated = True
            continue
        selected.extend(files)
        budget += dir_chunks

    if len(selected) < _MIN_FOREIGN_COUNT + 1:
        return [], 0, len(selected), truncated

    vs = scope.service.vector_store
    store = vs.store
    with_vectors: Any = ["dense"] if store.supports_sparse else True
    base_filter: dict[str, Any] = {
        "owner_user_id": scope.owner_user_id,
        "project": scope.aliases[0] if len(scope.aliases) == 1 else list(scope.aliases),
    }

    entry_by_pnorm = {e.pnorm: e for e in selected}
    raw_paths = list(dict.fromkeys(p for e in selected for p in sorted(e.raw_paths)))

    # Online centroid accumulation (~4 KB/file RAM!).
    file_sums: dict[str, np.ndarray] = {}
    claims = _SpanClaims()
    scanned_chunks = 0

    for start in range(0, len(raw_paths), 200):
        if truncated:
            break
        group = raw_paths[start:start + 200]
        qf = store._build_filter({**base_filter, "path": group})
        offset: Any = None
        while not truncated:
            with scope.guard.batch():
                rows, offset = store.client.scroll(
                    vs.collection_name,
                    scroll_filter=qf,
                    limit=_SCROLL_PAGE,
                    offset=offset,
                    with_payload=_PAYLOAD_FIELDS_7A,
                    with_vectors=with_vectors,
                )
            for row in rows:
                payload = row.payload or {}
                path = str(payload.get("path") or "")
                pnorm = stored_relative_path_identity(path, case_sensitive=scope.case_sensitive)
                if not pnorm or pnorm not in entry_by_pnorm:
                    continue
                s_ln = int(payload.get("start_line") or 0)
                e_ln = int(payload.get("end_line") or 0)
                label = str(payload.get("label") or "")
                proj = str(payload.get("project") or "")
                if not claims.admit((pnorm, s_ln, e_ln, label), f"{proj}\0{path}"):
                    continue
                vec = _unit_vec(row.vector)
                if vec is None:
                    continue
                if scanned_chunks >= max_chunks:
                    truncated = True
                    break
                scanned_chunks += 1
                prev = file_sums.get(pnorm)
                if prev is None:
                    file_sums[pnorm] = vec.copy()
                elif prev.size == vec.size:
                    prev += vec
            if offset is None:
                break

    # Build L2-normalized file centroid matrix F.
    file_list: list[_CatalogFileEntry] = []
    centroids: list[np.ndarray] = []
    dim: int | None = None
    for pnorm, sum_vec in file_sums.items():
        if dim is None:
            dim = int(sum_vec.size)
        elif sum_vec.size != dim:
            continue
        norm = float(np.linalg.norm(sum_vec))
        if norm <= 0.0 or not np.isfinite(norm):
            continue
        file_list.append(entry_by_pnorm[pnorm])
        centroids.append(sum_vec / norm)

    n_files = len(file_list)
    if n_files < _TOP_NEIGHBORS + 1:
        return [], 0, n_files, truncated

    f_mat = np.stack(centroids, axis=0)
    dirs = [_parent_dir(e.pnorm) for e in file_list]
    dir_indices: dict[str, list[int]] = {}
    for idx, d in enumerate(dirs):
        dir_indices.setdefault(d, []).append(idx)

    # Identify indices eligible for reporting (`path_prefix`/`path_glob` filter ONLY reports, NEVER F!).
    target_idxs = [
        idx for idx, entry in enumerate(file_list)
        if _matches_prefix_and_glob(
            entry.display_path,
            path_prefix=scope.path_prefix,
            path_glob=path_glob,
            case_sensitive=scope.case_sensitive,
        )
        and len(dir_indices[dirs[idx]]) >= min_dir_files
    ]
    if not target_idxs:
        return [], 0, n_files, truncated

    # Compute similarities in 256-row tiles so peak RAM stays <= ~20 MiB even at 20k files!
    findings: list[dict[str, Any]] = []
    f_t = f_mat.T
    for t_start in range(0, len(target_idxs), _MATMUL_TILE_ROWS):
        tile_idxs = target_idxs[t_start:t_start + _MATMUL_TILE_ROWS]
        block = f_mat[tile_idxs] @ f_t
        for local_r, idx in enumerate(tile_idxs):
            entry = file_list[idx]
            home_dir = dirs[idx]
            home_peers = [j for j in dir_indices[home_dir] if j != idx]
            row = block[local_r]
            row[idx] = -np.inf

            top_idx = np.argpartition(row, -_TOP_NEIGHBORS)[-_TOP_NEIGHBORS:]
            top_idx = top_idx[np.argsort(row[top_idx])[::-1]]

            foreign_by_dir: dict[str, list[tuple[int, float]]] = {}
            for j in top_idx.tolist():
                if dirs[j] != home_dir:
                    foreign_by_dir.setdefault(dirs[j], []).append((j, float(row[j])))
            if not foreign_by_dir:
                continue
            best_dir, best_neighbors = max(
                foreign_by_dir.items(),
                key=lambda kv: (len(kv[1]), sum(s for _j, s in kv[1]) / len(kv[1])),
            )
            foreign_count = len(best_neighbors)
            foreign_share = foreign_count / _TOP_NEIGHBORS
            if foreign_count < _MIN_FOREIGN_COUNT or foreign_share < foreign_share_threshold:
                continue

            foreign_sim = sum(s for _j, s in best_neighbors) / foreign_count
            home_peer_sims = sorted((float(row[j]) for j in home_peers), reverse=True)[:_TOP_NEIGHBORS]
            home_sim = sum(home_peer_sims) / len(home_peer_sims)

            if home_sim >= DEFAULT_HOME_SIM_CEIL:
                continue
            if foreign_sim < DEFAULT_FOREIGN_SIM_FLOOR:
                continue
            margin = foreign_sim - home_sim
            if margin < margin_threshold:
                continue

            findings.append({
                "path": entry.display_path,
                "current_dir": dir_display.get(home_dir, home_dir),
                "suggested_dir": dir_display.get(best_dir, best_dir),
                "foreign_share": round(foreign_share, 3),
                "foreign_count": foreign_count,
                "top_k": _TOP_NEIGHBORS,
                "home_sim": round(home_sim, 4),
                "foreign_sim": round(foreign_sim, 4),
                "margin": round(margin, 4),
                "neighbor_examples": [
                    {"path": file_list[j].display_path, "sim": round(s, 4)}
                    for j, s in best_neighbors[:3]
                ],
            })

    findings.sort(key=lambda x: (-x["margin"], -x["foreign_sim"], x["path"]))
    return findings[:max_results], len(findings), n_files, truncated


def _is_dead_code_candidate_symbol(sym: SymbolDef) -> bool:
    if not sym.is_top_level:
        return False
    if sym.is_entrypoint or sym.is_exported:
        return False
    name = sym.name
    if len(name) < _DEAD_CODE_MIN_LEN:
        return False
    if name.startswith("__") and name.endswith("__"):
        return False
    if name.lower() in STOP_SYMBOL_NAMES:
        return False
    if any(
        d.startswith(p) or f".{p}" in d
        for d in sym.decorators for p in _EXTRA_FRAMEWORK_DECORATORS
    ):
        return False
    return True


def _run_dead_code_7b(
    scope: Any,
    catalog_files: Sequence[_CatalogFileEntry],
    *,
    path_glob: str | None,
    exclude_globs: Sequence[str],
    max_chunks: int,
    max_results: int,
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]], int, int, str | None]:
    """Scan FULL-scope reference universe (fail-closed if > max_chunks) for orphan symbols."""
    # Reference universe R: ALL non-excluded live files in the entire resolved scope
    # (including routes/, api/, scripts/, configs, AND tests/ — NEVER restricted by path_glob!).
    ref_entries = [
        e for e in catalog_files
        if not is_excluded(e.display_path, exclude_globs, case_sensitive=scope.case_sensitive)
    ]
    total_ref_chunks = sum(e.chunk_count for e in ref_entries)
    if total_ref_chunks > max_chunks:
        return [], 0, [], 0, 0, "scope_exceeds_max_chunks"

    # Definition candidates D: non-test source files matching scope.path_prefix + path_glob.
    def_entries = [
        e for e in ref_entries
        if is_source_code_path(e.display_path)
        and not is_test_path(e.display_path, case_sensitive=scope.case_sensitive)
        and not is_fixture_or_helper_path(e.display_path)
        and PurePosixPath(e.display_path).name.lower() not in BOILERPLATE_FILENAMES
        and _matches_prefix_and_glob(
            e.display_path,
            path_prefix=scope.path_prefix,
            path_glob=path_glob,
            case_sensitive=scope.case_sensitive,
        )
    ]
    if not def_entries:
        return [], 0, [], 0, 0, None

    vs = scope.service.vector_store
    store = vs.store
    base_filter: dict[str, Any] = {
        "owner_user_id": scope.owner_user_id,
        "project": scope.aliases[0] if len(scope.aliases) == 1 else list(scope.aliases),
    }

    # Step 1: Scroll D files (no vectors!) and extract top-level defs with 0 same-file calls.
    def_by_pnorm = {e.pnorm: e for e in def_entries}
    def_raw_paths = list(dict.fromkeys(p for e in def_entries for p in sorted(e.raw_paths)))
    def_chunks_by_pnorm: dict[str, list[tuple[int, int, int, str, str]]] = {}
    claims = _SpanClaims()
    ordinal = 0
    for start in range(0, len(def_raw_paths), 200):
        group = def_raw_paths[start:start + 200]
        qf = store._build_filter({**base_filter, "path": group})
        offset: Any = None
        while True:
            with scope.guard.batch():
                rows, offset = store.client.scroll(
                    vs.collection_name,
                    scroll_filter=qf,
                    limit=_SCROLL_PAGE,
                    offset=offset,
                    with_payload=_PAYLOAD_FIELDS_7B,
                    with_vectors=False,
                )
            for row in rows:
                payload = row.payload or {}
                path = str(payload.get("path") or "")
                pnorm = stored_relative_path_identity(path, case_sensitive=scope.case_sensitive)
                if not pnorm or pnorm not in def_by_pnorm:
                    continue
                s_ln = int(payload.get("start_line") or 0)
                e_ln = int(payload.get("end_line") or 0)
                label = str(payload.get("label") or "")
                proj = str(payload.get("project") or "")
                if not claims.admit((pnorm, s_ln, e_ln, label), f"{proj}\0{path}"):
                    continue
                ordinal += 1
                def_chunks_by_pnorm.setdefault(pnorm, []).append(
                    (s_ln, e_ln, ordinal, str(payload.get("language") or ""), str(payload.get("code") or ""))
                )
            if offset is None:
                break

    # Candidate map: name -> list[(pnorm, display_path, lang, SymbolDef)]
    candidates_by_name: dict[str, list[tuple[str, str, str, SymbolDef]]] = {}
    for pnorm, chunk_list in def_chunks_by_pnorm.items():
        entry = def_by_pnorm[pnorm]
        lang_hint = next((c[3] for c in chunk_list if c[3]), "")
        lang = normalize_language(lang_hint or None, entry.display_path)
        fsyms = extract_symbols_from_chunks(
            [(s, e, o, code) for s, e, o, _l, code in chunk_list],
            language=lang,
            path=entry.display_path,
        )
        for sym in fsyms.definitions:
            if not _is_dead_code_candidate_symbol(sym):
                continue
            # Same-file call check: intra-file helpers are live!
            if fsyms.has_same_file_reference(sym):
                continue
            candidates_by_name.setdefault(sym.name, []).append(
                (pnorm, entry.display_path, lang, sym)
            )

    if not candidates_by_name:
        return [], 0, [], 0, len(ref_entries), None

    # Track cross-file hits per (pnorm, sym_name): (prod_hit: bool, test_files: set[str])
    # Stream ALL files in R (first check already-scrolled D files, then stream R \ D).
    prod_referenced: set[tuple[str, str]] = set()
    test_referenced: dict[tuple[str, str], set[str]] = {}
    active_names: set[str] = set(candidates_by_name.keys())
    token_scan_re = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]{5,})(?![A-Za-z0-9_])")

    def _scan_text_against_candidates(file_pnorm: str, file_display: str, is_test: bool, text: str) -> None:
        if not active_names or not text:
            return
        hit_names = {m.group(1) for m in token_scan_re.finditer(text)} & active_names
        for name in hit_names:
            still_unresolved = False
            for def_pnorm, _def_disp, _lang, _sym in candidates_by_name[name]:
                if def_pnorm == file_pnorm:
                    if (def_pnorm, name) not in prod_referenced:
                        still_unresolved = True
                    continue
                if is_test:
                    test_referenced.setdefault((def_pnorm, name), set()).add(file_display)
                    if (def_pnorm, name) not in prod_referenced:
                        still_unresolved = True
                else:
                    prod_referenced.add((def_pnorm, name))
            if not still_unresolved:
                active_names.discard(name)

    # Pass A: cross-check across already-scrolled D files (no extra Qdrant call).
    for pnorm, chunk_list in def_chunks_by_pnorm.items():
        disp = def_by_pnorm[pnorm].display_path
        for _s, _e, _o, _l, code in chunk_list:
            _scan_text_against_candidates(pnorm, disp, False, code)

    # Pass B: stream R \ D pages (with_vectors=False, discard code every page -> <5 MiB RAM).
    other_ref_entries = [e for e in ref_entries if e.pnorm not in def_by_pnorm]
    if active_names and other_ref_entries:
        other_by_pnorm = {e.pnorm: e for e in other_ref_entries}
        other_raw_paths = list(dict.fromkeys(p for e in other_ref_entries for p in sorted(e.raw_paths)))
        other_claims = _SpanClaims()
        for start in range(0, len(other_raw_paths), 200):
            if not active_names:
                break
            group = other_raw_paths[start:start + 200]
            qf = store._build_filter({**base_filter, "path": group})
            offset = None
            while active_names:
                with scope.guard.batch():
                    rows, offset = store.client.scroll(
                        vs.collection_name,
                        scroll_filter=qf,
                        limit=_SCROLL_PAGE,
                        offset=offset,
                        with_payload=["path", "start_line", "end_line", "label", "project", "code"],
                        with_vectors=False,
                    )
                for row in rows:
                    payload = row.payload or {}
                    path = str(payload.get("path") or "")
                    pnorm = stored_relative_path_identity(path, case_sensitive=scope.case_sensitive)
                    if not pnorm or pnorm not in other_by_pnorm:
                        continue
                    s_ln = int(payload.get("start_line") or 0)
                    e_ln = int(payload.get("end_line") or 0)
                    label = str(payload.get("label") or "")
                    proj = str(payload.get("project") or "")
                    if not other_claims.admit((pnorm, s_ln, e_ln, label), f"{proj}\0{path}"):
                        continue
                    entry = other_by_pnorm[pnorm]
                    parts = [seg.lower() for seg in entry.display_path.split("/") if seg]
                    is_t = (
                        is_test_path(entry.display_path, case_sensitive=scope.case_sensitive)
                        or (bool(parts) and parts[-1] == "conftest.py")
                        or any(seg in _NON_PROD_SPECIAL_SEGMENTS for seg in parts[:-1])
                    )
                    _scan_text_against_candidates(pnorm, entry.display_path, is_t, str(payload.get("code") or ""))
                if offset is None:
                    break

    unreferenced: list[dict[str, Any]] = []
    test_only: list[dict[str, Any]] = []
    for name, items in candidates_by_name.items():
        for def_pnorm, disp, lang, sym in items:
            if (def_pnorm, name) in prod_referenced:
                continue
            t_files = sorted(test_referenced.get((def_pnorm, name), ()))
            rec = {
                "path": disp,
                "name": sym.name,
                "kind": sym.kind,
                "language": lang,
                "lines": f"{sym.start_line}-{sym.end_line}",
                "line_count": max(1, sym.end_line - sym.start_line + 1),
            }
            if t_files:
                rec["test_files"] = t_files[:5]
                test_only.append(rec)
            else:
                unreferenced.append(rec)

    unreferenced.sort(key=lambda x: (-x["line_count"], x["path"], x["name"]))
    test_only.sort(key=lambda x: (-x["line_count"], x["path"], x["name"]))
    return (
        unreferenced[:max_results],
        len(unreferenced),
        test_only[:max_results],
        len(test_only),
        len(ref_entries),
        None,
    )


def _run_code_health_once(
    *,
    owner_user_id: str,
    project: str,
    path_glob: str | None,
    include_misplaced: bool,
    include_dead_code: bool,
    include_doc_staleness: bool,
    include_alerts: bool,
    max_results: int,
    max_chunks: int,
    min_dir_files: int,
    foreign_share_threshold: float,
    margin_threshold: float,
    exclude_globs: Sequence[str],
    session_factory: Callable[[], Any],
    scope_opener: Callable[..., Any],
) -> CodeHealthResult:
    scope = scope_opener(owner_user_id, project, allow_ancestor=True)
    resolved_scope = scope.project if scope.resolved_ancestor else None
    resolved_prefix = scope.path_prefix if scope.resolved_ancestor else None
    if not scope.allowed:
        return CodeHealthResult(
            scope_snapshot_state=scope.decision.scope_snapshot_state,
            active_index_job_id=scope.decision.active_job_id,
            recovery_required=scope.decision.recovery_required,
            resolved_scope=resolved_scope,
            resolved_path_prefix=resolved_prefix,
            notice="Code scope is temporarily withheld while indexing or awaiting recovery.",
        )

    catalog_files = (
        _load_deduped_catalog_files(
            session_factory,
            owner_user_id=owner_user_id,
            aliases=scope.aliases,
            case_sensitive=scope.case_sensitive,
        )
        if (include_misplaced or include_dead_code) else []
    )
    res = CodeHealthResult(
        resolved_scope=resolved_scope,
        resolved_path_prefix=resolved_prefix,
    )
    notices: list[str] = []

    if include_misplaced and catalog_files:
        misplaced, m_total, n_7a, trunc_7a = _run_misplaced_files_7a(
            scope,
            catalog_files,
            path_glob=path_glob,
            exclude_globs=exclude_globs,
            min_dir_files=min_dir_files,
            foreign_share_threshold=foreign_share_threshold,
            margin_threshold=margin_threshold,
            max_chunks=max_chunks,
            max_results=max_results,
        )
        res.misplaced_files = misplaced
        res.misplaced_total = m_total
        res.files_analyzed_7a = n_7a
        if trunc_7a:
            res.truncated = True
            notices.append(f"Misplaced-file scan hit max_chunks={max_chunks}.")

    if include_dead_code and catalog_files:
        unref, u_tot, t_only, t_tot, n_7b, skip_7b = _run_dead_code_7b(
            scope,
            catalog_files,
            path_glob=path_glob,
            exclude_globs=exclude_globs,
            max_chunks=max_chunks,
            max_results=max_results,
        )
        res.orphan_unreferenced = unref
        res.orphan_unreferenced_total = u_tot
        res.test_only_orphan = t_only
        res.test_only_orphan_total = t_tot
        res.files_scanned_7b = n_7b
        res.dead_code_skipped_reason = skip_7b
        if skip_7b == "scope_exceeds_max_chunks":
            res.truncated = True
            notices.append(
                f"Dead-code scan skipped: full scope exceeds max_chunks={max_chunks} "
                "(a partial reference scan cannot reliably prove zero cross-file references; "
                "raise max_chunks up to 25,000 if needed)."
            )

    # Verify Qdrant consistency BEFORE running auxiliary SQL reads.
    scope.guard.finish()

    if include_doc_staleness:
        ds = scan_doc_staleness(
            owner_user_id=scope.owner_user_id,
            project=scope.project,
            aliases=scope.aliases,
            session_factory=session_factory,
            case_sensitive=scope.case_sensitive,
        )
        res.doc_staleness = [f.to_json() for f in ds.findings[:max_results]]
        res.doc_staleness_skipped_reason = ds.skipped_reason

    if include_alerts:
        res.alerts = CodeAnalysisStore(session_factory=session_factory).list_alerts(
            scope.owner_user_id, scope.project,
        )

    if notices:
        res.notice = " ".join(notices)
    return res


def analyze_code_health(
    *,
    owner_user_id: str,
    project: str,
    path_glob: str | None = None,
    include_misplaced: bool = True,
    include_dead_code: bool = True,
    include_doc_staleness: bool = True,
    include_alerts: bool = True,
    max_results: int = 20,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    min_dir_files: int = DEFAULT_MIN_DIR_FILES,
    foreign_share_threshold: float = DEFAULT_FOREIGN_SHARE,
    margin_threshold: float = DEFAULT_MARGIN,
    exclude_globs: Sequence[str] | None = None,
    session_factory: Callable[[], Any] = get_db_session,
    scope_opener: Callable[..., Any] = open_guarded_code_scope,
) -> CodeHealthResult:
    """Public entry point with validation, caps, and 1 retry on concurrent scope writes."""
    if not 1 <= max_results <= 100:
        raise ValueError("max_results must be between 1 and 100")
    if min_dir_files < 2 or min_dir_files > 50:
        raise ValueError("min_dir_files must be between 2 and 50")
    if not 0.0 <= foreign_share_threshold <= 1.0:
        raise ValueError("foreign_share_threshold must be within [0, 1]")
    if not 0.0 <= margin_threshold <= 1.0:
        raise ValueError("margin_threshold must be within [0, 1]")

    norm_glob = normalize_relative_path(path_glob) if path_glob else None
    eff_exclude = (
        tuple(g.strip().replace("\\", "/") for g in exclude_globs if g and g.strip())
        if exclude_globs is not None else DEFAULT_EXCLUDE_GLOBS
    )
    capped_chunks = max(100, min(int(max_chunks), SERVER_MAX_CHUNKS))

    for attempt in range(2):
        try:
            return _run_code_health_once(
                owner_user_id=owner_user_id,
                project=project,
                path_glob=norm_glob,
                include_misplaced=include_misplaced,
                include_dead_code=include_dead_code,
                include_doc_staleness=include_doc_staleness,
                include_alerts=include_alerts,
                max_results=max_results,
                max_chunks=capped_chunks,
                min_dir_files=min_dir_files,
                foreign_share_threshold=foreign_share_threshold,
                margin_threshold=margin_threshold,
                exclude_globs=eff_exclude,
                session_factory=session_factory,
                scope_opener=scope_opener,
            )
        except ScopeChangedDuringScan:
            if attempt == 1:
                return CodeHealthResult(
                    notice="Code scope was modified during health scan; retry once indexing settles.",
                )
    return CodeHealthResult()
