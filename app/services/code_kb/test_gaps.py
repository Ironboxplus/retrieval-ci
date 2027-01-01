"""Module 6: Semantic Test-Gap & Template Recommender (``find_untested_code``).

Catalog-first, exact-NumPy design (0 Qdrant search RPCs, bounded `.88` RAM):
  1. Deduplicate live ``IndexCatalog(kind="code")`` rows across multi-host and Windows
     case-variant ``scope.aliases`` by normalized ``rel_path`` (taking ``max(chunk_count)``
     and retaining every raw path spelling for exact Qdrant ``path`` ``MatchAny``).
  2. Partition source-code files (filtering out non-code ``.json/.yaml/.css/.html/.lock``
     and ``DEFAULT_EXCLUDE_GLOBS``) into Test ($T$) vs Production ($P$):
     - ``scope.path_prefix`` and ``path_glob`` apply ONLY to $P$ (never hiding ``tests/``).
     - ``conftest.py``, ``fixtures/``, ``testdata/``, ``__mocks__/`` are excluded from both
       $P$ candidates and lexical-coverage inflation.
  3. Scroll $T$ chunks (prioritized by stem/directory overlap with $P$, capped at
     ``max_test_chunks``), stream-tokenize into compact ``token -> set[int]`` file-index
     sets, and pack L2-normalized dense vectors directly into contiguous ``np.float32``.
  4. Scroll whole production files up to ``max_prod_chunks`` (and sibling prod files when
     ``path_glob`` is narrow so template lookup has tested peers!), extract real symbol
     definitions + HTTP routes via ``core/code_kb/symbols.py`` (NOT skipping
     ``is_entrypoint`` — FastAPI routes and ``create_*``/``build_*`` business functions
     MUST be evaluated for test coverage!).
  5. Evaluate lexical coverage (symbol name + route strings, with generic-word guard) ->
     tiled 256-row ``np.float32`` matmul ``P_untested @ T.T`` (peak ~8 MiB, calibrated
     ``semantic_threshold=0.68``) -> tiled ``P_gap @ P_tested.T`` template recommender
     (same-language sibling + same-file partial coverage preference) -> file-level rollup.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any, Callable, Sequence

import numpy as np

from app.services.code_kb.duplicates import ScopeChangedDuringScan, _SpanClaims
from app.services.code_kb.scope_access import open_guarded_code_scope
from app.services.scope_paths import (
    normalize_relative_path,
    path_matches,
    stored_relative_path_identity,
)
from core.code_kb.duplicate_rollup import DEFAULT_EXCLUDE_GLOBS, is_excluded
from core.code_kb.symbols import (
    STOP_SYMBOL_NAMES,
    SymbolDef,
    extract_symbols_from_chunks,
    normalize_language,
    stitch_chunks_source,
    strip_comments_and_strings,
)
from core.db.database import get_db_session
from core.db.models import IndexCatalog

logger = logging.getLogger("code_kb.test_gaps")

DEFAULT_SEMANTIC_THRESHOLD = 0.68
DEFAULT_MIN_LINES = 10
DEFAULT_MAX_TEST_CHUNKS = 8000
DEFAULT_MAX_PROD_CHUNKS = 3000
SERVER_MAX_TEST_CHUNKS = 12000
SERVER_MAX_PROD_CHUNKS = 5000
TEMPLATE_MIN_SIM = 0.50
_MATMUL_TILE_ROWS = 256
_SCROLL_PAGE = 500
_PAYLOAD_FIELDS = ["path", "language", "start_line", "end_line", "label", "project", "code"]
_TOKEN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{3,})\b")
_CAMEL_RE = re.compile(r"[a-z][A-Z]")

SOURCE_CODE_EXTENSIONS: frozenset[str] = frozenset({
    ".py", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts",
    ".go", ".rs", ".java", ".kt", ".scala", ".c", ".h", ".cc", ".cpp", ".cxx",
    ".hpp", ".hh", ".hxx", ".cu", ".cuh", ".cs", ".rb", ".php", ".swift",
})

_NON_PROD_SPECIAL_SEGMENTS: frozenset[str] = frozenset({
    "fixtures", "testdata", "__mocks__", "__snapshots__", "mocks",
})
_NON_PROD_FILENAMES: frozenset[str] = frozenset({
    "conftest.py", "__init__.py", "setup.py",
})
_TEST_DIR_SEGMENTS: frozenset[str] = frozenset({
    "tests", "test", "__tests__", "spec", "specs",
})
_SKIP_TEST_GAP_DECORATORS: tuple[str, ...] = (
    "overload", "abstractmethod", "pytest.", "fixture",
)


@dataclass
class _CatalogFileEntry:
    pnorm: str
    display_path: str
    raw_paths: set[str]
    chunk_count: int
    recency: datetime | None


@dataclass
class TestGapResult:
    gaps: list[dict[str, Any]] = field(default_factory=list)
    prod_files_scanned: int = 0
    test_files_count: int = 0
    test_chunks_scanned: int = 0
    prod_chunks_scanned: int = 0
    truncated: bool = False
    tests_truncated: bool = False
    scope_snapshot_state: str = "completed"
    active_index_job_id: str | None = None
    recovery_required: bool = False
    resolved_scope: str | None = None
    resolved_path_prefix: str | None = None
    notice: str | None = None


def is_source_code_path(path: str) -> bool:
    norm = path.replace("\\", "/")
    low = norm.lower()
    if low.endswith((".d.ts", ".pyi", ".min.js", ".lock")):
        return False
    return PurePosixPath(low).suffix in SOURCE_CODE_EXTENSIONS


def is_fixture_or_helper_path(path: str) -> bool:
    parts = [seg.lower() for seg in path.replace("\\", "/").split("/") if seg]
    if not parts:
        return True
    if parts[-1] in _NON_PROD_FILENAMES:
        return True
    return any(seg in _NON_PROD_SPECIAL_SEGMENTS for seg in parts[:-1])


def is_test_path(
    path: str,
    *,
    test_globs: Sequence[str] | None = None,
    case_sensitive: bool = True,
) -> bool:
    """Segment/basename-exact test file classifier (never matches ``latest.py``)."""
    norm = path.replace("\\", "/").lstrip("/")
    if test_globs:
        return any(path_matches(norm, g, case_sensitive=case_sensitive) for g in test_globs)
    parts = [seg for seg in norm.split("/") if seg]
    if not parts:
        return False
    low_dirs = {seg.lower() for seg in parts[:-1]}
    if low_dirs & _TEST_DIR_SEGMENTS:
        return True
    name = parts[-1]
    low_name = name.lower()
    if low_name.startswith("test_") and low_name.endswith(".py"):
        return True
    if low_name.endswith(("_test.py", "_test.go", "_test.rs", "_spec.rb")):
        return True
    if any(low_name.endswith(sfx) for sfx in (
        ".test.ts", ".test.tsx", ".test.js", ".test.jsx",
        ".spec.ts", ".spec.tsx", ".spec.js", ".spec.jsx",
    )):
        return True
    if name.endswith(("Test.java", "Tests.java", "Test.kt", "Tests.kt")):
        return True
    return False


def _unit_vec(raw: Any) -> np.ndarray | None:
    vec = raw.get("dense") if isinstance(raw, dict) else raw
    if not vec:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.isfinite(norm):
        return None
    return arr / norm


def _is_short_generic_word(name: str) -> bool:
    return len(name) < 10 and "_" not in name and _CAMEL_RE.search(name) is None


def _is_candidate_symbol(sym: SymbolDef, *, min_lines: int) -> bool:
    if (sym.end_line - sym.start_line + 1) < min_lines:
        return False
    name = sym.name
    if not name or len(name) < 4:
        return False
    if name.startswith("__") and name.endswith("__"):
        return False
    if name.lower() in STOP_SYMBOL_NAMES:
        return False
    if name.startswith(("test_", "Test", "Benchmark", "Example")):
        return False
    if any(
        d.startswith(p) or f".{p}" in d
        for d in sym.decorators for p in _SKIP_TEST_GAP_DECORATORS
    ):
        return False
    return True


def _load_deduped_catalog_files(
    session_factory: Callable[[], Any],
    *,
    owner_user_id: str,
    aliases: Sequence[str],
    case_sensitive: bool,
) -> list[_CatalogFileEntry]:
    """Read live code files from SQLite ``IndexCatalog``, deduplicated across hosts/aliases."""
    with session_factory() as session:
        rows = session.query(
            IndexCatalog.rel_path,
            IndexCatalog.chunk_count,
            IndexCatalog.content_changed_at,
            IndexCatalog.indexed_at,
        ).filter(
            IndexCatalog.owner_user_id == owner_user_id,
            IndexCatalog.kind == "code",
            IndexCatalog.project.in_(list(aliases)),
            IndexCatalog.deleted_at.is_(None),
            IndexCatalog.chunk_count > 0,
        ).all()

    by_norm: dict[str, _CatalogFileEntry] = {}
    for rel_path, chunk_count, changed_at, indexed_at in rows:
        if not rel_path:
            continue
        pnorm = stored_relative_path_identity(rel_path, case_sensitive=case_sensitive)
        if not pnorm:
            continue
        clean_disp = stored_relative_path_identity(rel_path, case_sensitive=True) or rel_path.replace("\\", "/").lstrip("/")
        stamp = changed_at or indexed_at
        cc = int(chunk_count or 0)
        entry = by_norm.get(pnorm)
        if entry is None:
            by_norm[pnorm] = _CatalogFileEntry(
                pnorm=pnorm,
                display_path=clean_disp,
                raw_paths={rel_path},
                chunk_count=cc,
                recency=stamp,
            )
        else:
            entry.raw_paths.add(rel_path)
            if cc > entry.chunk_count:
                entry.chunk_count = cc
            if stamp is not None and (entry.recency is None or stamp > entry.recency):
                entry.recency = stamp
                entry.display_path = clean_disp
    return list(by_norm.values())


def _matches_prefix_and_glob(
    display_path: str,
    *,
    path_prefix: str | None,
    path_glob: str | None,
    case_sensitive: bool,
) -> bool:
    rel = display_path.replace("\\", "/").lstrip("/")
    if path_prefix:
        pref = path_prefix.replace("\\", "/").strip("/")
        lhs = rel if case_sensitive else rel.casefold()
        rhs = pref if case_sensitive else pref.casefold()
        if lhs != rhs and not lhs.startswith(rhs + "/"):
            return False
        rel_below = rel[len(pref) + 1:] if lhs.startswith(rhs + "/") else ""
    else:
        rel_below = rel
    if path_glob:
        return path_matches(rel_below or rel, path_glob, case_sensitive=case_sensitive)
    return True


def _tiled_max_sim(
    query_mat: np.ndarray,
    ref_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(max_sim, argmax_idx)`` for ``query_mat @ ref_mat.T`` in 256-row tiles
    so peak temporary RAM stays <= ~8 MiB on `.88`."""
    n = query_mat.shape[0]
    max_vals = np.full(n, -1.0, dtype=np.float32)
    argmax_idx = np.full(n, -1, dtype=np.int32)
    if n == 0 or ref_mat.shape[0] == 0 or query_mat.shape[1] != ref_mat.shape[1]:
        return max_vals, argmax_idx
    ref_t = ref_mat.T
    for start in range(0, n, _MATMUL_TILE_ROWS):
        end = min(n, start + _MATMUL_TILE_ROWS)
        block = query_mat[start:end] @ ref_t
        idx = np.argmax(block, axis=1)
        vals = block[np.arange(end - start), idx]
        max_vals[start:end] = vals
        argmax_idx[start:end] = idx.astype(np.int32)
    return max_vals, argmax_idx


def _stem_tokens(path: str) -> set[str]:
    clean = path.replace("\\", "/").lower()
    stem = PurePosixPath(clean).stem
    for p in ("test_", "_test", ".test", ".spec"):
        stem = stem.replace(p, "")
    toks = {t for t in re.split(r"[^a-z0-9]+", stem) if len(t) >= 3}
    parts = [seg for seg in clean.split("/")[:-1] if len(seg) >= 3 and seg not in _TEST_DIR_SEGMENTS]
    toks.update(parts)
    return toks


def _scroll_files_with_vectors(
    scope: Any,
    entries: Sequence[_CatalogFileEntry],
    *,
    max_chunks: int,
    stream_test_tokens: bool = False,
) -> tuple[
    dict[str, list[tuple[int, int, int, str, str, np.ndarray | None]]],
    dict[str, set[int]],
    list[str],
    list[np.ndarray],
    list[int],
    bool,
]:
    """Scroll chunks + dense vectors for ``entries`` in <=200-path groups.

    When ``stream_test_tokens=True``, immediately tokenizes ``code`` into
    ``token -> set[file_idx]`` and discards ``code`` per page to keep RAM minimal.
    """
    vs = scope.service.vector_store
    store = vs.store
    with_vectors: Any = ["dense"] if store.supports_sparse else True
    base_filter: dict[str, Any] = {
        "owner_user_id": scope.owner_user_id,
        "project": scope.aliases[0] if len(scope.aliases) == 1 else list(scope.aliases),
    }

    pnorm_to_idx: dict[str, int] = {}
    file_paths: list[str] = []
    for e in entries:
        if e.pnorm not in pnorm_to_idx:
            pnorm_to_idx[e.pnorm] = len(file_paths)
            file_paths.append(e.display_path)

    all_raw_paths: list[str] = []
    for e in entries:
        all_raw_paths.extend(sorted(e.raw_paths))
    all_raw_paths = list(dict.fromkeys(all_raw_paths))

    chunks_by_pnorm: dict[str, list[tuple[int, int, int, str, str, np.ndarray | None]]] = {}
    token_to_files: dict[str, set[int]] = {}
    vec_rows: list[np.ndarray] = []
    vec_file_idxs: list[int] = []
    claims = _SpanClaims()
    total_admitted = 0
    truncated = False
    ordinal = 0

    for start in range(0, len(all_raw_paths), 200):
        if truncated:
            break
        group = all_raw_paths[start:start + 200]
        qf = store._build_filter({**base_filter, "path": group})
        offset: Any = None
        while not truncated:
            with scope.guard.batch():
                rows, offset = store.client.scroll(
                    vs.collection_name,
                    scroll_filter=qf,
                    limit=_SCROLL_PAGE,
                    offset=offset,
                    with_payload=_PAYLOAD_FIELDS,
                    with_vectors=with_vectors,
                )
            for row in rows:
                payload = row.payload or {}
                path = str(payload.get("path") or "")
                pnorm = stored_relative_path_identity(path, case_sensitive=scope.case_sensitive)
                if not pnorm or pnorm not in pnorm_to_idx:
                    continue
                s_ln = int(payload.get("start_line") or 0)
                e_ln = int(payload.get("end_line") or 0)
                label = str(payload.get("label") or "")
                proj = str(payload.get("project") or "")
                if not claims.admit((pnorm, s_ln, e_ln, label), f"{proj}\0{path}"):
                    continue
                if total_admitted >= max_chunks:
                    truncated = True
                    break
                total_admitted += 1
                ordinal += 1
                code = str(payload.get("code") or "")
                vec = _unit_vec(row.vector)
                fidx = pnorm_to_idx[pnorm]
                if vec is not None:
                    vec_rows.append(vec)
                    vec_file_idxs.append(fidx)
                if stream_test_tokens:
                    lang = str(payload.get("language") or "")
                    norm_lang = normalize_language(lang, path=path)
                    # A Python test chunk split mid-docstring has an odd triple-quote count;
                    # fall back to single-line comment/string stripping so the closing """
                    # cannot blank real test code after it.
                    if norm_lang == "python" and (
                        code.count('"""') % 2 == 1 or code.count("'''") % 2 == 1
                    ):
                        stripped_code = "\n".join(
                            re.sub(r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|#.*)""", " ", ln)
                            for ln in code.splitlines()
                        )
                    else:
                        stripped_code = strip_comments_and_strings(code, norm_lang)
                    for m in _TOKEN_RE.finditer(stripped_code):
                        tok = m.group(1)
                        token_to_files.setdefault(tok, set()).add(fidx)
                    # Keep quoted API route strings from raw code so HTTP-tested routes count as covered.
                    for rm in re.finditer(r"""["'](/[A-Za-z0-9_./{}-]{3,120})["']""", code):
                        token_to_files.setdefault(rm.group(1), set()).add(fidx)
                else:
                    lang = str(payload.get("language") or "")
                    chunks_by_pnorm.setdefault(pnorm, []).append(
                        (s_ln, e_ln, ordinal, lang, code, vec)
                    )
            if offset is None:
                break

    return chunks_by_pnorm, token_to_files, file_paths, vec_rows, vec_file_idxs, truncated


def _run_test_gaps_once(
    *,
    owner_user_id: str,
    project: str,
    path_glob: str | None,
    min_lines: int,
    semantic_threshold: float,
    max_results: int,
    max_prod_chunks: int,
    max_test_chunks: int,
    exclude_globs: Sequence[str],
    test_globs: Sequence[str] | None,
    session_factory: Callable[[], Any],
    scope_opener: Callable[..., Any],
) -> TestGapResult:
    scope = scope_opener(owner_user_id, project, allow_ancestor=True)
    resolved_scope = scope.project if scope.resolved_ancestor else None
    resolved_prefix = scope.path_prefix if scope.resolved_ancestor else None
    if not scope.allowed:
        return TestGapResult(
            scope_snapshot_state=scope.decision.scope_snapshot_state,
            active_index_job_id=scope.decision.active_job_id,
            recovery_required=scope.decision.recovery_required,
            resolved_scope=resolved_scope,
            resolved_path_prefix=resolved_prefix,
            notice="Code scope is temporarily withheld while indexing or awaiting recovery.",
        )

    catalog_files = _load_deduped_catalog_files(
        session_factory,
        owner_user_id=owner_user_id,
        aliases=scope.aliases,
        case_sensitive=scope.case_sensitive,
    )
    if not catalog_files:
        scope.guard.finish()
        return TestGapResult(
            resolved_scope=resolved_scope,
            resolved_path_prefix=resolved_prefix,
            notice="No live indexed code files found for this scope.",
        )

    test_entries: list[_CatalogFileEntry] = []
    prod_target_entries: list[_CatalogFileEntry] = []
    prod_sibling_entries: list[_CatalogFileEntry] = []

    for entry in catalog_files:
        if is_excluded(entry.display_path, exclude_globs, case_sensitive=scope.case_sensitive):
            continue
        if not is_source_code_path(entry.display_path):
            continue
        if is_test_path(entry.display_path, test_globs=test_globs, case_sensitive=scope.case_sensitive):
            if not is_fixture_or_helper_path(entry.display_path):
                test_entries.append(entry)
            continue
        if is_fixture_or_helper_path(entry.display_path):
            continue
        if _matches_prefix_and_glob(
            entry.display_path,
            path_prefix=scope.path_prefix,
            path_glob=path_glob,
            case_sensitive=scope.case_sensitive,
        ):
            prod_target_entries.append(entry)
        else:
            prod_sibling_entries.append(entry)

    if not test_entries:
        scope.guard.finish()
        return TestGapResult(
            prod_files_scanned=0,
            test_files_count=0,
            resolved_scope=resolved_scope,
            resolved_path_prefix=resolved_prefix,
            notice=(
                "No test files matched the default test patterns in this scope; pass "
                "`test_globs` if this repository uses custom test file locations."
            ),
        )
    if not prod_target_entries:
        scope.guard.finish()
        return TestGapResult(
            test_files_count=len(test_entries),
            resolved_scope=resolved_scope,
            resolved_path_prefix=resolved_prefix,
            notice="No eligible production source files matched the requested scope/path_glob.",
        )

    # Select whole production files up to max_prod_chunks (prioritizing recently changed & larger).
    prod_target_entries.sort(
        key=lambda e: (
            e.recency or datetime.min,
            e.chunk_count,
            e.display_path,
        ),
        reverse=True,
    )
    selected_prod: list[_CatalogFileEntry] = []
    prod_budget = 0
    prod_truncated = False
    for e in prod_target_entries:
        if selected_prod and prod_budget + e.chunk_count > max_prod_chunks:
            prod_truncated = True
            break
        selected_prod.append(e)
        prod_budget += e.chunk_count

    # Narrow path_glob helper: pull same-directory sibling prod files for template lookup
    # (keyed by normalized pnorm parent dir so Windows mixed-case dirs match!).
    template_only_pnorms: set[str] = set()
    if len(selected_prod) < 5 and prod_budget < max_prod_chunks and prod_sibling_entries:
        target_dirs = {
            str(PurePosixPath(e.pnorm).parent) for e in selected_prod
        }
        same_dir_siblings = [
            e for e in prod_sibling_entries
            if str(PurePosixPath(e.pnorm).parent) in target_dirs
        ]
        same_dir_siblings.sort(key=lambda e: (-e.chunk_count, e.display_path))
        for sib in same_dir_siblings[:20]:
            if prod_budget + sib.chunk_count > max_prod_chunks:
                continue
            selected_prod.append(sib)
            template_only_pnorms.add(sib.pnorm)
            prod_budget += sib.chunk_count

    # Prioritize test files sharing stem/directory tokens with selected prod files!
    prod_tokens: set[str] = set()
    for e in selected_prod:
        prod_tokens.update(_stem_tokens(e.display_path))
    test_entries.sort(
        key=lambda e: (
            len(_stem_tokens(e.display_path) & prod_tokens),
            e.recency or datetime.min,
            e.display_path,
        ),
        reverse=True,
    )

    # Scroll T (streaming tokens + vectors) and P (full file chunks for AST/symbol extraction).
    _, test_tok_to_files, test_file_paths, test_vecs, test_vec_file_idxs, tests_truncated = (
        _scroll_files_with_vectors(
            scope, test_entries, max_chunks=max_test_chunks, stream_test_tokens=True,
        )
    )
    prod_chunks_by_pnorm, _, _, _, _, prod_scroll_trunc = _scroll_files_with_vectors(
        scope, selected_prod, max_chunks=max_prod_chunks, stream_test_tokens=False,
    )
    # Call guard.finish() right after final scroll (never inside finally where it masks errors).
    scope.guard.finish()

    truncated = bool(prod_truncated or prod_scroll_trunc or tests_truncated)
    prod_chunks_scanned = sum(len(v) for v in prod_chunks_by_pnorm.values())
    actual_prod_files_scanned = sum(1 for p in prod_chunks_by_pnorm if p not in template_only_pnorms)
    if not test_vecs:
        return TestGapResult(
            prod_files_scanned=actual_prod_files_scanned,
            test_files_count=len(test_entries),
            test_chunks_scanned=0,
            prod_chunks_scanned=prod_chunks_scanned,
            truncated=truncated,
            tests_truncated=tests_truncated,
            resolved_scope=resolved_scope,
            resolved_path_prefix=resolved_prefix,
            notice="Test files had no dense vectors in Qdrant; re-index tests and retry.",
        )

    dim = int(test_vecs[0].size)
    aligned_test_pairs = [
        (v, fidx) for v, fidx in zip(test_vecs, test_vec_file_idxs) if v.size == dim
    ]
    test_mat = np.stack([v for v, _ in aligned_test_pairs], axis=0)
    test_mat_file_idxs = [fidx for _, fidx in aligned_test_pairs]

    # Analyze each scrolled production file: symbols, lexical coverage, representative vectors.
    entry_by_pnorm = {e.pnorm: e for e in selected_prod}
    # Per-symbol records:
    # (pnorm, display_path, lang, sym, rep_vec, is_template_only, recency, covering_tests)
    tested_records: list[tuple[str, str, str, SymbolDef, np.ndarray, set[str]]] = []
    untested_records: list[tuple[str, str, str, SymbolDef, np.ndarray | None, datetime | None]] = []
    file_tested_counts: dict[str, int] = {}
    file_covering_tests: dict[str, set[str]] = {}

    for pnorm, chunk_tuples in prod_chunks_by_pnorm.items():
        entry = entry_by_pnorm[pnorm]
        is_template_only = pnorm in template_only_pnorms
        lang_hint = next((c[3] for c in chunk_tuples if c[3]), "")
        lang = normalize_language(lang_hint or None, entry.display_path)
        syms = extract_symbols_from_chunks(
            [(s, e, o, code) for s, e, o, _l, code, _v in chunk_tuples],
            language=lang,
            path=entry.display_path,
        )

        # Rust inline #[cfg(test)] tokens (stitched in line order so scroll order never lies).
        inline_rust_test_tokens: set[str] = set()
        rust_cfg_test_line: int | None = None
        if lang == "rust":
            stitched = stitch_chunks_source(
                [(s, e, o, code) for s, e, o, _l, code, _v in chunk_tuples]
            )
            cfg_pos = stitched.find("#[cfg(test)]")
            if cfg_pos != -1:
                rust_cfg_test_line = stitched.count("\n", 0, cfg_pos) + 1
                inline_rust_test_tokens = {m.group(1) for m in _TOKEN_RE.finditer(stitched[cfg_pos:])}

        stem_token = PurePosixPath(entry.display_path).stem
        stem_test_fidxs = test_tok_to_files.get(stem_token, set())
        all_file_sym_names = {
            d.name for d in syms.definitions
            if len(d.name) >= 5
            and d.name.lower() not in STOP_SYMBOL_NAMES
            and not _is_short_generic_word(d.name)
        }

        # First pass: classify each candidate symbol lexically (per-symbol route lookup).
        file_cands: list[tuple[SymbolDef, set[str]]] = []
        for d in syms.definitions:
            if rust_cfg_test_line is not None and d.start_line >= rust_cfg_test_line:
                continue
            if not _is_candidate_symbol(d, min_lines=min_lines):
                continue
            cov_fidxs = set(test_tok_to_files.get(d.name, ()))
            if _is_short_generic_word(d.name) and cov_fidxs:
                # Require test file to also mention file stem or another distinctive symbol.
                peer_fidxs = set(stem_test_fidxs)
                for other_name in all_file_sym_names:
                    if other_name != d.name:
                        peer_fidxs.update(test_tok_to_files.get(other_name, ()))
                cov_fidxs &= peer_fidxs
            cov_paths = {test_file_paths[i] for i in cov_fidxs}
            if d.name in inline_rust_test_tokens:
                cov_paths.add(entry.display_path)
            for rt in d.routes:
                for fidx in test_tok_to_files.get(rt, ()):
                    cov_paths.add(test_file_paths[fidx])
            file_cands.append((d, cov_paths))

        file_has_covered_public = any(
            cov and not d.name.startswith("_") for d, cov in file_cands
        )

        # Map each symbol to its overlapping chunk's dense vector.
        def _vec_for_sym(sym_obj: SymbolDef) -> np.ndarray | None:
            best_v: np.ndarray | None = None
            best_overlap = -1
            for s_ln, e_ln, _o, _l, _c, vec in chunk_tuples:
                if vec is None or vec.size != dim:
                    continue
                overlap = min(e_ln, sym_obj.end_line) - max(s_ln, sym_obj.start_line)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_v = vec
            return best_v

        for d, cov_paths in file_cands:
            if cov_paths:
                file_tested_counts[pnorm] = file_tested_counts.get(pnorm, 0) + 1
                file_covering_tests.setdefault(pnorm, set()).update(cov_paths)
                v = _vec_for_sym(d)
                if v is not None:
                    tested_records.append((pnorm, entry.display_path, lang, d, v, cov_paths))
            else:
                if is_template_only:
                    continue
                # Skip private `_helper` called internally inside an already-tested file.
                if (
                    d.name.startswith("_")
                    and file_has_covered_public
                    and syms.has_same_file_reference(d)
                ):
                    continue
                untested_records.append((
                    pnorm, entry.display_path, lang, d, _vec_for_sym(d), entry.recency,
                ))

    # Semantic gate: tiled P_untested @ T.T
    vec_untested_idxs = [i for i, rec in enumerate(untested_records) if rec[4] is not None]
    if vec_untested_idxs:
        u_mat = np.stack([untested_records[i][4] for i in vec_untested_idxs], axis=0)  # type: ignore[arg-type]
        max_t_sims, argmax_t_idxs = _tiled_max_sim(u_mat, test_mat)
    else:
        max_t_sims = np.empty(0, dtype=np.float32)
        argmax_t_idxs = np.empty(0, dtype=np.int32)

    sem_by_u_idx: dict[int, tuple[float, str]] = {}
    for pos, u_idx in enumerate(vec_untested_idxs):
        sim_val = float(max_t_sims[pos])
        t_pos = int(argmax_t_idxs[pos])
        t_path = test_file_paths[test_mat_file_idxs[t_pos]] if t_pos >= 0 else ""
        sem_by_u_idx[u_idx] = (sim_val, t_path)

    gap_items: list[tuple[str, str, str, SymbolDef, np.ndarray | None, float, str, datetime | None]] = []
    for u_idx, (pnorm, dpath, lang, sym, vec, recency) in enumerate(untested_records):
        max_t_sim, nearest_test = sem_by_u_idx.get(u_idx, (0.0, ""))
        if max_t_sim >= semantic_threshold:
            file_tested_counts[pnorm] = file_tested_counts.get(pnorm, 0) + 1
            if nearest_test:
                file_covering_tests.setdefault(pnorm, set()).add(nearest_test)
            continue
        gap_items.append((pnorm, dpath, lang, sym, vec, max_t_sim, nearest_test, recency))

    # Template recommender: assign same-file existing tests FIRST (even if tested_records
    # is empty or gap vec is None), then tiled P_gap @ P_tested.T for remaining gaps.
    templates_by_gap: dict[int, dict[str, Any]] = {}
    for g_idx, item in enumerate(gap_items):
        same_file_tests = sorted(file_covering_tests.get(item[0], ()))[:3]
        if same_file_tests:
            templates_by_gap[g_idx] = {
                "reason": "same_file_existing_tests",
                "sibling_path": item[1],
                "sibling_symbol": "",
                "similarity": 1.0,
                "test_files": same_file_tests,
            }

    if gap_items and tested_records:
        tested_mat = np.stack([r[4] for r in tested_records], axis=0)
        gap_vec_idxs = [
            i for i, item in enumerate(gap_items)
            if i not in templates_by_gap and item[4] is not None
        ]
        if gap_vec_idxs:
            g_mat = np.stack([gap_items[i][4] for i in gap_vec_idxs], axis=0)  # type: ignore[arg-type]
            for start in range(0, len(gap_vec_idxs), _MATMUL_TILE_ROWS):
                end = min(len(gap_vec_idxs), start + _MATMUL_TILE_ROWS)
                block = g_mat[start:end] @ tested_mat.T
                for local_r in range(end - start):
                    g_idx = gap_vec_idxs[start + local_r]
                    g_lang = gap_items[g_idx][2]
                    row_sims = block[local_r]
                    best_j = -1
                    best_s = TEMPLATE_MIN_SIM - 1e-6
                    for j, trec in enumerate(tested_records):
                        if trec[2] != g_lang:
                            continue
                        sv = float(row_sims[j])
                        if sv > best_s:
                            best_s = sv
                            best_j = j
                    if best_j >= 0:
                        trec = tested_records[best_j]
                        templates_by_gap[g_idx] = {
                            "reason": "nearest_tested_sibling",
                            "sibling_path": trec[1],
                            "sibling_symbol": trec[3].name,
                            "sibling_lines": f"{trec[3].start_line}-{trec[3].end_line}",
                            "similarity": round(best_s, 4),
                            "test_files": sorted(trec[5])[:3],
                        }

    # Roll up gaps by file so one huge untested file never monopolizes max_results.
    by_file: dict[str, dict[str, Any]] = {}
    recent_cutoff = max(
        (e.recency for e in selected_prod if e.recency is not None),
        default=None,
    )
    for g_idx, (pnorm, dpath, lang, sym, _vec, max_t_sim, nearest_test, recency) in enumerate(gap_items):
        span = max(1, sym.end_line - sym.start_line + 1)
        is_recent = recent_cutoff is not None and recency is not None and (recent_cutoff - recency).days <= 14
        sym_risk = span * (1.0 - max(0.0, max_t_sim)) * (1.25 if is_recent else 1.0)
        frec = by_file.setdefault(pnorm, {
            "path": dpath,
            "language": lang,
            "risk_score": 0.0,
            "tested_symbol_count": file_tested_counts.get(pnorm, 0),
            "untested_symbol_count": 0,
            "max_test_similarity": 0.0,
            "nearest_test_file": nearest_test,
            "recommended_template": None,
            "untested_symbols": [],
        })
        frec["risk_score"] += sym_risk
        frec["untested_symbol_count"] += 1
        if max_t_sim > frec["max_test_similarity"]:
            frec["max_test_similarity"] = max_t_sim
            if nearest_test:
                frec["nearest_test_file"] = nearest_test
        cand_tpl = templates_by_gap.get(g_idx)
        if cand_tpl is not None:
            cur_tpl = frec["recommended_template"]
            if cur_tpl is None or float(cand_tpl.get("similarity", 0.0)) > float(cur_tpl.get("similarity", 0.0)):
                frec["recommended_template"] = cand_tpl
        frec["untested_symbols"].append({
            "name": sym.name,
            "kind": sym.kind,
            "lines": f"{sym.start_line}-{sym.end_line}",
            "line_count": span,
            "max_test_similarity": round(max(0.0, max_t_sim), 4),
            "nearest_test_file": nearest_test,
        })

    ranked_files = sorted(by_file.values(), key=lambda f: (-f["risk_score"], f["path"]))
    for frec in ranked_files:
        frec["risk_score"] = round(frec["risk_score"], 2)
        frec["max_test_similarity"] = round(frec["max_test_similarity"], 4)
        frec["untested_symbols"].sort(key=lambda s: (-s["line_count"], s["name"]))
        frec["untested_symbols"] = frec["untested_symbols"][:8]

    notice = None
    if truncated:
        parts = []
        if prod_truncated or prod_scroll_trunc:
            parts.append(f"production chunks capped at {max_prod_chunks}")
        if tests_truncated:
            parts.append(f"test chunks capped at {max_test_chunks} (some tests may not be scanned)")
        notice = "Partial scan (" + "; ".join(parts) + "). Pass `path_glob` to narrow."

    return TestGapResult(
        gaps=ranked_files[:max_results],
        prod_files_scanned=actual_prod_files_scanned,
        test_files_count=len(test_entries),
        test_chunks_scanned=len(aligned_test_pairs),
        prod_chunks_scanned=prod_chunks_scanned,
        truncated=truncated,
        tests_truncated=tests_truncated,
        resolved_scope=resolved_scope,
        resolved_path_prefix=resolved_prefix,
        notice=notice,
    )


def find_untested_code(
    *,
    owner_user_id: str,
    project: str,
    path_glob: str | None = None,
    min_lines: int = DEFAULT_MIN_LINES,
    semantic_threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
    max_results: int = 20,
    max_prod_chunks: int = DEFAULT_MAX_PROD_CHUNKS,
    max_test_chunks: int = DEFAULT_MAX_TEST_CHUNKS,
    exclude_globs: Sequence[str] | None = None,
    test_globs: Sequence[str] | None = None,
    session_factory: Callable[[], Any] = get_db_session,
    scope_opener: Callable[..., Any] = open_guarded_code_scope,
) -> TestGapResult:
    """Public entry point with input validation, server caps, and 1 retry on concurrent writes."""
    if not 0.0 <= semantic_threshold <= 1.0:
        raise ValueError("semantic_threshold must be within [0, 1]")
    if min_lines < 1 or min_lines > 500:
        raise ValueError("min_lines must be between 1 and 500")
    if not 1 <= max_results <= 100:
        raise ValueError("max_results must be between 1 and 100")

    norm_glob = normalize_relative_path(path_glob) if path_glob else None
    # Keep root-anchored gitignore globs (e.g. "/storage/") intact just like find_duplicates.
    eff_exclude = (
        tuple(g.strip().replace("\\", "/") for g in exclude_globs if g and g.strip())
        if exclude_globs is not None else DEFAULT_EXCLUDE_GLOBS
    )
    eff_test_globs = (
        tuple(normalize_relative_path(g) for g in test_globs if g)
        if test_globs else None
    )
    capped_prod = max(50, min(int(max_prod_chunks), SERVER_MAX_PROD_CHUNKS))
    capped_test = max(50, min(int(max_test_chunks), SERVER_MAX_TEST_CHUNKS))

    for attempt in range(2):
        try:
            return _run_test_gaps_once(
                owner_user_id=owner_user_id,
                project=project,
                path_glob=norm_glob,
                min_lines=min_lines,
                semantic_threshold=semantic_threshold,
                max_results=max_results,
                max_prod_chunks=capped_prod,
                max_test_chunks=capped_test,
                exclude_globs=eff_exclude,
                test_globs=eff_test_globs,
                session_factory=session_factory,
                scope_opener=scope_opener,
            )
        except ScopeChangedDuringScan:
            if attempt == 1:
                raise
    return TestGapResult()
