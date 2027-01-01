"""Module 3: Doc–Code Staleness Radar (incremental + on-demand, zero Qdrant scans).

Eliminates false positives from naive semantic doc-code checks by combining:
  1. **Zero-cost no-docs guard**: skips scopes that hold zero live non-conversation
     ``source_kind="doc"`` entries (excluding ``.conversations/`` BEFORE ``LIMIT`` in SQL).
  2. **Race-free scheduling**: executed on ``CodeAnalysisScheduler``'s single worker AFTER
     a settle window / ``JournalBulkIndexQueue`` idle check, with its own dedicated
     ``KIND_DOC_STALENESS`` watermark and atomic ``apply_doc_staleness_run`` commit.
  3. **Exact path & symbol anchors**:
     - Extracts symbols/routes/config keys via pure-Python ``core/code_kb/symbols.py``
       (immune to chunk-boundary shifts and Java/Go/Rust/C++/CUDA regex gaps).
     - Subtracts symbols moved to another changed file in the same commit.
     - Queries ``journal_fts.search_body_phrases`` over ``{summary body}`` (never ``title``)
       and verifies exact path / route / whole-identifier regex boundaries on
       ``JournalChunk.content`` (skipping ``chunk_index == 0`` summary headers).
     - Requires code-reference context (backticks / call ``(`` / member ``.``) for plain
       English identifiers without ``_`` or multi-humped CamelCase.
     - Excludes append-only archival docs (``journal.md``, ``docs/archive/``, ``CHANGELOG.md``,
       ``.conversations/``) by default.
  4. **On-demand ``scan_doc_staleness``**:
     Verifies inline backticked file paths in live docs against O(1) SQLite ``IndexCatalog``
     live/deleted sets (unioning ``live_code_paths``, ``live_doc_paths``, ``live_dirs``,
     and ``indexed_code_extensions``) with zero Qdrant scroll.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any, Callable, Sequence

from sqlalchemy import func, or_

from app.services.code_kb.analysis_store import (
    KIND_DOC_STALENESS,
    KIND_DUPLICATES,
    CodeAnalysisStore,
)
from app.services.code_kb.duplicates import ScanGuard, UNGUARDED, _SpanClaims
from app.services.code_kb.vector_store import CodeVectorStore
from app.services.journal import fts as journal_fts
from app.services.scope_paths import (
    canonicalize_scope_path,
    has_dot_directory_segment,
    stored_relative_path_identity,
)
from core.code_kb.duplicate_rollup import DEFAULT_EXCLUDE_GLOBS, is_excluded
from core.code_kb.symbols import extract_symbols_from_chunks
from core.db.database import get_db_session
from core.db.models import IndexCatalog, JournalChunk, JournalEntry, JournalProject

logger = logging.getLogger("code_kb.doc_staleness")

ARCHIVE_DOC_BASENAMES: frozenset[str] = frozenset({
    "journal.md", "changelog.md", "changes.md", "history.md",
})
ARCHIVE_DIR_PREFIXES: tuple[str, ...] = (
    "docs/archive/", "archive/", ".conversations/",
)
KNOWN_CODE_EXTENSIONS: frozenset[str] = frozenset({
    ".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts",
    ".go", ".rs", ".java", ".kt", ".scala", ".c", ".h", ".cc", ".cpp", ".cxx",
    ".hpp", ".hh", ".hxx", ".cu", ".cuh", ".cs", ".rb", ".php", ".swift", ".sh",
    ".bash", ".ps1", ".sql", ".proto", ".yaml", ".yml", ".toml",
})

MAX_INCREMENTAL_FILES = 200
MAX_FIRST_SEED_FILES = 200
MAX_DOCS_ON_DEMAND = 80
SUMMARY_STALE_DOCS = 3
_SCROLL_PAGE = 500
_PAYLOAD_FIELDS = ["path", "language", "start_line", "end_line", "label", "project", "code"]
_INLINE_CODE_RE = re.compile(r"`([^`\n]{3,200})`")
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_CAMEL_RE = re.compile(r"[a-z][A-Z]")


@dataclass(frozen=True)
class StaleDocFinding:
    doc_title: str
    entry_id: str
    heading: str
    code_path: str
    missing_refs: tuple[str, ...]
    confidence: str  # "confirmed_deleted" | "removed_symbol" | "missing_from_index"
    excerpt: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "doc_title": self.doc_title,
            "entry_id": self.entry_id,
            "heading": self.heading,
            "code_path": self.code_path,
            "missing_refs": list(self.missing_refs),
            "confidence": self.confidence,
            **({"excerpt": self.excerpt} if self.excerpt else {}),
        }


@dataclass
class DocStalenessResult:
    findings: list[StaleDocFinding] = field(default_factory=list)
    checked_code_files: int = 0
    checked_docs: int = 0
    skipped_reason: str | None = None
    truncated: bool = False
    notice: str | None = None


def _norm_key(path: str, *, case_sensitive: bool) -> str | None:
    return stored_relative_path_identity(path, case_sensitive=case_sensitive)


def _canonical_safe(slug: str) -> str:
    try:
        return canonicalize_scope_path(slug) or slug
    except ValueError:
        return slug


def is_archival_or_conversation_doc(title: str, *, include_archive: bool = False) -> bool:
    """True for transcripts (``.conversations/``) and append-only historical logs."""
    cleaned = (title or "").replace("\\", "/").lstrip("/")
    if not cleaned:
        return True
    low = cleaned.lower()
    if low.startswith(".conversations/") or has_dot_directory_segment(cleaned):
        return True
    if include_archive:
        return False
    if any(low.startswith(pref) or f"/{pref}" in low for pref in ARCHIVE_DIR_PREFIXES):
        return True
    base = PurePosixPath(low).name
    return base in ARCHIVE_DOC_BASENAMES


def _resolve_journal_projects(
    session: Any,
    *,
    owner_user_id: str,
    canonical_project: str,
    aliases: Sequence[str],
    case_sensitive: bool,
) -> tuple[list[int], list[str]]:
    alias_norm = {
        (_canonical_safe(a) if case_sensitive else _canonical_safe(a).casefold())
        for a in (canonical_project, *aliases) if a
    }
    proj_query = session.query(JournalProject.project_id, JournalProject.slug)
    if owner_user_id:
        proj_query = proj_query.filter(JournalProject.owner_user_id == owner_user_id)
    else:
        proj_query = proj_query.filter(
            or_(JournalProject.owner_user_id == "", JournalProject.owner_user_id.is_(None))
        )
    rows = proj_query.all()
    pids: list[int] = []
    slugs: list[str] = []
    for pid, slug in rows:
        norm = _canonical_safe(slug)
        key = norm if case_sensitive else norm.casefold()
        if key in alias_norm:
            pids.append(pid)
            slugs.append(slug)
    return pids, slugs


def has_non_conversation_docs(
    session_factory: Callable[[], Any],
    *,
    owner_user_id: str,
    project: str,
    aliases: Sequence[str],
    case_sensitive: bool = True,
) -> bool:
    """Fast SQL guard excluding ``.conversations/`` BEFORE LIMIT so doc-less repos cost 0."""
    canonical = _canonical_safe(project)
    with session_factory() as session:
        pids, _slugs = _resolve_journal_projects(
            session, owner_user_id=owner_user_id, canonical_project=canonical,
            aliases=aliases, case_sensitive=case_sensitive,
        )
        if not pids:
            return False
        norm_title_sql = func.lower(func.replace(func.ltrim(JournalEntry.title, "/"), "\\", "/"))
        rows = session.query(JournalEntry.title).filter(
            JournalEntry.project_id.in_(pids),
            JournalEntry.source_kind == "doc",
            JournalEntry.deleted_at.is_(None),
            JournalEntry.title.isnot(None),
            ~norm_title_sql.like(".conversations/%"),
        ).limit(25).all()
        if any(not is_archival_or_conversation_doc(t) for (t,) in rows):
            return True
        if len(rows) < 25:
            return False
        # Fallback if the first 25 were all dot-dirs/archives.
        more = session.query(JournalEntry.title).filter(
            JournalEntry.project_id.in_(pids),
            JournalEntry.source_kind == "doc",
            JournalEntry.deleted_at.is_(None),
            JournalEntry.title.isnot(None),
            ~norm_title_sql.like(".conversations/%"),
        ).offset(25).limit(200).all()
        return any(not is_archival_or_conversation_doc(t) for (t,) in more)


def _match_path_in_text(rel_path: str, text: str, *, case_sensitive: bool) -> bool:
    flags = 0 if case_sensitive else re.IGNORECASE
    pat = (
        r"(?:^|(?<=[\s`\"'(\[{:,;]))(?:\./)?"
        + re.escape(rel_path)
        + r"(?=$|[\s`\"')\]}:,;#?])"
    )
    return re.search(pat, text, flags=flags) is not None


def _match_route_in_text(route: str, text: str) -> bool:
    if len(route) < 6 and route.count("/") < 2:
        return False
    pat = r"(?:^|(?<=[\s`\"'(\[{]))" + re.escape(route) + r"(?=$|[\s`\"')\]}:,?])"
    return re.search(pat, text) is not None


def _is_plain_english_word(symbol: str) -> bool:
    return "_" not in symbol and _CAMEL_RE.search(symbol) is None


def _match_symbol_in_text(symbol: str, text: str) -> bool:
    if _is_plain_english_word(symbol):
        # Plain single-case word (e.g. `Document`, `Schedule`): require explicit code context.
        code_pat = (
            r"(?:`" + re.escape(symbol) + r"`"
            r"|(?<![A-Za-z0-9_-])" + re.escape(symbol) + r"\s*\("
            r"|(?:\.|::)" + re.escape(symbol) + r"(?![A-Za-z0-9_-])"
            r"|(?<![A-Za-z0-9_-])" + re.escape(symbol) + r"(?:\.|::))"
        )
        return re.search(code_pat, text) is not None
    pat = r"(?<![A-Za-z0-9_-])" + re.escape(symbol) + r"(?![A-Za-z0-9_-])"
    return re.search(pat, text) is not None


def _scroll_code_file_symbols(
    vector_store: CodeVectorStore,
    *,
    owner_user_id: str,
    aliases: Sequence[str],
    paths: Sequence[str],
    case_sensitive: bool,
    guard: ScanGuard,
) -> dict[str, list[str]]:
    """Scroll chunks (NO vectors) of ``paths`` and extract sorted symbol snapshots."""
    path_list = [
        p for p in dict.fromkeys(paths)
        if p and not is_excluded(p, DEFAULT_EXCLUDE_GLOBS, case_sensitive=case_sensitive)
    ][:MAX_INCREMENTAL_FILES]
    if not path_list:
        return {}
    store = vector_store.store
    by_path: dict[str, tuple[str, list[tuple[int, int, int, str]]]] = {}
    claims = _SpanClaims()
    ordinal = 0

    for start in range(0, len(path_list), 200):
        group = path_list[start:start + 200]
        qf = store._build_filter({
            "owner_user_id": owner_user_id,
            "project": aliases[0] if len(aliases) == 1 else list(aliases),
            "path": group,
        })
        offset: Any = None
        while True:
            with guard.batch():
                rows, offset = store.client.scroll(
                    vector_store.collection_name,
                    scroll_filter=qf,
                    limit=_SCROLL_PAGE,
                    offset=offset,
                    with_payload=_PAYLOAD_FIELDS,
                    with_vectors=False,
                )
            for row in rows:
                payload = row.payload or {}
                path = str(payload.get("path") or "")
                if not path:
                    continue
                start_line = int(payload.get("start_line") or 0)
                end_line = int(payload.get("end_line") or 0)
                label = str(payload.get("label") or "")
                proj = str(payload.get("project") or "")
                pnorm = _norm_key(path, case_sensitive=case_sensitive)
                if not pnorm:
                    continue
                if not claims.admit((pnorm, start_line, end_line, label), proj):
                    continue
                lang = str(payload.get("language") or "")
                code = str(payload.get("code") or "")
                ordinal += 1
                entry = by_path.setdefault(path, (lang, []))
                entry[1].append((start_line, end_line, ordinal, code))
            if offset is None:
                break
    guard.finish()

    # Initialize every queried path to [] so a file edited down to 0 chunks still diffs
    # its removed symbols and updates its snapshot cleanly.
    out: dict[str, list[str]] = {p: [] for p in path_list}
    for path, (lang, chunks) in by_path.items():
        syms = extract_symbols_from_chunks(chunks, language=lang or None, path=path)
        out[path] = syms.snapshot_symbols()
    return out


def summarize_doc_staleness(findings: Sequence[StaleDocFinding]) -> str | None:
    if not findings:
        return None
    n = len(findings)
    lines = [
        f"[Doc staleness] {n} project doc{'s' if n != 1 else ''} may be out of date "
        "after recent code changes:"
    ]
    for f in findings[:SUMMARY_STALE_DOCS]:
        sec = f" [{f.heading}]" if f.heading else ""
        refs = ", ".join(f.missing_refs[:4])
        lines.append(
            f"- {f.doc_title}{sec} still references removed {refs} "
            f"(code: {f.code_path})"
        )
    if n > SUMMARY_STALE_DOCS:
        lines.append(f"... {n - SUMMARY_STALE_DOCS} more (see POST /api/code/doc-staleness)")
    return "\n".join(lines)


def detect_doc_staleness(
    *,
    vector_store: CodeVectorStore,
    store: CodeAnalysisStore,
    owner_user_id: str,
    project: str,
    aliases: Sequence[str],
    session_factory: Callable[[], Any] = get_db_session,
    case_sensitive: bool = True,
    guard: ScanGuard = UNGUARDED,
    still_valid: Callable[[], bool] | None = None,
    now: datetime,
) -> DocStalenessResult:
    """Incremental doc–code staleness check using its own ``KIND_DOC_STALENESS`` watermark."""
    result = DocStalenessResult()
    if not has_non_conversation_docs(
        session_factory,
        owner_user_id=owner_user_id,
        project=project,
        aliases=aliases,
        case_sensitive=case_sensitive,
    ):
        result.skipped_reason = "no_project_docs"
        return result

    doc_state = store.get_state(owner_user_id, project, kind=KIND_DOC_STALENESS)
    since = doc_state.watermark if doc_state is not None else None

    changes = store.changed_files(owner_user_id, aliases, since)
    if not changes:
        result.skipped_reason = "no_changes"
        return result

    # Brand-new huge repo: lazily advance watermark without snapshotting hundreds of files.
    if doc_state is None and since is None and len(changes.changed) > MAX_FIRST_SEED_FILES:
        if still_valid is not None and not still_valid():
            result.skipped_reason = "doc_epoch_changed"
            return result
        store.apply_doc_staleness_run(
            owner_user_id, project, updated_snapshots={}, removed_paths=(),
            watermark=changes.newest, summary=None, now=now, case_sensitive=case_sensitive,
        )
        result.skipped_reason = "initial_seed_deferred"
        return result

    # Order changed paths earliest-first when timestamps are available so >MAX_INCREMENTAL_FILES
    # advances the watermark only through processed files (without skipping snapshots).
    eligible_changed = [
        p for p in dict.fromkeys(changes.changed)
        if p and not is_excluded(p, DEFAULT_EXCLUDE_GLOBS, case_sensitive=case_sensitive)
    ]
    effective_watermark = changes.newest
    if len(eligible_changed) > MAX_INCREMENTAL_FILES:
        stamp_map = dict(changes.changed_stamps)
        if stamp_map:
            eligible_changed.sort(key=lambda p: (stamp_map.get(p) or now, p))
        batch_changed = eligible_changed[:MAX_INCREMENTAL_FILES]
        first_unprocessed = eligible_changed[MAX_INCREMENTAL_FILES]
        unprocessed_ts = stamp_map.get(first_unprocessed)
        batch_ts = [stamp_map[p] for p in batch_changed if p in stamp_map]
        if batch_ts and unprocessed_ts is not None:
            older_ts = [ts for ts in batch_ts if ts < unprocessed_ts]
            if older_ts:
                # Advance strictly before the unprocessed timestamp so the next run picks up the rest.
                effective_watermark = max(older_ts)
                batch_changed = [p for p in batch_changed if stamp_map.get(p, unprocessed_ts) <= effective_watermark]
        result.truncated = True
    else:
        batch_changed = eligible_changed

    # When rolling back watermark strictly below changes.newest, only process removals at or
    # before effective_watermark so newer deletions keep their snapshots for the next run.
    batch_removed = list(changes.removed)
    if effective_watermark is not None and changes.newest is not None and effective_watermark < changes.newest:
        rem_stamp_map = dict(changes.removed_stamps)
        if rem_stamp_map:
            batch_removed = [
                p for p in batch_removed
                if p not in rem_stamp_map or rem_stamp_map[p] <= effective_watermark
            ]

    current_snapshots = _scroll_code_file_symbols(
        vector_store,
        owner_user_id=owner_user_id,
        aliases=aliases,
        paths=batch_changed,
        case_sensitive=case_sensitive,
        guard=guard,
    )
    result.checked_code_files = len(current_snapshots) + len(batch_removed)

    touched_paths = [*batch_changed, *batch_removed]
    prior_snapshots = store.get_file_snapshots(
        owner_user_id, project, touched_paths, case_sensitive=case_sensitive,
    )

    # Same-commit symbol move suppression: a symbol moved from a.py to b.py is NOT removed!
    all_current_symbols: set[str] = set()
    for syms in current_snapshots.values():
        all_current_symbols.update(syms)

    # Map code_path -> (path_anchors, symbol_anchors)
    anchors_by_code: dict[str, tuple[list[str], list[str]]] = {}
    for rem_path in batch_removed:
        if is_excluded(rem_path, DEFAULT_EXCLUDE_GLOBS, case_sensitive=case_sensitive):
            continue
        pnorm = _norm_key(rem_path, case_sensitive=case_sensitive)
        removed_syms = [
            s for s in (prior_snapshots.get(pnorm, ()) if pnorm else ())
            if s not in all_current_symbols
        ]
        anchors_by_code[rem_path] = ([rem_path], removed_syms)

    for ch_path, cur_syms in current_snapshots.items():
        pnorm = _norm_key(ch_path, case_sensitive=case_sensitive)
        prior = prior_snapshots.get(pnorm) if pnorm else None
        if prior is None:
            continue  # first snapshot of this file: record baseline, emit 0 alerts
        removed_syms = [
            s for s in prior
            if s not in cur_syms and s not in all_current_symbols
        ]
        if removed_syms:
            anchors_by_code[ch_path] = ([], removed_syms)

    # Prioritize exact deleted file path anchors ahead of symbol anchors.
    all_phrases: list[str] = []
    for path_anchors, _sym_anchors in anchors_by_code.values():
        all_phrases.extend(path_anchors)
    for _path_anchors, sym_anchors in anchors_by_code.values():
        all_phrases.extend(sym_anchors)

    findings: list[StaleDocFinding] = []
    if all_phrases:
        canonical = _canonical_safe(project)
        with session_factory() as session:
            pids, slugs = _resolve_journal_projects(
                session, owner_user_id=owner_user_id, canonical_project=canonical,
                aliases=aliases, case_sensitive=case_sensitive,
            )
            candidate_entry_ids: list[str] = []
            fts_used = False
            if slugs:
                try:
                    if journal_fts.is_aligned_cached(session):
                        candidate_entry_ids = journal_fts.search_body_phrases(
                            session,
                            all_phrases,
                            owner_user_id=owner_user_id,
                            project_slug=slugs,
                            source_kind="doc",
                            limit=40,
                        )
                        fts_used = True
                except Exception:  # noqa: BLE001 - SQL fallback if FTS unavailable
                    logger.debug("doc_staleness FTS lookup unavailable; using SQL fallback", exc_info=True)

            if fts_used:
                entries = (
                    session.query(JournalEntry).filter(
                        JournalEntry.entry_id.in_(candidate_entry_ids),
                        JournalEntry.deleted_at.is_(None),
                    ).all()
                    if candidate_entry_ids else []
                )
            elif pids:
                norm_title_sql = func.lower(func.replace(func.ltrim(JournalEntry.title, "/"), "\\", "/"))
                entries = session.query(JournalEntry).filter(
                    JournalEntry.project_id.in_(pids),
                    JournalEntry.source_kind == "doc",
                    JournalEntry.deleted_at.is_(None),
                    JournalEntry.title.isnot(None),
                    ~norm_title_sql.like(".conversations/%"),
                ).limit(MAX_DOCS_ON_DEMAND).all()
            else:
                entries = []

            doc_entries = [
                e for e in entries
                if e.title and not is_archival_or_conversation_doc(e.title)
            ]
            result.checked_docs = len(doc_entries)

            # Load body chunks (chunk_index > 0) for exact heading + boundary verification.
            eids = [e.entry_id for e in doc_entries]
            chunks_by_entry: dict[str, list[JournalChunk]] = {}
            if eids:
                chunk_rows = session.query(JournalChunk).filter(
                    JournalChunk.entry_id.in_(eids),
                    JournalChunk.chunk_index > 0,
                ).order_by(JournalChunk.chunk_index.asc()).all()
                for c in chunk_rows:
                    chunks_by_entry.setdefault(c.entry_id, []).append(c)

            for entry in doc_entries:
                body_chunks = chunks_by_entry.get(entry.entry_id) or []
                sections = (
                    [(str(c.heading or ""), str(c.content or "")) for c in body_chunks]
                    if body_chunks else [("", str(entry.body or ""))]
                )
                for code_path, (path_anchors, sym_anchors) in anchors_by_code.items():
                    matched_refs: list[str] = []
                    matched_heading = ""
                    matched_excerpt = ""
                    confidence = "removed_symbol"
                    for heading, text in sections:
                        for pa in path_anchors:
                            if pa not in matched_refs and _match_path_in_text(
                                pa, text, case_sensitive=case_sensitive
                            ):
                                matched_refs.append(pa)
                                confidence = "confirmed_deleted"
                                if not matched_heading:
                                    matched_heading = heading
                                    matched_excerpt = " ".join(text.split())[:160]
                        for sa in sym_anchors:
                            hit = (
                                _match_route_in_text(sa, text)
                                if sa.startswith("/")
                                else _match_symbol_in_text(sa, text)
                            )
                            if hit and sa not in matched_refs:
                                matched_refs.append(sa)
                                if not matched_heading:
                                    matched_heading = heading
                                    matched_excerpt = " ".join(text.split())[:160]
                    if matched_refs:
                        findings.append(StaleDocFinding(
                            doc_title=str(entry.title),
                            entry_id=entry.entry_id,
                            heading=matched_heading,
                            code_path=code_path,
                            missing_refs=tuple(matched_refs[:8]),
                            confidence=confidence,
                            excerpt=matched_excerpt,
                        ))

    findings.sort(
        key=lambda f: (0 if f.confidence == "confirmed_deleted" else 1, -len(f.missing_refs), f.doc_title)
    )
    result.findings = findings

    summary = None
    if findings:
        summary = {
            "text": summarize_doc_staleness(findings),
            "status": "stale_docs_found",
            "count": len(findings),
            "affected_docs": sorted({f.doc_title for f in findings}),
            "findings": [f.to_json() for f in findings[:25]],
        }

    # If a doc job finished while we were scanning, abort BEFORE writing snapshots,
    # advancing watermark, or publishing a stale alert so the immediate retry re-evaluates
    # cleanly against the fresh docs.
    if still_valid is not None and not still_valid():
        result.findings = []
        result.skipped_reason = "doc_epoch_changed"
        return result

    store.apply_doc_staleness_run(
        owner_user_id,
        project,
        updated_snapshots=current_snapshots,
        removed_paths=batch_removed,
        watermark=effective_watermark,
        summary=summary,
        now=now,
        case_sensitive=case_sensitive,
    )
    return result


# ---------------------------------------------------------------------------
# On-demand Doc–Code Staleness Scan (O(1) SQLite IndexCatalog path verification)
# ---------------------------------------------------------------------------

def _iter_inline_backticks_outside_fences(markdown: str) -> list[str]:
    """Extract inline `` `...` `` spans while skipping fenced code blocks (tracking fence
    character and length so 4-backtick outer fences and single-line ```` ```x``` ```` work)."""
    fence_char: str | None = None
    fence_len = 0
    found: list[str] = []
    for line in markdown.replace("\r\n", "\n").split("\n"):
        m = _FENCE_OPEN_RE.match(line)
        if m:
            ticks, rest = m.group(1), m.group(2)
            ch = ticks[0]
            if fence_char is None:
                # Ignore single-line triple-backtick inline spans like ```code``` on one line.
                if rest and ticks in rest:
                    continue
                fence_char, fence_len = ch, len(ticks)
                continue
            if ch == fence_char and len(ticks) >= fence_len and not rest.strip():
                fence_char, fence_len = None, 0
                continue
        if fence_char is not None:
            continue
        for im in _INLINE_CODE_RE.finditer(line):
            found.append(im.group(1).strip())
    return found


def _normalize_doc_path_candidate(raw: str) -> str | None:
    """Clean one backticked token into a plausible repo-relative path, or None."""
    s = raw.strip().strip("\"'()[]{}<>,;")
    if not s or any(ch.isspace() for ch in s):
        return None
    if "://" in s or s.startswith(("/", "~", "../", "..\\", "$", "@", "-")):
        return None
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        return None  # Windows drive letter absolute path
    if any(ch in s for ch in ("*", "?", "<", ">", "{", "}", "|")) or "..." in s:
        return None
    # Strip trailing ::symbol, #L10-L20, :123-456
    s = s.split("::", 1)[0].split("#", 1)[0]
    s = re.sub(r":\d+(?:-\d+)?$", "", s)
    s = s.replace("\\", "/")
    if s.startswith("./"):
        s = s[2:]
    s = s.rstrip("/")
    if not s or ".." in s.split("/"):
        return None
    suffix = PurePosixPath(s).suffix.lower()
    if suffix not in KNOWN_CODE_EXTENSIONS:
        return None
    return s


def scan_doc_staleness(
    *,
    owner_user_id: str,
    project: str,
    aliases: Sequence[str],
    session_factory: Callable[[], Any] = get_db_session,
    case_sensitive: bool = True,
    include_archive: bool = False,
    max_docs: int = MAX_DOCS_ON_DEMAND,
) -> DocStalenessResult:
    """On-demand doc staleness scan against SQLite ``IndexCatalog`` (0 Qdrant queries)."""
    result = DocStalenessResult()
    canonical = _canonical_safe(project)
    scope_list = list(dict.fromkeys([canonical, *aliases]))

    with session_factory() as session:
        code_rows = session.query(IndexCatalog.rel_path, IndexCatalog.deleted_at).filter(
            IndexCatalog.owner_user_id == owner_user_id,
            IndexCatalog.kind == "code",
            IndexCatalog.project.in_(scope_list),
        ).all()
        live_code: set[str] = set()
        deleted_code: set[str] = set()
        for rel_path, deleted_at in code_rows:
            if not rel_path:
                continue
            norm = _norm_key(rel_path, case_sensitive=case_sensitive)
            if not norm:
                continue
            if deleted_at is None:
                live_code.add(norm)
            else:
                deleted_code.add(norm)
        deleted_code -= live_code

        if not live_code:
            result.skipped_reason = "no_indexed_code"
            result.notice = "No live indexed code files found for this scope; doc staleness check skipped."
            return result

        doc_cat_rows = session.query(IndexCatalog.rel_path).filter(
            IndexCatalog.owner_user_id == owner_user_id,
            IndexCatalog.kind == "doc",
            IndexCatalog.project.in_(scope_list),
            IndexCatalog.deleted_at.is_(None),
        ).all()
        live_docs: set[str] = set()
        for (rel_path,) in doc_cat_rows:
            if rel_path:
                norm = _norm_key(rel_path, case_sensitive=case_sensitive)
                if norm:
                    live_docs.add(norm)

        pids, _slugs = _resolve_journal_projects(
            session, owner_user_id=owner_user_id, canonical_project=canonical,
            aliases=aliases, case_sensitive=case_sensitive,
        )
        if not pids:
            result.skipped_reason = "no_project_docs"
            result.notice = "No indexed project documents found for this scope."
            return result

        norm_title_sql = func.lower(func.replace(func.ltrim(JournalEntry.title, "/"), "\\", "/"))
        entries = session.query(JournalEntry).filter(
            JournalEntry.project_id.in_(pids),
            JournalEntry.source_kind == "doc",
            JournalEntry.deleted_at.is_(None),
            JournalEntry.title.isnot(None),
            ~norm_title_sql.like(".conversations/%"),
        ).order_by(JournalEntry.updated_at.desc()).limit(max_docs * 2).all()

        for e in entries:
            if e.title:
                norm = _norm_key(e.title, case_sensitive=case_sensitive)
                if norm:
                    live_docs.add(norm)

        live_all = live_code | live_docs
        live_dirs: set[str] = set()
        known_top_dirs: set[str] = set()
        indexed_exts: set[str] = set()
        for p in live_all:
            parts = p.split("/")
            if len(parts) > 1:
                known_top_dirs.add(parts[0])
                for i in range(1, len(parts)):
                    live_dirs.add("/".join(parts[:i]))
        for p in live_code:
            suf = PurePosixPath(p).suffix.lower()
            if suf in KNOWN_CODE_EXTENSIONS:
                indexed_exts.add(suf)

        doc_entries = [
            e for e in entries
            if e.title and not is_archival_or_conversation_doc(e.title, include_archive=include_archive)
        ][:max_docs]
        result.checked_docs = len(doc_entries)
        result.checked_code_files = len(live_code)

        for entry in doc_entries:
            candidates = _iter_inline_backticks_outside_fences(str(entry.body or ""))
            confirmed: list[str] = []
            missing: list[str] = []
            seen_cand: set[str] = set()
            for raw in candidates:
                cand = _normalize_doc_path_candidate(raw)
                if not cand:
                    continue
                if is_excluded(cand, DEFAULT_EXCLUDE_GLOBS, case_sensitive=case_sensitive):
                    continue
                norm = _norm_key(cand, case_sensitive=case_sensitive)
                if not norm or norm in seen_cand or norm in live_all or norm in live_dirs:
                    continue
                seen_cand.add(norm)
                if norm in deleted_code:
                    confirmed.append(cand)
                elif "/" in norm:
                    top_dir = norm.split("/", 1)[0]
                    ext = PurePosixPath(norm).suffix.lower()
                    if top_dir in known_top_dirs and ext in indexed_exts:
                        missing.append(cand)

            if confirmed:
                result.findings.append(StaleDocFinding(
                    doc_title=str(entry.title),
                    entry_id=entry.entry_id,
                    heading="",
                    code_path=confirmed[0],
                    missing_refs=tuple(confirmed[:8]),
                    confidence="confirmed_deleted",
                ))
            if missing:
                result.findings.append(StaleDocFinding(
                    doc_title=str(entry.title),
                    entry_id=entry.entry_id,
                    heading="",
                    code_path=missing[0],
                    missing_refs=tuple(missing[:8]),
                    confidence="missing_from_index",
                ))

    result.findings.sort(
        key=lambda f: (0 if f.confidence == "confirmed_deleted" else 1, -len(f.missing_refs), f.doc_title)
    )
    return result
