"""Module 2: Proactive Mistake-Memory Guard (deterministic rules + related lesson reminders).

Turns passive ACE Playbook bullets and incident-tagged Journal entries into an automated
post-index immune system with ZERO external LLM calls:
  1. **Deterministic rule tier (0-LLM, 0-rerank, 0 false positives)**:
     Matches ``PlaybookBullet.anti_pattern`` (validated ReDoS-safe regex) scoped by
     ``applies_to`` glob against newly changed code chunks (ignoring pure comment lines
     and minified lines). Emits ``[Mistake guard — rule match]``.
  2. **Semantic + cross-encoder reminder tier**:
     Scores changed code chunks' ALREADY-STORED BGE-M3 dense vectors (``np.float32``,
     never re-embedded) against:
       - live ``PlaybookBullet`` embeddings (same scope + Windows aliases + global ``"*"``,
         suppressing downvoted ``harmful > helpful`` bullets, dimension-guarded), and
       - incident-tagged ``journal_entries`` (resolved via ``JournalProject`` +
         ``journal_fts.search_tag_tokens`` -> indexed ``entry_id`` lookup in
         ``journal_chunks``).
     Candidates above cosine ``0.68`` are verified by the shared cross-encoder
     ``bge-reranker-v2-m3`` with **`query = lesson_text`** (<512 tokens) and
     **`texts = code_chunks`** (<=2040 tokens), passing ``allow_local_start=False`` so
     speculative background checks NEVER cold-start the idle local GPU reranker on `.88`.
     High-confidence hits (>= 0.78 for ``failure_mode``/incidents, >= 0.84 for other
     sections) emit honest ``[Related lesson reminder]`` notices.
  3. **24h per-(file, source_ref) cooldown & stale-alert invalidation**:
     Bypassed when the lesson was updated after ``last_alerted_at`` or when a
     deterministic rule hit upgrades an earlier semantic reminder.
"""
from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from sqlalchemy import func, or_

from app.services.code_kb.analysis_store import (
    KIND_MISTAKE_GUARD,
    CodeAnalysisStore,
)
from app.services.code_kb.duplicates import ScanGuard, UNGUARDED, _SpanClaims
from app.services.code_kb.vector_store import CodeVectorStore
from app.services.journal import fts as journal_fts
from app.services.journal.vector_store import JournalVectorStore
from app.services.scope_paths import canonicalize_scope_path
from core.code_kb.anti_pattern import (
    MAX_LINE_LEN_FOR_SCAN,
    MAX_SCAN_CHARS,
    match_anti_pattern_on_code,
    path_matches_applies_to,
)
from core.code_kb.duplicate_rollup import DEFAULT_EXCLUDE_GLOBS, is_excluded
from core.db.database import get_db_session
from core.db.models import JournalEntry, JournalProject, PlaybookBullet
from core.retrieval.reranker import LocalRerankerStoppedError, VllmReranker

logger = logging.getLogger("code_kb.mistake_guard")

INCIDENT_TAGS: tuple[str, ...] = (
    "bugfix", "incident", "pitfall", "postmortem", "regression", "failure_mode", "p0", "hotfix",
)
NON_DOC_SOURCE_KINDS: tuple[str, ...] = (
    "memory", "handoff", "session_summary", "manual_note",
)

DENSE_PREFILTER_THRESHOLD = 0.68
RERANK_THRESHOLD_INCIDENT = 0.78
RERANK_THRESHOLD_GENERAL = 0.84
COOLDOWN_HOURS = 24
MAX_CHANGED_FILES = 50
MAX_CHANGED_CHUNKS = 400
MAX_JOURNAL_ENTRIES = 120
MAX_CHUNKS_PER_JOURNAL_ENTRY = 4
MAX_RERANK_LESSONS = 4
MAX_CHUNKS_PER_RERANK_LESSON = 4
SUMMARY_MAX_FINDINGS = 2
_SCROLL_PAGE = 500
_CODE_PAYLOAD_FIELDS = ["path", "language", "start_line", "end_line", "label", "project", "code"]
_JOURNAL_PAYLOAD_FIELDS = ["entry_id", "level", "heading", "content"]
# Semantic reminder scores are clamped strictly below 0.999 when stored in cooldown
# history so a deterministic anti_pattern match (1.0) can always upgrade them.
_MAX_STORED_SEMANTIC_SCORE = 0.995


@dataclass(frozen=True)
class _CodeChunk:
    path: str
    language: str
    start_line: int
    end_line: int
    label: str
    code: str
    vector: np.ndarray | None


@dataclass(frozen=True)
class _Lesson:
    source_ref: str       # "playbook:<id>" | "journal:<entry_id>"
    source_kind: str      # "playbook" | "journal"
    section: str          # "failure_mode" | "best_practices" | "incident" | ...
    text: str
    vector: np.ndarray | None
    updated_at: datetime | None
    anti_pattern: str | None = None
    applies_to: str | None = None


@dataclass(frozen=True)
class MistakeGuardFinding:
    rel_path: str
    start_line: int
    end_line: int
    source_ref: str
    match_kind: str  # "rule_match" | "lesson_reminder"
    score: float
    lesson_excerpt: str
    matched_line: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "lines": f"{self.start_line}-{self.end_line}",
            "source_ref": self.source_ref,
            "match_kind": self.match_kind,
            "score": round(self.score, 4),
            "lesson_excerpt": self.lesson_excerpt,
            **({"matched_line": self.matched_line} if self.matched_line else {}),
        }


@dataclass
class MistakeGuardResult:
    findings: list[MistakeGuardFinding] = field(default_factory=list)
    scanned_chunks: int = 0
    rules_checked: int = 0
    semantic_candidates: int = 0
    rerank_calls: int = 0
    rerank_skipped_reason: str | None = None
    suppressed_cooldown: int = 0
    invalidated_previous: bool = False


def _norm_path(path: str, *, case_sensitive: bool) -> str:
    return path if case_sensitive else path.casefold()


def _unit_vec(raw: Any) -> np.ndarray | None:
    vec = raw.get("dense") if isinstance(raw, dict) else raw
    if not vec:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.isfinite(norm):
        return None
    return arr / norm


def _clip_text(text: str, limit: int = 160) -> str:
    one_line = " ".join((text or "").split())
    if len(one_line) <= limit:
        return one_line
    return one_line[:limit - 3].rstrip() + "..."


def _canonical_safe(slug: str) -> str:
    try:
        return canonicalize_scope_path(slug) or slug
    except ValueError:
        return slug


def _load_playbook_lessons(
    session_factory: Callable[[], Any],
    *,
    owner_user_id: str,
    canonical_project: str,
    aliases: Sequence[str],
    case_sensitive: bool,
) -> list[_Lesson]:
    alias_set = {_norm_path(_canonical_safe(a), case_sensitive=case_sensitive) for a in (canonical_project, *aliases)}
    alias_set.add("*")
    raw_aliases = list(dict.fromkeys([canonical_project, *aliases, "*"]))
    folded = canonical_project.casefold()
    folded_trimmed = folded.rstrip("/") if len(folded) > 1 and not folded.endswith(":/") else folded

    with session_factory() as session:
        norm_slug_col = func.lower(func.replace(PlaybookBullet.project_slug, "\\", "/"))
        rows = session.query(PlaybookBullet).filter(
            PlaybookBullet.owner_user_id == owner_user_id,
            PlaybookBullet.deleted_at.is_(None),
            or_(
                PlaybookBullet.project_slug.in_(raw_aliases),
                norm_slug_col == folded,
                func.rtrim(norm_slug_col, "/") == folded_trimmed,
            ),
        ).all()

    lessons: list[_Lesson] = []
    for b in rows:
        # Suppress lessons the user explicitly downvoted.
        if int(b.harmful or 0) > int(b.helpful or 0):
            continue
        norm_slug = _norm_path(_canonical_safe(b.project_slug), case_sensitive=case_sensitive)
        if norm_slug not in alias_set:
            continue
        vec = _unit_vec(b.embedding_json) if b.embedding_json else None
        lessons.append(_Lesson(
            source_ref=f"playbook:{b.id}",
            source_kind="playbook",
            section=str(b.section or "insights"),
            text=str(b.content or "").strip(),
            vector=vec,
            updated_at=b.updated_at or b.created_at,
            anti_pattern=(b.anti_pattern.strip() if b.anti_pattern else None),
            applies_to=(b.applies_to.strip() if b.applies_to else None),
        ))
    return lessons


def _load_incident_journal_entries(
    session_factory: Callable[[], Any],
    *,
    owner_user_id: str,
    canonical_project: str,
    aliases: Sequence[str],
    case_sensitive: bool,
) -> dict[str, tuple[str, datetime | None]]:
    """Return ``entry_id -> (title_plus_summary, updated_at)`` for live incident-tagged
    non-doc journal entries belonging to ``(owner_user_id, project aliases)``."""
    incident_tag_set = {t.lower() for t in INCIDENT_TAGS}
    alias_norm = {_norm_path(_canonical_safe(a), case_sensitive=case_sensitive) for a in (canonical_project, *aliases)}
    alias_norm.add("*")

    with session_factory() as session:
        # Find matching journal projects for this owner (handles Windows slash/case legacy slugs).
        proj_query = session.query(JournalProject.project_id, JournalProject.slug)
        if owner_user_id:
            proj_query = proj_query.filter(JournalProject.owner_user_id == owner_user_id)
        else:
            proj_query = proj_query.filter(
                or_(JournalProject.owner_user_id == "", JournalProject.owner_user_id.is_(None))
            )
        proj_rows = proj_query.all()
        matching_slugs = [
            slug for _pid, slug in proj_rows
            if _norm_path(_canonical_safe(slug), case_sensitive=case_sensitive) in alias_norm
        ]
        matching_pids = [
            pid for pid, slug in proj_rows
            if _norm_path(_canonical_safe(slug), case_sensitive=case_sensitive) in alias_norm
        ]
        if not matching_pids:
            return {}

        entry_ids: list[str] = []
        fts_used = False
        try:
            if journal_fts.is_aligned_cached(session):
                entry_ids = journal_fts.search_tag_tokens(
                    session,
                    INCIDENT_TAGS,
                    owner_user_id=owner_user_id,
                    project_slug=matching_slugs,
                    source_kinds=NON_DOC_SOURCE_KINDS,
                    require_indexed=True,
                    limit=MAX_JOURNAL_ENTRIES,
                )
                fts_used = True
        except Exception:  # noqa: BLE001 - fall back to bounded SQL query if FTS table absent
            logger.debug("mistake_guard FTS tag lookup unavailable; using SQL fallback", exc_info=True)

        if fts_used:
            if not entry_ids:
                return {}
            rows = session.query(
                JournalEntry.entry_id,
                JournalEntry.title,
                JournalEntry.summary,
                JournalEntry.body,
                JournalEntry.tags_json,
                JournalEntry.updated_at,
                JournalEntry.created_at,
            ).filter(
                JournalEntry.entry_id.in_(entry_ids),
                JournalEntry.deleted_at.is_(None),
            ).all()
        else:
            # Bounded positive-IN SQL fallback ONLY when FTS table is absent/unaligned.
            rows = session.query(
                JournalEntry.entry_id,
                JournalEntry.title,
                JournalEntry.summary,
                JournalEntry.body,
                JournalEntry.tags_json,
                JournalEntry.updated_at,
                JournalEntry.created_at,
            ).filter(
                JournalEntry.project_id.in_(matching_pids),
                JournalEntry.source_kind.in_(NON_DOC_SOURCE_KINDS),
                JournalEntry.deleted_at.is_(None),
                JournalEntry.indexed_at.isnot(None),
            ).order_by(JournalEntry.updated_at.desc()).limit(MAX_JOURNAL_ENTRIES * 2).all()

    out: dict[str, tuple[str, datetime | None]] = {}
    for entry_id, title, summary, body, tags_json, updated_at, created_at in rows:
        tags = {str(t).strip().lower() for t in (tags_json or ()) if str(t).strip()}
        if not (tags & incident_tag_set):
            continue
        header = (title or "").strip()
        excerpt = (summary or body or "").strip()
        label = f"{header}: {excerpt}" if header else excerpt
        out[entry_id] = (label[:1500], updated_at or created_at)
        if len(out) >= MAX_JOURNAL_ENTRIES:
            break
    return out


def _load_journal_incident_lessons(
    journal_vector_store: JournalVectorStore | None,
    *,
    owner_user_id: str,
    entries_meta: dict[str, tuple[str, datetime | None]],
) -> list[_Lesson]:
    """Fetch dense vectors for incident-tagged journal entries via indexed ``entry_id`` filter."""
    if not entries_meta or journal_vector_store is None:
        return []
    store = journal_vector_store.store
    with_vectors: Any = ["dense"] if store.supports_sparse else True
    ids = list(entries_meta.keys())
    per_entry_counts: dict[str, int] = {}
    lessons: list[_Lesson] = []
    for start in range(0, len(ids), 100):
        batch = ids[start:start + 100]
        qf = store._build_filter({"owner_user_id": owner_user_id, "entry_id": batch})
        offset: Any = None
        while True:
            rows, offset = store.client.scroll(
                journal_vector_store.collection_name,
                scroll_filter=qf,
                limit=256,
                offset=offset,
                with_payload=_JOURNAL_PAYLOAD_FIELDS,
                with_vectors=with_vectors,
            )
            for row in rows:
                payload = row.payload or {}
                eid = str(payload.get("entry_id") or "")
                if eid not in entries_meta:
                    continue
                if per_entry_counts.get(eid, 0) >= MAX_CHUNKS_PER_JOURNAL_ENTRY:
                    continue
                vec = _unit_vec(row.vector)
                if vec is None:
                    continue
                per_entry_counts[eid] = per_entry_counts.get(eid, 0) + 1
                meta_text, updated_at = entries_meta[eid]
                chunk_text = str(payload.get("content") or "").strip()
                heading = str(payload.get("heading") or "").strip()
                combined = chunk_text or meta_text
                if heading and heading not in combined:
                    combined = f"{heading}: {combined}"
                lessons.append(_Lesson(
                    source_ref=f"journal:{eid}",
                    source_kind="journal",
                    section="incident",
                    text=combined[:1500],
                    vector=vec,
                    updated_at=updated_at,
                ))
            if offset is None:
                break
    return lessons


def _scroll_changed_code_chunks(
    vector_store: CodeVectorStore,
    *,
    owner_user_id: str,
    aliases: Sequence[str],
    changed_paths: Sequence[str],
    need_vectors: bool,
    case_sensitive: bool,
    guard: ScanGuard,
) -> tuple[list[_CodeChunk], set[str]]:
    """Scroll chunks for changed files up to caps.

    Returns ``(chunks, completely_scanned_norm)`` where ``completely_scanned_norm``
    contains ONLY files that were actually included in the bounded scroll AND whose
    scroll did not truncate at ``MAX_CHANGED_CHUNKS``. Unscanned files must never
    falsely retire pending alerts as ``files_updated_cleanly``.
    """
    paths = [
        p for p in dict.fromkeys(changed_paths)
        if p and not is_excluded(p, DEFAULT_EXCLUDE_GLOBS, case_sensitive=case_sensitive)
    ][:MAX_CHANGED_FILES]
    if not paths:
        return [], set()
    store = vector_store.store
    with_vectors: Any = (["dense"] if store.supports_sparse else True) if need_vectors else False
    scope_dict: dict[str, Any] = {
        "owner_user_id": owner_user_id,
        "project": aliases[0] if len(aliases) == 1 else list(aliases),
        "path": paths,
    }
    qf = store._build_filter(scope_dict)
    claims = _SpanClaims()
    chunks: list[_CodeChunk] = []
    truncated = False
    offset: Any = None
    while True:
        with guard.batch():
            rows, offset = store.client.scroll(
                vector_store.collection_name,
                scroll_filter=qf,
                limit=_SCROLL_PAGE,
                offset=offset,
                with_payload=_CODE_PAYLOAD_FIELDS,
                with_vectors=with_vectors,
            )
        for row in rows:
            payload = row.payload or {}
            path = str(payload.get("path") or "")
            if not path or is_excluded(path, DEFAULT_EXCLUDE_GLOBS, case_sensitive=case_sensitive):
                continue
            start_line = int(payload.get("start_line") or 0)
            end_line = int(payload.get("end_line") or 0)
            label = str(payload.get("label") or "")
            proj = str(payload.get("project") or "")
            pnorm = _norm_path(path, case_sensitive=case_sensitive)
            if not claims.admit((pnorm, start_line, end_line, label), proj):
                continue
            if len(chunks) >= MAX_CHANGED_CHUNKS:
                truncated = True
                break
            vec = _unit_vec(row.vector) if need_vectors else None
            chunks.append(_CodeChunk(
                path=path,
                language=str(payload.get("language") or ""),
                start_line=start_line,
                end_line=end_line,
                label=label,
                code=str(payload.get("code") or ""),
                vector=vec,
            ))
        if truncated or offset is None:
            break
    if truncated:
        return chunks, set()
    return chunks, {_norm_path(p, case_sensitive=case_sensitive) for p in paths}


def _call_reranker_no_cold_start(reranker: Any, query: str, texts: list[str]) -> list[float]:
    """Call ``reranker.score_pairs`` passing ``allow_local_start=False`` whenever supported."""
    if isinstance(reranker, VllmReranker):
        return reranker.score_pairs(query, texts, allow_local_start=False)
    try:
        params = inspect.signature(reranker.score_pairs).parameters
        accepts = "allow_local_start" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts = False
    if accepts:
        return reranker.score_pairs(query, texts, allow_local_start=False)
    return reranker.score_pairs(query, texts)


def _in_cooldown(
    history: dict[tuple[str, str], tuple[float, datetime]],
    *,
    norm_path: str,
    source_ref: str,
    source_updated_at: datetime | None,
    is_deterministic: bool,
    now: datetime,
) -> bool:
    prev = history.get((norm_path, source_ref))
    if prev is None:
        return False
    prev_score, prev_at = prev
    # Deterministic rule hit always upgrades an earlier semantic reminder.
    if is_deterministic and prev_score < 0.999:
        return False
    # Lesson updated after the last alert resets cooldown.
    if source_updated_at is not None and prev_at is not None and source_updated_at > prev_at:
        return False
    if prev_at is None:
        return False
    return (now - prev_at) < timedelta(hours=COOLDOWN_HOURS)


def summarize_mistake_guard(findings: Sequence[MistakeGuardFinding]) -> str | None:
    if not findings:
        return None
    rules = [f for f in findings if f.match_kind == "rule_match"]
    reminders = [f for f in findings if f.match_kind != "rule_match"]
    lines: list[str] = []
    shown = 0
    for f in (*rules, *reminders):
        if shown >= SUMMARY_MAX_FINDINGS:
            break
        if f.match_kind == "rule_match":
            line = (
                f"[Mistake guard — rule match] {f.rel_path}:{f.start_line}-{f.end_line} "
                f"matched {f.source_ref}: \"{f.lesson_excerpt}\""
            )
            if f.matched_line:
                line += f" (code: `{f.matched_line[:80]}`)"
        else:
            line = (
                f"[Related lesson reminder] {f.rel_path}:{f.start_line}-{f.end_line} "
                f"relates to {f.source_ref} (rerank={f.score:.2f}): \"{f.lesson_excerpt}\""
            )
        lines.append(line)
        shown += 1
    extra = len(findings) - shown
    if extra > 0:
        lines.append(f"... {extra} more lesson reminder(s) (see GET /api/code/analysis/alerts)")
    return "\n".join(lines)


def _parse_line_span(raw: Any) -> tuple[int, int]:
    if isinstance(raw, str) and "-" in raw:
        a, _, b = raw.partition("-")
        try:
            return int(a.strip()), int(b.strip())
        except ValueError:
            pass
    return 0, 0


def _finding_from_json(item: Mapping[str, Any]) -> MistakeGuardFinding | None:
    rel_path = str(item.get("rel_path") or "")
    source_ref = str(item.get("source_ref") or "")
    if not rel_path or not source_ref:
        return None
    start_line = int(item.get("start_line") or 0)
    end_line = int(item.get("end_line") or 0)
    if start_line == 0 and end_line == 0 and item.get("lines"):
        start_line, end_line = _parse_line_span(item.get("lines"))
    return MistakeGuardFinding(
        rel_path=rel_path,
        start_line=start_line,
        end_line=end_line,
        source_ref=source_ref,
        match_kind=str(item.get("match_kind") or "lesson_reminder"),
        score=float(item.get("score") or 0.0),
        lesson_excerpt=str(item.get("lesson_excerpt") or ""),
        matched_line=str(item.get("matched_line") or ""),
    )


def _should_keep_prior_finding(
    raw: Mapping[str, Any],
    *,
    pnorm: str,
    sref: str,
    scanned_for_rules: set[str],
    scanned_for_semantic: set[str],
    removed_norm: set[str],
    active_pairs: set[tuple[str, str]],
    rerank_skipped: bool,
    journal_load_failed: bool,
) -> bool:
    """True if a prior undelivered finding should NOT be pruned/invalidated."""
    if pnorm in removed_norm:
        return False
    if (pnorm, sref) in active_pairs:
        return True
    match_kind = str(raw.get("match_kind") or "lesson_reminder")
    if match_kind == "rule_match":
        # Keep if the file wasn't completely scanned for deterministic rules.
        return pnorm not in scanned_for_rules
    # Semantic `lesson_reminder`: keep if unscanned, rerank was skipped, or journal vectors failed.
    if rerank_skipped:
        return True
    if journal_load_failed and sref.startswith("journal:"):
        return True
    return pnorm not in scanned_for_semantic


def _merge_with_undelivered_findings(
    store: CodeAnalysisStore,
    owner_user_id: str,
    project: str,
    *,
    new_findings: Sequence[MistakeGuardFinding],
    scanned_for_rules: set[str],
    scanned_for_semantic: set[str],
    removed_norm: set[str],
    active_pairs: set[tuple[str, str]],
    rerank_skipped: bool,
    journal_load_failed: bool,
    case_sensitive: bool,
) -> list[MistakeGuardFinding]:
    """Carry over still-valid undelivered findings so a second edit never silently
    overwrites an earlier undelivered alert whose cooldown is already active."""
    merged: dict[tuple[str, str], MistakeGuardFinding] = {}
    state = store.get_state(owner_user_id, project, kind=KIND_MISTAKE_GUARD)
    if state is not None and state.version > state.delivered_version and state.summary:
        prior_items = state.summary.get("findings")
        if isinstance(prior_items, list):
            for raw in prior_items:
                if not isinstance(raw, dict):
                    continue
                f = _finding_from_json(raw)
                if f is None:
                    continue
                pnorm = _norm_path(f.rel_path, case_sensitive=case_sensitive)
                key = (pnorm, f.source_ref)
                if _should_keep_prior_finding(
                    raw,
                    pnorm=pnorm,
                    sref=f.source_ref,
                    scanned_for_rules=scanned_for_rules,
                    scanned_for_semantic=scanned_for_semantic,
                    removed_norm=removed_norm,
                    active_pairs=active_pairs,
                    rerank_skipped=rerank_skipped,
                    journal_load_failed=journal_load_failed,
                ):
                    merged[key] = f
    for f in new_findings:
        pnorm = _norm_path(f.rel_path, case_sensitive=case_sensitive)
        merged[(pnorm, f.source_ref)] = f
    out = list(merged.values())
    out.sort(key=lambda f: (0 if f.match_kind == "rule_match" else 1, -f.score, f.rel_path))
    return out


def _maybe_invalidate_previous_mistake_notice(
    store: CodeAnalysisStore,
    owner_user_id: str,
    project: str,
    *,
    scanned_for_rules: set[str],
    scanned_for_semantic: set[str],
    removed_norm: set[str],
    active_pairs: set[tuple[str, str]] = frozenset(),  # type: ignore[assignment]
    rerank_skipped: bool = False,
    journal_load_failed: bool = False,
    case_sensitive: bool,
) -> bool:
    """Retire or prune resolved findings from an undelivered Mistake Guard notice.

    Never retires a finding that still matches (including cooldown-suppressed), or whose
    file was truncated/minified/skipped, or whose reranker/journal check was skipped.
    """
    state = store.get_state(owner_user_id, project, kind=KIND_MISTAKE_GUARD)
    if state is None or state.version <= state.delivered_version or not state.summary:
        return False
    items = state.summary.get("findings")
    if not isinstance(items, list) or not items:
        return False
    remaining_raw: list[dict[str, Any]] = []
    remaining_objs: list[MistakeGuardFinding] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        pnorm = _norm_path(str(it.get("rel_path") or ""), case_sensitive=case_sensitive)
        sref = str(it.get("source_ref") or "")
        if _should_keep_prior_finding(
            it,
            pnorm=pnorm,
            sref=sref,
            scanned_for_rules=scanned_for_rules,
            scanned_for_semantic=scanned_for_semantic,
            removed_norm=removed_norm,
            active_pairs=active_pairs,
            rerank_skipped=rerank_skipped,
            journal_load_failed=journal_load_failed,
        ):
            remaining_raw.append(it)
            obj = _finding_from_json(it)
            if obj is not None:
                remaining_objs.append(obj)
    if not remaining_raw:
        return store.invalidate_undelivered(
            owner_user_id, project, KIND_MISTAKE_GUARD,
            reason="files_updated_cleanly", expected_version=state.version,
        )
    if len(remaining_raw) < len(items):
        updated = dict(state.summary)
        updated["findings"] = remaining_raw
        updated["count"] = len(remaining_raw)
        if remaining_objs:
            updated["text"] = summarize_mistake_guard(remaining_objs)
        store.update_undelivered_in_place(
            owner_user_id, project, KIND_MISTAKE_GUARD, updated,
            expected_version=state.version,
        )
    return False


def detect_mistake_memories(
    *,
    vector_store: CodeVectorStore,
    store: CodeAnalysisStore,
    owner_user_id: str,
    project: str,
    aliases: Sequence[str],
    changed_paths: Sequence[str],
    removed_paths: Sequence[str],
    session_factory: Callable[[], Any] = get_db_session,
    journal_vector_store_getter: Callable[[], JournalVectorStore | None] | None = None,
    reranker_getter: Callable[[], Any] | None = None,
    case_sensitive: bool = True,
    guard: ScanGuard = UNGUARDED,
    now: datetime,
) -> MistakeGuardResult:
    """Scan changed code chunks against deterministic Playbook rules & past incidents."""
    result = MistakeGuardResult()
    changed_norm = {_norm_path(p, case_sensitive=case_sensitive) for p in changed_paths if p}
    removed_norm = {_norm_path(p, case_sensitive=case_sensitive) for p in removed_paths if p}

    if removed_paths:
        store.clear_mistake_alert_history_for_paths(
            owner_user_id, project, removed_paths, case_sensitive=case_sensitive,
        )
    if not changed_paths:
        result.invalidated_previous = _maybe_invalidate_previous_mistake_notice(
            store, owner_user_id, project,
            scanned_for_rules=set(), scanned_for_semantic=set(),
            removed_norm=removed_norm, case_sensitive=case_sensitive,
        )
        return result

    canonical = _canonical_safe(project)
    playbook_lessons = _load_playbook_lessons(
        session_factory,
        owner_user_id=owner_user_id,
        canonical_project=canonical,
        aliases=aliases,
        case_sensitive=case_sensitive,
    )
    incident_entries = _load_incident_journal_entries(
        session_factory,
        owner_user_id=owner_user_id,
        canonical_project=canonical,
        aliases=aliases,
        case_sensitive=case_sensitive,
    )

    rule_lessons = [ls for ls in playbook_lessons if ls.anti_pattern]
    # Bullets that declare an explicit deterministic `anti_pattern` are judged strictly
    # by Tier 1 regex (never firing false semantic reminders on clean/fixed code, and
    # letting rule-only scopes skip vector fetches completely).
    semantic_lessons = [ls for ls in playbook_lessons if ls.vector is not None and not ls.anti_pattern]

    journal_load_failed = False
    if incident_entries and journal_vector_store_getter is not None:
        try:
            jvs = journal_vector_store_getter()
            semantic_lessons.extend(
                _load_journal_incident_lessons(
                    jvs, owner_user_id=owner_user_id, entries_meta=incident_entries,
                )
            )
        except Exception:  # noqa: BLE001 - journal Qdrant hiccup must not block playbook rules
            journal_load_failed = True
            logger.warning("mistake_guard could not load incident journal vectors", exc_info=True)

    if not rule_lessons and not semantic_lessons:
        result.invalidated_previous = _maybe_invalidate_previous_mistake_notice(
            store, owner_user_id, project,
            scanned_for_rules=changed_norm, scanned_for_semantic=changed_norm,
            removed_norm=removed_norm, journal_load_failed=journal_load_failed,
            case_sensitive=case_sensitive,
        )
        return result

    # Skip fetching dense vectors from code_chunks when only deterministic rules exist.
    chunks, completely_scanned_norm = _scroll_changed_code_chunks(
        vector_store,
        owner_user_id=owner_user_id,
        aliases=aliases,
        changed_paths=changed_paths,
        need_vectors=bool(semantic_lessons),
        case_sensitive=case_sensitive,
        guard=guard,
    )
    guard.finish()
    result.scanned_chunks = len(chunks)
    if not chunks:
        result.invalidated_previous = _maybe_invalidate_previous_mistake_notice(
            store, owner_user_id, project,
            scanned_for_rules=completely_scanned_norm,
            scanned_for_semantic=completely_scanned_norm,
            removed_norm=removed_norm,
            journal_load_failed=journal_load_failed,
            case_sensitive=case_sensitive,
        )
        return result

    # Files containing oversized chunks (>MAX_SCAN_CHARS, only prefix-scanned) or minified
    # lines (>MAX_LINE_LEN_FOR_SCAN, skipped) must NOT retire pending rule alerts.
    rule_skipped_paths: set[str] = set()
    for ch in chunks:
        if len(ch.code) > MAX_SCAN_CHARS or any(
            len(ln) > MAX_LINE_LEN_FOR_SCAN for ln in ch.code[:MAX_SCAN_CHARS].splitlines()
        ):
            rule_skipped_paths.add(_norm_path(ch.path, case_sensitive=case_sensitive))
    scanned_for_rules = completely_scanned_norm - rule_skipped_paths
    scanned_for_semantic = completely_scanned_norm

    history = store.mistake_alert_history(
        owner_user_id, project, [c.path for c in chunks], case_sensitive=case_sensitive,
    )

    findings: list[MistakeGuardFinding] = []
    seen_file_source: set[tuple[str, str]] = set()
    # Every (norm_path, source_ref) that still matches in the current file contents,
    # INCLUDING matches suppressed by the 24 h cooldown so pending notices are not
    # falsely retired when the offending code is still present.
    active_pairs: set[tuple[str, str]] = set()
    recorded_cooldowns: list[tuple[str, str, float]] = []

    # ------------------------------------------------------------------ Tier 1: anti_pattern
    for lesson in rule_lessons:
        assert lesson.anti_pattern is not None
        result.rules_checked += 1
        for ch in chunks:
            pnorm = _norm_path(ch.path, case_sensitive=case_sensitive)
            pair_key = (pnorm, lesson.source_ref)
            if pair_key in seen_file_source:
                continue
            if not path_matches_applies_to(ch.path, lesson.applies_to, case_sensitive=case_sensitive):
                continue
            hit = match_anti_pattern_on_code(
                lesson.anti_pattern, ch.code, language=ch.language or None,
            )
            if hit is None:
                continue
            active_pairs.add(pair_key)
            if _in_cooldown(
                history, norm_path=pnorm, source_ref=lesson.source_ref,
                source_updated_at=lesson.updated_at, is_deterministic=True, now=now,
            ):
                result.suppressed_cooldown += 1
                seen_file_source.add(pair_key)
                continue
            line_off, matched_line = hit
            hit_line = ch.start_line + line_off
            findings.append(MistakeGuardFinding(
                rel_path=ch.path,
                start_line=hit_line,
                end_line=hit_line,
                source_ref=lesson.source_ref,
                match_kind="rule_match",
                score=1.0,
                lesson_excerpt=_clip_text(lesson.text),
                matched_line=matched_line,
            ))
            seen_file_source.add(pair_key)
            recorded_cooldowns.append((ch.path, lesson.source_ref, 1.0))

    # ---------------------------------------------------- Tier 2: semantic + cross-encoder
    vec_chunks = [c for c in chunks if c.vector is not None]
    if vec_chunks and semantic_lessons:
        code_dim = int(vec_chunks[0].vector.size)  # type: ignore[union-attr]
        valid_chunks = [c for c in vec_chunks if c.vector is not None and c.vector.size == code_dim]
        valid_lessons = [
            ls for ls in semantic_lessons
            if ls.vector is not None and ls.vector.size == code_dim
        ]
        if valid_chunks and valid_lessons:
            c_mat = np.stack([c.vector for c in valid_chunks], axis=0)  # type: ignore[arg-type]
            l_mat = np.stack([ls.vector for ls in valid_lessons], axis=0)  # type: ignore[arg-type]
            sims = c_mat @ l_mat.T
            ci_arr, li_arr = np.where(sims >= DENSE_PREFILTER_THRESHOLD)

            # Deduplicate by (source_ref, norm_path) keeping highest cosine chunk per file.
            best_by_lesson: dict[str, dict[str, tuple[float, _CodeChunk, _Lesson]]] = {}
            counted_cooldowns: set[tuple[str, str]] = set()
            for ci, li in zip(ci_arr.tolist(), li_arr.tolist()):
                ch = valid_chunks[ci]
                ls = valid_lessons[li]
                pnorm = _norm_path(ch.path, case_sensitive=case_sensitive)
                if (pnorm, ls.source_ref) in seen_file_source:
                    continue
                if ls.applies_to and not path_matches_applies_to(
                    ch.path, ls.applies_to, case_sensitive=case_sensitive
                ):
                    continue
                if _in_cooldown(
                    history, norm_path=pnorm, source_ref=ls.source_ref,
                    source_updated_at=ls.updated_at, is_deterministic=False, now=now,
                ):
                    active_pairs.add((pnorm, ls.source_ref))
                    if (pnorm, ls.source_ref) not in counted_cooldowns:
                        counted_cooldowns.add((pnorm, ls.source_ref))
                        result.suppressed_cooldown += 1
                    continue
                score = float(sims[ci, li])
                per_file = best_by_lesson.setdefault(ls.source_ref, {})
                prev = per_file.get(pnorm)
                if prev is None or score > prev[0]:
                    per_file[pnorm] = (score, ch, ls)

            # Rank candidate lessons by max dense similarity, cap to MAX_RERANK_LESSONS.
            all_ranked_lessons = sorted(
                best_by_lesson.items(),
                key=lambda kv: max(v[0] for v in kv[1].values()),
                reverse=True,
            )
            ranked_lessons = all_ranked_lessons[:MAX_RERANK_LESSONS]
            # Any dense candidate dropped by the rerank lesson cap was NOT verified clean;
            # protect it from retiring a prior undelivered notice.
            for dropped_ref, dropped_per_file in all_ranked_lessons[MAX_RERANK_LESSONS:]:
                for dropped_pnorm in dropped_per_file:
                    active_pairs.add((dropped_pnorm, dropped_ref))
            result.semantic_candidates = sum(len(v) for _k, v in ranked_lessons)

            if ranked_lessons:
                reranker = None
                try:
                    if reranker_getter is not None:
                        reranker = reranker_getter()
                    else:
                        from core.retrieval.reranker import get_shared_reranker
                        reranker = get_shared_reranker()
                except Exception as exc:  # noqa: BLE001 - fail-quiet on reranker init error
                    result.rerank_skipped_reason = f"reranker_unavailable:{type(exc).__name__}"
                    logger.warning("mistake_guard reranker unavailable: %s", exc)

                if reranker is None:
                    if result.rerank_skipped_reason is None:
                        result.rerank_skipped_reason = "reranker_unavailable"
                else:
                    for source_ref, per_file in ranked_lessons:
                        ordered_items = sorted(
                            per_file.values(), key=lambda it: it[0], reverse=True,
                        )
                        top_items = ordered_items[:MAX_CHUNKS_PER_RERANK_LESSON]
                        for _sc, dropped_ch, _ls in ordered_items[MAX_CHUNKS_PER_RERANK_LESSON:]:
                            active_pairs.add((
                                _norm_path(dropped_ch.path, case_sensitive=case_sensitive),
                                source_ref,
                            ))
                        lesson_obj = top_items[0][2]
                        # query = concise lesson (<512 tokens), texts = code chunks (<=2040 tokens)
                        code_texts = [
                            f"# {ch.path}:{ch.start_line}-{ch.end_line}\n{ch.code[:3500]}"
                            for _s, ch, _ls in top_items
                        ]
                        try:
                            scores = _call_reranker_no_cold_start(reranker, lesson_obj.text, code_texts)
                            result.rerank_calls += 1
                        except LocalRerankerStoppedError:
                            result.rerank_skipped_reason = "local_reranker_stopped"
                            logger.info("mistake_guard skipped rerank: local service is stopped")
                            break
                        except Exception as exc:  # noqa: BLE001 - never fail analysis over reranker
                            result.rerank_skipped_reason = f"rerank_error:{type(exc).__name__}"
                            logger.warning("mistake_guard rerank error: %s", exc)
                            break

                        threshold = (
                            RERANK_THRESHOLD_INCIDENT
                            if lesson_obj.section.lower() in ("failure_mode", "incident")
                            else RERANK_THRESHOLD_GENERAL
                        )
                        best_verified: tuple[float, _CodeChunk] | None = None
                        for (_dense, ch, _ls), rscore in zip(top_items, scores):
                            rval = float(rscore)
                            if rval >= threshold:
                                active_pairs.add((
                                    _norm_path(ch.path, case_sensitive=case_sensitive),
                                    source_ref,
                                ))
                                if best_verified is None or rval > best_verified[0]:
                                    best_verified = (rval, ch)
                        if best_verified is not None:
                            rval, ch = best_verified
                            pnorm = _norm_path(ch.path, case_sensitive=case_sensitive)
                            findings.append(MistakeGuardFinding(
                                rel_path=ch.path,
                                start_line=ch.start_line,
                                end_line=ch.end_line,
                                source_ref=source_ref,
                                match_kind="lesson_reminder",
                                score=rval,
                                lesson_excerpt=_clip_text(lesson_obj.text),
                            ))
                            seen_file_source.add((pnorm, source_ref))
                            recorded_cooldowns.append((
                                ch.path, source_ref, min(rval, _MAX_STORED_SEMANTIC_SCORE),
                            ))

    findings.sort(key=lambda f: (0 if f.match_kind == "rule_match" else 1, -f.score, f.rel_path))
    result.findings = findings

    rerank_skipped = result.rerank_skipped_reason is not None
    if findings:
        store.record_mistake_alerts(
            owner_user_id, project, recorded_cooldowns, now=now, case_sensitive=case_sensitive,
        )
        merged_findings = _merge_with_undelivered_findings(
            store,
            owner_user_id,
            project,
            new_findings=findings,
            scanned_for_rules=scanned_for_rules,
            scanned_for_semantic=scanned_for_semantic,
            removed_norm=removed_norm,
            active_pairs=active_pairs,
            rerank_skipped=rerank_skipped,
            journal_load_failed=journal_load_failed,
            case_sensitive=case_sensitive,
        )
        text = summarize_mistake_guard(merged_findings)
        store.publish_kind_summaries(
            owner_user_id,
            project,
            {
                KIND_MISTAKE_GUARD: {
                    "text": text,
                    "status": "reminders_found",
                    "count": len(merged_findings),
                    "findings": [f.to_json() for f in merged_findings],
                }
            },
            now=now,
        )
    else:
        result.invalidated_previous = _maybe_invalidate_previous_mistake_notice(
            store, owner_user_id, project,
            scanned_for_rules=scanned_for_rules,
            scanned_for_semantic=scanned_for_semantic,
            removed_norm=removed_norm,
            active_pairs=active_pairs,
            rerank_skipped=rerank_skipped,
            journal_load_failed=journal_load_failed,
            case_sensitive=case_sensitive,
        )

    return result
