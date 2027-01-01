"""Persistence for the background duplicate-code analysis (app/services/code_kb/analysis.py).

Three questions live here, all answered from SQLite so they survive restarts:

* what changed in a scope since the last analysis (``changed_files``): read from the
  index catalog's ``content_changed_at`` / ``deleted_at`` against the scope's watermark,
  so any number of index runs merge into one answer and nothing needs to be remembered
  in process;
* which duplicate file pairs currently stand (``code_duplicate_pairs``), maintained
  incrementally by replacing every pair that mentions a touched file;
* where the analysis stands (``code_scope_analyses``): watermark, the version of the
  latest result worth reporting, and how much of it was already delivered.

Keys are (owner, canonical scope). Callers resolve scope spellings; this module only
stores.
"""
from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Iterable, Mapping, Sequence

from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError, OperationalError

from app.services.scope_paths import canonicalize_scope_path
from core.code_kb.duplicate_rollup import DuplicateFilePair
from core.db.database import get_db_session
from core.db.models import (
    CodeCloneDriftHistory,
    CodeDuplicatePair,
    CodeFileSnapshot,
    CodeMistakeAlertHistory,
    CodeScopeAnalysis,
    IndexCatalog,
)

logger = logging.getLogger("code_kb.analysis_store")

KIND_DUPLICATES = "duplicates"
KIND_CLONE_DRIFT = "clone_drift"
KIND_MISTAKE_GUARD = "mistake_guard"
KIND_DOC_STALENESS = "doc_staleness"
KIND_ARXIV_RADAR = "arxiv_radar"

# Highest-priority alerts are packed first into a scope_notice delivery budget.
KIND_PRIORITY: dict[str, int] = {
    KIND_MISTAKE_GUARD: 0,
    KIND_CLONE_DRIFT: 1,
    KIND_DOC_STALENESS: 2,
    KIND_ARXIV_RADAR: 3,
    KIND_DUPLICATES: 4,
}
MAX_SCOPE_NOTICE_CHARS = 2200
_SQLITE_LOCK_RETRIES = 8
# SQLite caps bound parameters per statement (999 on older builds).
_IN_CHUNK = 400


def _chunks(values: Sequence[str]) -> Iterable[list[str]]:
    for start in range(0, len(values), _IN_CHUNK):
        yield list(values[start:start + _IN_CHUNK])


@dataclass(frozen=True)
class AnalysisState:
    watermark: datetime | None
    version: int
    delivered_version: int
    last_run_at: datetime | None
    summary: dict | None


@dataclass(frozen=True)
class ChangedFiles:
    """Files of one scope that changed after a watermark.

    ``newest`` is the latest change timestamp seen: the next watermark. It is taken from
    the rows themselves rather than the clock, so a change committed a moment before the
    read can never be skipped by a clock that is slightly ahead."""
    changed: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    newest: datetime | None = None
    changed_stamps: tuple[tuple[str, datetime], ...] = ()
    removed_stamps: tuple[tuple[str, datetime], ...] = ()

    def __bool__(self) -> bool:
        return bool(self.changed or self.removed)


@dataclass(frozen=True)
class StoredPair:
    path_a: str
    path_b: str
    shared_chunks: int
    max_score: float
    first_seen_at: datetime
    examples: list[dict]


def _example_json(example: Any) -> dict:
    def chunk(ref: Any) -> dict:
        return {"path": ref.path, "start_line": ref.start_line,
                "end_line": ref.end_line, "label": ref.label}
    return {"a": chunk(example.a), "b": chunk(example.b), "score": example.score}


def pair_to_json(pair: DuplicateFilePair) -> dict:
    """A file pair as stored and as shown on the Tasks page."""
    return {"path_a": pair.path_a, "path_b": pair.path_b,
            "shared_chunks": pair.shared_chunks, "max_score": pair.max_score,
            "examples": [_example_json(example) for example in pair.examples]}


def _stored(row: CodeDuplicatePair) -> StoredPair:
    return StoredPair(
        path_a=row.path_a, path_b=row.path_b, shared_chunks=row.shared_chunks,
        max_score=row.max_score, first_seen_at=row.first_seen_at,
        examples=list(row.examples_json or []))


class CodeAnalysisStore:
    def __init__(self, session_factory: Callable[[], Any] = get_db_session):
        self._session_factory = session_factory

    # ------------------------------------------------------------------ state
    def get_state(self, owner_user_id: str, project: str,
                  kind: str = KIND_DUPLICATES) -> AnalysisState | None:
        with self._session_factory() as session:
            row = session.query(CodeScopeAnalysis).filter_by(
                owner_user_id=owner_user_id, project=project, kind=kind).one_or_none()
            if row is None:
                return None
            return AnalysisState(
                watermark=row.watermark, version=row.version,
                delivered_version=row.delivered_version, last_run_at=row.last_run_at,
                summary=dict(row.summary_json) if row.summary_json else None)

    # ---------------------------------------------------------------- changes
    def changed_files(
        self, owner_user_id: str, projects: Sequence[str], since: datetime | None,
    ) -> ChangedFiles:
        """Code files of any spelling of the scope that changed after ``since``.

        ``since=None`` is the first analysis of the scope: it has no stored pairs, so a
        removed file has nothing to clean up and only live files with a recorded change
        are returned. Rows indexed before ``content_changed_at`` existed have no record
        and are not guessed at."""
        scope = list(dict.fromkeys(projects))
        base = (
            IndexCatalog.owner_user_id == owner_user_id,
            IndexCatalog.kind == "code",
            IndexCatalog.project.in_(scope),
        )
        with self._session_factory() as session:
            changed_filter = IndexCatalog.content_changed_at.isnot(None) if since is None \
                else IndexCatalog.content_changed_at > since
            changed_rows = session.query(
                IndexCatalog.rel_path, IndexCatalog.content_changed_at,
            ).filter(*base, IndexCatalog.deleted_at.is_(None), changed_filter).all()
            removed_rows = [] if since is None else session.query(
                IndexCatalog.rel_path, IndexCatalog.deleted_at,
            ).filter(*base, IndexCatalog.deleted_at > since).all()
        changed = {path: stamp for path, stamp in changed_rows}
        removed = {path: stamp for path, stamp in removed_rows}
        # A file deleted since it was last (re)reported is a removal, whatever else is true.
        for path in removed:
            changed.pop(path, None)
        stamps = [*changed.values(), *removed.values()]
        ordered_changed_stamps = tuple(
            sorted(
                ((p, ts) for p, ts in changed.items() if ts is not None),
                key=lambda item: (item[1], item[0]),
            )
        )
        ordered_removed_stamps = tuple(
            sorted(
                ((p, ts) for p, ts in removed.items() if ts is not None),
                key=lambda item: (item[1], item[0]),
            )
        )
        return ChangedFiles(
            changed=tuple(sorted(changed)), removed=tuple(sorted(removed)),
            newest=max(stamps) if stamps else None,
            changed_stamps=ordered_changed_stamps,
            removed_stamps=ordered_removed_stamps)

    # ------------------------------------------------------------------ pairs
    @staticmethod
    def _touching(session: Any, owner_user_id: str, project: str,
                  paths: Sequence[str]) -> list[CodeDuplicatePair]:
        rows: dict[int, CodeDuplicatePair] = {}
        for chunk in _chunks(list(dict.fromkeys(paths))):
            query = session.query(CodeDuplicatePair).filter(
                CodeDuplicatePair.owner_user_id == owner_user_id,
                CodeDuplicatePair.project == project,
                or_(CodeDuplicatePair.path_a.in_(chunk), CodeDuplicatePair.path_b.in_(chunk)))
            for row in query:
                rows[row.id] = row
        return list(rows.values())

    def pairs_touching(self, owner_user_id: str, project: str,
                       paths: Sequence[str]) -> dict[tuple[str, str], StoredPair]:
        with self._session_factory() as session:
            return {(row.path_a, row.path_b): _stored(row)
                    for row in self._touching(session, owner_user_id, project, paths)}

    def all_pairs(self, owner_user_id: str, project: str) -> list[StoredPair]:
        with self._session_factory() as session:
            rows = session.query(CodeDuplicatePair).filter_by(
                owner_user_id=owner_user_id, project=project,
            ).order_by(CodeDuplicatePair.path_a, CodeDuplicatePair.path_b).all()
            return [_stored(row) for row in rows]

    # -------------------------------------------------------------------- run
    def apply_run(
        self,
        owner_user_id: str,
        project: str,
        *,
        touched_paths: Sequence[str],
        pairs: Sequence[DuplicateFilePair],
        watermark: datetime | None,
        summary: dict | None,
        now: datetime,
    ) -> int:
        """Record one analysis in a single transaction and return the state's version.

        Every stored pair that mentions a touched file is replaced by ``pairs`` (the
        recomputed ones); a pair that existed before keeps its ``first_seen_at``. The
        watermark only moves forward. ``summary`` is a result worth reporting: it bumps
        the version and replaces the stored summary, while ``None`` leaves both alone, so
        a run that found nothing to say does not manufacture a notification."""
        with self._session_factory() as session:
            existing = self._touching(session, owner_user_id, project, touched_paths)
            first_seen = {(row.path_a, row.path_b): row.first_seen_at for row in existing}
            for row in existing:
                session.delete(row)
            session.flush()
            for pair in pairs:
                key = (pair.path_a, pair.path_b)
                session.add(CodeDuplicatePair(
                    owner_user_id=owner_user_id, project=project,
                    path_a=pair.path_a, path_b=pair.path_b,
                    shared_chunks=pair.shared_chunks, max_score=pair.max_score,
                    examples_json=[_example_json(example) for example in pair.examples],
                    first_seen_at=first_seen.get(key, now), updated_at=now))
            state = session.query(CodeScopeAnalysis).filter_by(
                owner_user_id=owner_user_id, project=project, kind=KIND_DUPLICATES,
            ).one_or_none()
            if state is None:
                state = CodeScopeAnalysis(
                    owner_user_id=owner_user_id, project=project, kind=KIND_DUPLICATES,
                    version=0, delivered_version=0)
                session.add(state)
            if watermark is not None and (state.watermark is None or watermark > state.watermark):
                state.watermark = watermark
            state.last_run_at = now
            if summary is not None:
                state.version = (state.version or 0) + 1
                state.summary_json = summary
            session.flush()
            return int(state.version or 0)

    def publish_kind_summaries(
        self,
        owner_user_id: str,
        project: str,
        summaries_by_kind: Mapping[str, dict | None],
        *,
        now: datetime,
    ) -> dict[str, int]:
        """Publish one or more non-empty analysis kind summaries in ONE atomic transaction.

        A ``None`` summary leaves that kind's version and text untouched. Retries once on
        ``IntegrityError`` if another background writer (e.g. doc-job completion or arXiv
        radar) races on initial row creation for ``(owner_user_id, project, kind)``.
        """
        non_empty = {
            kind: summary for kind, summary in summaries_by_kind.items()
            if summary is not None
        }
        if not non_empty:
            return {}
        ordered_items = sorted(non_empty.items())
        for attempt in range(_SQLITE_LOCK_RETRIES):
            try:
                versions: dict[str, int] = {}
                with self._session_factory() as session:
                    for kind, summary in ordered_items:
                        state = session.query(CodeScopeAnalysis).filter_by(
                            owner_user_id=owner_user_id, project=project, kind=kind,
                        ).one_or_none()
                        if state is None:
                            state = CodeScopeAnalysis(
                                owner_user_id=owner_user_id, project=project, kind=kind,
                                version=0, delivered_version=0,
                            )
                            session.add(state)
                        state.last_run_at = now
                        state.version = (state.version or 0) + 1
                        state.summary_json = dict(summary)
                        session.flush()
                        versions[kind] = int(state.version or 0)
                return versions
            except IntegrityError:
                if attempt + 1 >= _SQLITE_LOCK_RETRIES:
                    raise
                time.sleep(0.005 + random.uniform(0.0, 0.015))
            except OperationalError as exc:
                msg = str(exc).lower()
                if attempt + 1 < _SQLITE_LOCK_RETRIES and ("locked" in msg or "busy" in msg):
                    time.sleep(0.005 + random.uniform(0.0, 0.015))
                    continue
                raise
        return {}

    def update_undelivered_in_place(
        self,
        owner_user_id: str,
        project: str,
        kind: str,
        summary: Mapping[str, Any],
        *,
        expected_version: int | None = None,
    ) -> bool:
        """Update an undelivered notice's ``summary_json`` WITHOUT bumping ``version``.

        Used when pruning already-resolved items from a pending notice so remaining items
        keep their exact version (and a later full resolution can still invalidate cleanly).
        Returns False if the notice is absent, already delivered, or moved past
        ``expected_version`` (prevents TOCTOU overwrite of a concurrent publish).
        """
        for attempt in range(_SQLITE_LOCK_RETRIES):
            try:
                with self._session_factory() as session:
                    state = session.query(CodeScopeAnalysis).filter_by(
                        owner_user_id=owner_user_id, project=project, kind=kind,
                    ).one_or_none()
                    if state is None:
                        return False
                    version = int(state.version or 0)
                    delivered = int(state.delivered_version or 0)
                    if version <= delivered:
                        return False
                    if expected_version is not None and version != expected_version:
                        return False
                    state.summary_json = dict(summary)
                    session.flush()
                    return True
            except OperationalError as exc:
                msg = str(exc).lower()
                if attempt + 1 < _SQLITE_LOCK_RETRIES and ("locked" in msg or "busy" in msg):
                    time.sleep(0.005 + random.uniform(0.0, 0.015))
                    continue
                raise
        return False

    def invalidate_undelivered(
        self,
        owner_user_id: str,
        project: str,
        kind: str,
        *,
        reason: str | None = None,
        expected_version: int | None = None,
    ) -> bool:
        """Retire an undelivered notice whose underlying condition has already cleared.

        Replaces ``summary_json`` with a new dict carrying ``invalidated=True`` so
        SQLAlchemy marks the JSON column dirty and ``list_alerts`` reflects the resolution.
        Honors ``expected_version`` when supplied so a concurrent worker publishing a newer
        version cannot be retired by a stale callback.
        """
        for attempt in range(_SQLITE_LOCK_RETRIES):
            try:
                with self._session_factory() as session:
                    state = session.query(CodeScopeAnalysis).filter_by(
                        owner_user_id=owner_user_id, project=project, kind=kind,
                    ).one_or_none()
                    if state is None:
                        return False
                    version = int(state.version or 0)
                    delivered = int(state.delivered_version or 0)
                    if version <= delivered:
                        return False
                    if expected_version is not None and version != expected_version:
                        return False
                    updated = dict(state.summary_json) if isinstance(state.summary_json, dict) else {}
                    updated["invalidated"] = True
                    if reason:
                        updated["invalidated_reason"] = reason
                    state.delivered_version = version
                    state.summary_json = updated
                    session.flush()
                    return True
            except OperationalError as exc:
                msg = str(exc).lower()
                if attempt + 1 < _SQLITE_LOCK_RETRIES and ("locked" in msg or "busy" in msg):
                    time.sleep(0.005 + random.uniform(0.0, 0.015))
                    continue
                raise
        return False

    def list_alerts(self, owner_user_id: str, project: str) -> list[dict[str, Any]]:
        """Read-only inspection of every analysis kind's latest summary (never claims)."""
        with self._session_factory() as session:
            rows = session.query(CodeScopeAnalysis).filter_by(
                owner_user_id=owner_user_id, project=project,
            ).all()
        alerts: list[dict[str, Any]] = []
        for row in sorted(rows, key=lambda r: (KIND_PRIORITY.get(r.kind, 99), r.kind)):
            summary = dict(row.summary_json) if isinstance(row.summary_json, dict) else None
            if not summary:
                continue
            version = int(row.version or 0)
            delivered = int(row.delivered_version or 0)
            alerts.append({
                "kind": row.kind,
                "version": version,
                "delivered_version": delivered,
                "pending": version > delivered and not summary.get("invalidated"),
                "invalidated": bool(summary.get("invalidated")),
                "last_run_at": row.last_run_at.isoformat() if row.last_run_at else None,
                "text": summary.get("text"),
                "summary": summary,
            })
        return alerts

    def catalog_live_hashes(
        self,
        owner_user_id: str,
        projects: Sequence[str],
        paths: Sequence[str],
        *,
        case_sensitive: bool = True,
    ) -> dict[str, str | None]:
        """Latest live ``IndexCatalog.content_hash`` for each requested code ``rel_path``.

        Keys are normalized with ``casefold()`` when ``not case_sensitive`` so Windows
        case variants match reliably via ``ix_index_catalog_code_scope_lower_path``.
        """
        scope = list(dict.fromkeys(projects))
        path_list = list(dict.fromkeys(p for p in paths if p))
        if not scope or not path_list:
            return {}
        out: dict[str, str | None] = {}
        by_key: dict[str, tuple[datetime | None, str | None]] = {}
        with self._session_factory() as session:
            if case_sensitive:
                for chunk in _chunks(path_list):
                    rows = session.query(
                        IndexCatalog.rel_path,
                        IndexCatalog.content_hash,
                        IndexCatalog.indexed_at,
                    ).filter(
                        IndexCatalog.owner_user_id == owner_user_id,
                        IndexCatalog.kind == "code",
                        IndexCatalog.project.in_(scope),
                        IndexCatalog.deleted_at.is_(None),
                        IndexCatalog.rel_path.in_(chunk),
                    ).all()
                    for rel_path, content_hash, indexed_at in rows:
                        prev = by_key.get(rel_path)
                        if prev is None or (
                            content_hash and (
                                not prev[1]
                                or (indexed_at is not None and (prev[0] is None or indexed_at > prev[0]))
                            )
                        ):
                            by_key[rel_path] = (indexed_at, content_hash)
            else:
                # SQLite's built-in lower() only folds ASCII A-Z; keep fast indexed
                # `func.lower(rel_path) IN (...)` for ASCII paths and use Python
                # `casefold()` filtering only when non-ASCII Windows paths are present.
                ascii_lower = list(dict.fromkeys(p.lower() for p in path_list if p.isascii()))
                non_ascii_folded = {p.casefold() for p in path_list if not p.isascii()}
                for chunk in _chunks(ascii_lower):
                    rows = session.query(
                        IndexCatalog.rel_path,
                        IndexCatalog.content_hash,
                        IndexCatalog.indexed_at,
                    ).filter(
                        IndexCatalog.owner_user_id == owner_user_id,
                        IndexCatalog.kind == "code",
                        IndexCatalog.project.in_(scope),
                        IndexCatalog.deleted_at.is_(None),
                        func.lower(IndexCatalog.rel_path).in_(chunk),
                    ).all()
                    for rel_path, content_hash, indexed_at in rows:
                        key = rel_path.casefold()
                        prev = by_key.get(key)
                        if prev is None or (
                            content_hash and (
                                not prev[1]
                                or (indexed_at is not None and (prev[0] is None or indexed_at > prev[0]))
                            )
                        ):
                            by_key[key] = (indexed_at, content_hash)
                if non_ascii_folded:
                    rows = session.query(
                        IndexCatalog.rel_path,
                        IndexCatalog.content_hash,
                        IndexCatalog.indexed_at,
                    ).filter(
                        IndexCatalog.owner_user_id == owner_user_id,
                        IndexCatalog.kind == "code",
                        IndexCatalog.project.in_(scope),
                        IndexCatalog.deleted_at.is_(None),
                    ).all()
                    for rel_path, content_hash, indexed_at in rows:
                        key = rel_path.casefold()
                        if key not in non_ascii_folded:
                            continue
                        prev = by_key.get(key)
                        if prev is None or (
                            content_hash and (
                                not prev[1]
                                or (indexed_at is not None and (prev[0] is None or indexed_at > prev[0]))
                            )
                        ):
                            by_key[key] = (indexed_at, content_hash)
        for key, (_ts, chash) in by_key.items():
            out[key] = chash
        return out

    @staticmethod
    def _query_rows_by_paths(
        session: Any,
        model: Any,
        col: Any,
        *,
        owner_user_id: str,
        project: str,
        paths: Sequence[str],
        case_sensitive: bool,
        extra_filters: Sequence[Any] = (),
    ) -> list[Any]:
        """Fetch scope rows matching ``paths``, handling SQLite ASCII-only ``lower()``
        by falling back to Python ``casefold()`` only when non-ASCII Windows paths appear."""
        clean = list(dict.fromkeys(p for p in paths if p))
        if not clean:
            return []
        base = [model.owner_user_id == owner_user_id, model.project == project, *extra_filters]
        if case_sensitive:
            out: list[Any] = []
            for chunk in _chunks(clean):
                out.extend(session.query(model).filter(*base, col.in_(chunk)).all())
            return out
        ascii_low = list(dict.fromkeys(p.lower() for p in clean if p.isascii()))
        non_ascii_cf = {p.casefold() for p in clean if not p.isascii()}
        seen_ids: set[int] = set()
        out = []
        for chunk in _chunks(ascii_low):
            for row in session.query(model).filter(*base, func.lower(col).in_(chunk)).all():
                if row.id not in seen_ids:
                    seen_ids.add(row.id)
                    out.append(row)
        if non_ascii_cf:
            attr = col.key
            for row in session.query(model).filter(*base).all():
                if row.id in seen_ids:
                    continue
                val = getattr(row, attr, None)
                if isinstance(val, str) and val.casefold() in non_ascii_cf:
                    seen_ids.add(row.id)
                    out.append(row)
        return out

    def clone_drift_cooldowns(
        self,
        owner_user_id: str,
        project: str,
        pairs: Sequence[tuple[str, str]],
        *,
        case_sensitive: bool = True,
    ) -> dict[tuple[str, str], tuple[str, datetime]]:
        """Stored ``(sibling_hash, last_alerted_at)`` keyed by normalized ``(edited, sibling)``."""
        def _k(p: str) -> str:
            return p if case_sensitive else p.casefold()

        wanted = {(_k(e), _k(s)) for e, s in pairs}
        if not wanted:
            return {}
        edited_raw = list(dict.fromkeys(e for e, _s in pairs if e))
        out: dict[tuple[str, str], tuple[str, datetime]] = {}
        with self._session_factory() as session:
            rows = self._query_rows_by_paths(
                session, CodeCloneDriftHistory, CodeCloneDriftHistory.edited_path,
                owner_user_id=owner_user_id, project=project,
                paths=edited_raw, case_sensitive=case_sensitive,
            )
            for row in rows:
                key = (_k(row.edited_path), _k(row.sibling_path))
                if key in wanted:
                    out[key] = (row.sibling_hash, row.last_alerted_at)
        return out

    def record_clone_drift_alerts(
        self,
        owner_user_id: str,
        project: str,
        entries: Sequence[tuple[str, str, str]],
        *,
        now: datetime,
        case_sensitive: bool = True,
    ) -> None:
        """Upsert cooldown rows ``(edited_path, sibling_path, sibling_hash)``, deduplicating
        Windows case variants (both within a batch under ``autoflush=False`` and across
        legacy DB duplicates, flushing deletes BEFORE key updates to avoid UNIQUE collisions)."""
        if not entries:
            return
        def _k(p: str) -> str:
            return p if case_sensitive else p.casefold()

        # Deduplicate same-batch case variants first (last entry wins).
        deduped: dict[tuple[str, str], tuple[str, str, str]] = {}
        for edited_path, sibling_path, sibling_hash in entries:
            deduped[(_k(edited_path), _k(sibling_path))] = (edited_path, sibling_path, sibling_hash)

        with self._session_factory() as session:
            for (_ek, sib_k), (edited_path, sibling_path, sibling_hash) in deduped.items():
                candidates = self._query_rows_by_paths(
                    session, CodeCloneDriftHistory, CodeCloneDriftHistory.edited_path,
                    owner_user_id=owner_user_id, project=project,
                    paths=[edited_path], case_sensitive=case_sensitive,
                )
                matches = [r for r in candidates if _k(r.sibling_path) == sib_k]
                if not matches:
                    session.add(CodeCloneDriftHistory(
                        owner_user_id=owner_user_id,
                        project=project,
                        edited_path=edited_path,
                        sibling_path=sibling_path,
                        sibling_hash=sibling_hash,
                        last_alerted_at=now,
                    ))
                else:
                    primary = matches[0]
                    if len(matches) > 1:
                        for dup in matches[1:]:
                            session.delete(dup)
                        session.flush()  # DELETE before UPDATE to prevent UNIQUE collision
                    primary.edited_path = edited_path
                    primary.sibling_path = sibling_path
                    primary.sibling_hash = sibling_hash
                    primary.last_alerted_at = now
            session.flush()

    def clear_clone_drift_history(
        self,
        owner_user_id: str,
        project: str,
        *,
        sibling_paths: Sequence[str] = (),
        removed_paths: Sequence[str] = (),
        case_sensitive: bool = True,
    ) -> None:
        """Reset cooldown rows when a sibling was updated or either side was removed.

        Crucially, ``sibling_paths`` (edited files) ONLY deletes rows where the path
        was the ``sibling_path``, preserving ``(edited_path, sibling_path)`` cooldowns
        across repeat edits to ``edited_path`` while ``sibling_path`` stays unchanged.
        """
        sib_raw = list(dict.fromkeys(p for p in sibling_paths if p))
        rem_raw = list(dict.fromkeys(p for p in removed_paths if p))
        if not sib_raw and not rem_raw:
            return
        with self._session_factory() as session:
            to_delete: dict[int, Any] = {}
            for row in self._query_rows_by_paths(
                session, CodeCloneDriftHistory, CodeCloneDriftHistory.sibling_path,
                owner_user_id=owner_user_id, project=project,
                paths=sib_raw, case_sensitive=case_sensitive,
            ):
                to_delete[row.id] = row
            for col in (CodeCloneDriftHistory.sibling_path, CodeCloneDriftHistory.edited_path):
                for row in self._query_rows_by_paths(
                    session, CodeCloneDriftHistory, col,
                    owner_user_id=owner_user_id, project=project,
                    paths=rem_raw, case_sensitive=case_sensitive,
                ):
                    to_delete[row.id] = row
            for row in to_delete.values():
                session.delete(row)

    # ------------------------------------------------------------ mistake guard
    def mistake_alert_history(
        self,
        owner_user_id: str,
        project: str,
        paths: Sequence[str],
        *,
        case_sensitive: bool = True,
    ) -> dict[tuple[str, str], tuple[float, datetime]]:
        """Stored ``(last_score, last_alerted_at)`` keyed by ``(norm_rel_path, source_ref)``."""
        def _k(p: str) -> str:
            return p if case_sensitive else p.casefold()

        out: dict[tuple[str, str], tuple[float, datetime]] = {}
        with self._session_factory() as session:
            rows = self._query_rows_by_paths(
                session, CodeMistakeAlertHistory, CodeMistakeAlertHistory.rel_path,
                owner_user_id=owner_user_id, project=project,
                paths=paths, case_sensitive=case_sensitive,
            )
            for row in rows:
                out[(_k(row.rel_path), row.source_ref)] = (
                    float(row.last_score or 0.0),
                    row.last_alerted_at,
                )
        return out

    def record_mistake_alerts(
        self,
        owner_user_id: str,
        project: str,
        entries: Sequence[tuple[str, str, float]],
        *,
        now: datetime,
        case_sensitive: bool = True,
    ) -> None:
        """Upsert cooldown rows ``(rel_path, source_ref, score)`` deduplicating Windows case variants."""
        if not entries:
            return
        def _k(p: str) -> str:
            return p if case_sensitive else p.casefold()

        deduped: dict[tuple[str, str], tuple[str, str, float]] = {}
        for rel_path, source_ref, score in entries:
            deduped[(_k(rel_path), source_ref)] = (rel_path, source_ref, score)

        with self._session_factory() as session:
            for rel_path, source_ref, score in deduped.values():
                matches = self._query_rows_by_paths(
                    session, CodeMistakeAlertHistory, CodeMistakeAlertHistory.rel_path,
                    owner_user_id=owner_user_id, project=project,
                    paths=[rel_path], case_sensitive=case_sensitive,
                    extra_filters=(CodeMistakeAlertHistory.source_ref == source_ref,),
                )
                if not matches:
                    session.add(CodeMistakeAlertHistory(
                        owner_user_id=owner_user_id,
                        project=project,
                        rel_path=rel_path,
                        source_ref=source_ref,
                        last_score=float(score),
                        last_alerted_at=now,
                    ))
                else:
                    primary = matches[0]
                    if len(matches) > 1:
                        for dup in matches[1:]:
                            session.delete(dup)
                        session.flush()  # DELETE before UPDATE to prevent UNIQUE collision
                    primary.rel_path = rel_path
                    primary.last_score = float(score)
                    primary.last_alerted_at = now
            session.flush()

    def clear_mistake_alert_history_for_paths(
        self,
        owner_user_id: str,
        project: str,
        paths: Sequence[str],
        *,
        case_sensitive: bool = True,
    ) -> None:
        """Drop cooldown rows for deleted files."""
        with self._session_factory() as session:
            for row in self._query_rows_by_paths(
                session, CodeMistakeAlertHistory, CodeMistakeAlertHistory.rel_path,
                owner_user_id=owner_user_id, project=project,
                paths=paths, case_sensitive=case_sensitive,
            ):
                session.delete(row)

    # ------------------------------------------------------------ doc staleness
    def get_file_snapshots(
        self,
        owner_user_id: str,
        project: str,
        paths: Sequence[str],
        *,
        case_sensitive: bool = True,
    ) -> dict[str, list[str]]:
        """Stored ``rel_path -> symbols`` keyed by normalized ``rel_path``."""
        def _k(p: str) -> str:
            return p if case_sensitive else p.casefold()

        out: dict[str, list[str]] = {}
        with self._session_factory() as session:
            for row in self._query_rows_by_paths(
                session, CodeFileSnapshot, CodeFileSnapshot.rel_path,
                owner_user_id=owner_user_id, project=project,
                paths=paths, case_sensitive=case_sensitive,
            ):
                out[_k(row.rel_path)] = list(row.symbols_json or [])
        return out

    def apply_doc_staleness_run(
        self,
        owner_user_id: str,
        project: str,
        *,
        updated_snapshots: Mapping[str, Sequence[str]],
        removed_paths: Sequence[str],
        watermark: datetime | None,
        summary: dict | None,
        now: datetime,
        case_sensitive: bool = True,
    ) -> int:
        """Atomically update ``code_file_snapshots``, advance ``KIND_DOC_STALENESS.watermark``,
        and optionally publish a staleness summary in ONE SQLite transaction."""
        for attempt in range(_SQLITE_LOCK_RETRIES):
            try:
                with self._session_factory() as session:
                    if removed_paths:
                        for row in self._query_rows_by_paths(
                            session, CodeFileSnapshot, CodeFileSnapshot.rel_path,
                            owner_user_id=owner_user_id, project=project,
                            paths=removed_paths, case_sensitive=case_sensitive,
                        ):
                            session.delete(row)
                        # Flush deletes BEFORE upsert lookup so a Windows case-variant
                        # remove+update in the same batch under autoflush=False cannot
                        # mutate a pending-deleted ORM row and lose the snapshot.
                        session.flush()

                    def _snap_k(p: str) -> str:
                        return p if case_sensitive else p.casefold()

                    dedup_snaps: dict[str, tuple[str, Sequence[str]]] = {}
                    for rel_path, symbols in updated_snapshots.items():
                        dedup_snaps[_snap_k(rel_path)] = (rel_path, symbols)

                    for rel_path, symbols in dedup_snaps.values():
                        matches = self._query_rows_by_paths(
                            session, CodeFileSnapshot, CodeFileSnapshot.rel_path,
                            owner_user_id=owner_user_id, project=project,
                            paths=[rel_path], case_sensitive=case_sensitive,
                        )
                        sym_list = sorted(set(symbols))
                        if not matches:
                            session.add(CodeFileSnapshot(
                                owner_user_id=owner_user_id,
                                project=project,
                                rel_path=rel_path,
                                symbols_json=sym_list,
                                updated_at=now,
                            ))
                        else:
                            primary = matches[0]
                            if len(matches) > 1:
                                for dup in matches[1:]:
                                    session.delete(dup)
                                session.flush()  # DELETE before UPDATE to prevent UNIQUE collision
                            primary.rel_path = rel_path
                            primary.symbols_json = sym_list
                            primary.updated_at = now

                    state = session.query(CodeScopeAnalysis).filter_by(
                        owner_user_id=owner_user_id,
                        project=project,
                        kind=KIND_DOC_STALENESS,
                    ).one_or_none()
                    if state is None:
                        state = CodeScopeAnalysis(
                            owner_user_id=owner_user_id,
                            project=project,
                            kind=KIND_DOC_STALENESS,
                            version=0,
                            delivered_version=0,
                        )
                        session.add(state)
                    if watermark is not None and (state.watermark is None or watermark > state.watermark):
                        state.watermark = watermark
                    state.last_run_at = now
                    if summary is not None:
                        state.version = (state.version or 0) + 1
                        state.summary_json = dict(summary)
                    session.flush()
                    return int(state.version or 0)
            except IntegrityError:
                if attempt + 1 >= _SQLITE_LOCK_RETRIES:
                    raise
                time.sleep(0.005 + random.uniform(0.0, 0.015))
            except OperationalError as exc:
                msg = str(exc).lower()
                if attempt + 1 < _SQLITE_LOCK_RETRIES and ("locked" in msg or "busy" in msg):
                    time.sleep(0.005 + random.uniform(0.0, 0.015))
                    continue
                raise
        return 0

    def claim_undelivered(self, owner_user_id: str, project: str,
                          kind: str = KIND_DUPLICATES) -> str | None:
        """The stored summary of one ``kind`` if it was not delivered yet, claiming it.

        One indexed read answers "nothing to deliver" (the common case). Otherwise a
        conditional UPDATE decides who gets it: only the statement that moves
        ``delivered_version`` up to the version it read changes a row, so of any number
        of concurrent callers exactly one receives the text and the rest get None,
        whichever client or machine they are."""
        with self._session_factory() as session:
            row = session.query(
                CodeScopeAnalysis.version, CodeScopeAnalysis.delivered_version,
                CodeScopeAnalysis.summary_json,
            ).filter_by(owner_user_id=owner_user_id, project=project, kind=kind).first()
            if row is None:
                return None
            version, delivered, summary = row
            if (version or 0) <= (delivered or 0):
                return None
            claimed = session.query(CodeScopeAnalysis).filter(
                CodeScopeAnalysis.owner_user_id == owner_user_id,
                CodeScopeAnalysis.project == project,
                CodeScopeAnalysis.kind == kind,
                or_(CodeScopeAnalysis.delivered_version.is_(None),
                    CodeScopeAnalysis.delivered_version < version),
            ).update({CodeScopeAnalysis.delivered_version: version},
                     synchronize_session=False)
            text = (summary or {}).get("text") if isinstance(summary, dict) else None
            return text if claimed == 1 and text else None

    def claim_all_undelivered(
        self,
        owner_user_id: str,
        project: str,
        *,
        max_chars: int = MAX_SCOPE_NOTICE_CHARS,
    ) -> str | None:
        """Atomically claim undelivered summaries across all kinds within ``max_chars``.

        Fast path (nothing undelivered): executes EXACTLY ONE indexed SELECT on the
        prefix ``(owner_user_id, project)`` of ``uq_code_scope_analysis`` and 0 writes.

        Slow path (one or more undelivered rows): packs highest-priority notices within
        ``max_chars`` FIRST, then conditionally UPDATEs ``delivered_version`` ONLY for
        the packed rows inside one transaction. Overflow kinds remain undelivered for
        the next search instead of being silently dropped. A single claimed kind is
        returned verbatim (no extra wrapper header).
        """
        for attempt in range(_SQLITE_LOCK_RETRIES):
            try:
                with self._session_factory() as session:
                    rows = session.query(
                        CodeScopeAnalysis.kind,
                        CodeScopeAnalysis.version,
                        CodeScopeAnalysis.delivered_version,
                        CodeScopeAnalysis.summary_json,
                    ).filter(
                        CodeScopeAnalysis.owner_user_id == owner_user_id,
                        CodeScopeAnalysis.project == project,
                    ).all()
                    undelivered = [
                        (kind, int(version or 0), summary)
                        for kind, version, delivered, summary in rows
                        if (version or 0) > (delivered or 0)
                    ]
                    if not undelivered:
                        return None

                    undelivered.sort(
                        key=lambda item: (KIND_PRIORITY.get(item[0], 99), item[0])
                    )

                    blank_rows: list[tuple[str, int]] = []
                    packed: list[tuple[str, int, str]] = []
                    used_chars = 0
                    budget = max(16, int(max_chars))

                    for kind, version, summary in undelivered:
                        raw_text = (
                            summary.get("text") if isinstance(summary, dict) else None
                        )
                        text = str(raw_text).strip() if raw_text else ""
                        if not text:
                            blank_rows.append((kind, version))
                            continue
                        if not packed:
                            # Always pack item #1 so a single oversized notice never
                            # starves the queue permanently.
                            if len(text) > budget:
                                text = text[:max(1, budget - 3)].rstrip() + "..."
                            packed.append((kind, version, text))
                            used_chars = len(text)
                            continue
                        needed = 2 + len(text)  # "\n\n" + text
                        if used_chars + needed <= budget:
                            packed.append((kind, version, text))
                            used_chars += needed

                    # Quietly advance blank undelivered rows so they never wedge the fast path.
                    for kind, version in blank_rows:
                        session.query(CodeScopeAnalysis).filter(
                            CodeScopeAnalysis.owner_user_id == owner_user_id,
                            CodeScopeAnalysis.project == project,
                            CodeScopeAnalysis.kind == kind,
                            or_(
                                CodeScopeAnalysis.delivered_version.is_(None),
                                CodeScopeAnalysis.delivered_version < version,
                            ),
                        ).update(
                            {CodeScopeAnalysis.delivered_version: version},
                            synchronize_session=False,
                        )

                    claimed_texts: list[str] = []
                    for kind, version, text in packed:
                        claimed = session.query(CodeScopeAnalysis).filter(
                            CodeScopeAnalysis.owner_user_id == owner_user_id,
                            CodeScopeAnalysis.project == project,
                            CodeScopeAnalysis.kind == kind,
                            or_(
                                CodeScopeAnalysis.delivered_version.is_(None),
                                CodeScopeAnalysis.delivered_version < version,
                            ),
                        ).update(
                            {CodeScopeAnalysis.delivered_version: version},
                            synchronize_session=False,
                        )
                        if claimed == 1:
                            claimed_texts.append(text)
                    if claimed_texts:
                        return (
                            claimed_texts[0]
                            if len(claimed_texts) == 1
                            else "\n\n".join(claimed_texts)
                        )
                    # Another concurrent thread won the top-priority item(s) while overflow
                    # kinds may still be undelivered: retry cleanly to claim any remainder.
                    if len(undelivered) > len(packed) and attempt + 1 < _SQLITE_LOCK_RETRIES:
                        continue
                    return None
            except OperationalError as exc:
                msg = str(exc).lower()
                if attempt + 1 < _SQLITE_LOCK_RETRIES and ("locked" in msg or "busy" in msg):
                    time.sleep(0.005 + random.uniform(0.0, 0.015))
                    continue
                raise
        return None

    def clear(self, owner_user_id: str, project: str) -> None:
        spellings = [project]
        try:
            canonical = canonicalize_scope_path(project)
            if canonical and canonical not in spellings:
                spellings.append(canonical)
        except ValueError:
            pass
        with self._session_factory() as session:
            for model in (
                CodeDuplicatePair,
                CodeScopeAnalysis,
                CodeFileSnapshot,
                CodeCloneDriftHistory,
                CodeMistakeAlertHistory,
            ):
                session.query(model).filter(
                    model.owner_user_id == owner_user_id,
                    model.project.in_(spellings),
                ).delete(synchronize_session=False)


def claim_scope_notice(owner_user_id: str | None, scope: str | None, *,
                       store: CodeAnalysisStore | None = None) -> str | None:
    """The deliver-once summary for one scope, for a route to attach to its response.

    ``scope`` is the scope that actually holds the data (the resolved ancestor when a
    subdirectory search was redirected); its canonical spelling is the analysis key. An
    ambiguous call (no owner, no single scope) gets nothing. This sits on the search hot
    path, so it never raises: any failure is logged and reads as "nothing to deliver"."""
    if not owner_user_id or not scope:
        return None
    try:
        try:
            project = canonicalize_scope_path(scope) or scope
        except ValueError:
            project = scope  # not a path scope: the name as given
        return (store or CodeAnalysisStore()).claim_all_undelivered(owner_user_id, project)
    except Exception:  # noqa: BLE001 - never fail a search over a notification
        logger.warning("scope notice lookup failed scope=%s", scope, exc_info=True)
        return None
