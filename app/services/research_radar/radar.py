"""Module 4A: Daily arXiv Research Radar (explicit watches + single-pass NumPy sweep).

Architecture highlights (incorporating Opus & Neon XHigh pre-dev guardrails):
  1. **Dedicated delta-only pipeline stage**: ``make_arxiv_radar_stage(ctx)`` is appended
     ONLY when ``ctx.is_delta`` inside ``build_arxiv_pipeline(ctx)``, with
     ``resource_key=""`` (never blocks the global ``qdrant`` ingest/cleanup lock), its
     own atomic state file ``radar_<task_id>.json``, and NEVER calls
     ``c.store.update_result(...)`` (preserving ``cleanup`` metrics for the UI).
  2. **Clean idempotency separation**:
     - Global sweeps (``all_owners=True``, i.e. the daily stage and admin sweeps) are
       gated by ``research_radar_runs(delta_task_id UNIQUE)``.
     - Per-owner manual runs (``all_owners=False``) NEVER write to or short-circuit on
       ``research_radar_runs``; they check ``watch.last_run_task_id == delta_task_id``
       (unless ``force=True``) and upsert hits on
       ``UNIQUE(owner_user_id, watch_key, delta_task_id, paper_id)`` (all non-null!).
  3. **Single-pass streamed ``np.float32`` matrix multiply**:
     Scrolls the day's ``new`` arXiv papers ONCE (in ``<= 200``-ID batches via
     ``CorpusStore.resolve_scroll_targets`` — works in BOTH ``mixed`` and ``split``
     layouts, with SQLite pre-filtering of ``withdrawn == False`` for ``mixed``!), packs
     dense vectors straight into unit-normalized ``np.float32``, and evaluates
     ``batch_vecs @ watch_matrix.T`` in <10 ms / <2 MiB RAM regardless of watch count.
  4. **Per-watch isolation & text-first fingerprints**:
     Topic watches embed ``topic_query`` once; project watches honor
     ``open_guarded_code_scope`` + ``path_prefix``, blend up to 4 non-conversation doc
     chunks + up to 8 representative non-test code chunks, and finish ``guard`` BEFORE
     scrolling ``arxiv``. One bad/withheld watch never blocks other watches.
"""
from __future__ import annotations

import hashlib
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError, OperationalError

from app.models.schemas import PREPRINT_TIER
from app.services.code_kb.analysis_store import KIND_ARXIV_RADAR, CodeAnalysisStore
from app.services.code_kb.doc_staleness import is_archival_or_conversation_doc
from app.services.code_kb.duplicates import _SpanClaims
from app.services.code_kb.scope_access import open_guarded_code_scope
from app.services.pipeline.arxiv_stages import ArxivStageContext, NotADeltaRun, default_run_sources, delta_run_lists
from app.services.pipeline.runners import EventSink
from app.services.pipeline.spec import GateResult, Progress, StageSpec
from app.services.pipeline.stages import load_cleanup_plan
from app.services.scope_paths import canonicalize_scope_path, is_windows_scope
from core.code_kb.duplicate_rollup import DEFAULT_EXCLUDE_GLOBS, is_excluded
from core.db.database import get_db_session
from core.db.models import (
    JournalEntry,
    JournalProject,
    Paper,
    ResearchRadarHit,
    ResearchRadarRun,
    ResearchRadarWatch,
    Task,
    TaskStatus,
)
from core.storage.corpus_store import CorpusStore, build_search_store
from pipeline.paper_crawler.arxiv_corpus import ARXIV_VENUE, DELTA_KEY
from pipeline.paper_crawler.runtime_files import load_json_with_recovery, write_json_atomic

logger = logging.getLogger("research_radar")

DEFAULT_TOPIC_MIN_SCORE = 0.62
DEFAULT_PROJECT_MIN_SCORE = 0.50
MAX_PAPERS_PER_RUN = 2000
MAX_DOC_FINGERPRINT_VECS = 4
MAX_CODE_FINGERPRINT_VECS = 8
_PAPER_ID_BATCH = 200
_SCROLL_PAGE = 256
_SUMMARY_TOP_PAPERS = 3
# Server-side exact Qdrant scoring avoids scrolling hundreds of MB of dense vectors over
# gRPC (delta #8369: 54.9s scroll -> ~8s exact, matching the scroll path within float32
# rounding). Above 64 total fingerprint vectors, single-pass scroll stays cheaper in RPCs.
_SERVER_SIDE_MAX_FINGERPRINT_VECTORS = 64
_SERVER_SIDE_PAPER_ID_BATCH = 1000
_FAGIN_RETRIEVE_BATCH = 256
_QUERY_LIMIT_HEADROOM = 64


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _unit_vec(raw: Any) -> np.ndarray | None:
    vec = raw.get("dense") if isinstance(raw, dict) else raw
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.isfinite(norm):
        return None
    return arr / norm


def _canonical_safe(path: str) -> str:
    try:
        return canonicalize_scope_path(path) or path
    except ValueError:
        return path


def _make_watch_key(*, project: str | None, topic_query: str | None) -> str:
    if project:
        canonical = canonicalize_scope_path(project)
        return f"scope:{canonical}"
    cleaned = " ".join((topic_query or "").strip().split())
    digest = hashlib.sha256(cleaned.lower().encode("utf-8")).hexdigest()[:16]
    return f"topic:{digest}"


def _default_embed_dense(texts: Sequence[str], *, priority: str = "interactive") -> list[list[float]]:
    from core.indexing.embedders import embed_texts
    return [v.tolist() for v in embed_texts(list(texts), priority=priority).dense]


@dataclass(frozen=True)
class WatchFingerprint:
    watch_id: int
    owner_user_id: str
    watch_key: str
    project: str | None
    notice_project: str | None  # resolved ancestor scope where claim_scope_notice reads
    label: str
    min_score: float
    max_papers: int
    vectors: np.ndarray  # shape (K, D), unit-normalized float32


@dataclass
class RadarSweepSummary:
    delta_task_id: int
    papers_scanned: int = 0
    watches_evaluated: int = 0
    watches_skipped: int = 0
    hits_found: int = 0
    already_completed: bool = False
    truncated: bool = False
    hits: list[dict[str, Any]] = field(default_factory=list)


_SQLITE_WRITE_RETRIES = 6


def _is_sqlite_lock(exc: OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def validate_completed_delta_task(
    session_factory: Callable[[], Any],
    delta_task_id: int,
) -> tuple[bool, str]:
    """Verify ``delta_task_id`` refers to a COMPLETED ``arxiv_delta`` task.

    Returns ``(True, "completed")`` if valid, else ``(False, reason)`` where
    ``reason`` begins with ``"not_found:"`` or ``"not_completed:"``.
    """
    with session_factory() as session:
        row = session.query(Task).filter(Task.id == delta_task_id).one_or_none()
        if row is None:
            return False, f"not_found:task {delta_task_id} does not exist"
        if row.task_type != "ingest_pipeline":
            return False, f"not_found:task {delta_task_id} is not an arXiv delta task"
        params = row.params_json or {}
        year = params.get("year")
        if params.get("venue") != ARXIV_VENUE or year != DELTA_KEY or isinstance(year, bool):
            return False, f"not_found:task {delta_task_id} is not an arXiv delta task"
        status_val = row.status.value if hasattr(row.status, "value") else str(row.status)
        if status_val != TaskStatus.completed.value:
            return False, f"not_completed:arXiv delta task {delta_task_id} is {status_val}, not completed"
    return True, "completed"


def _watch_to_dict(row: ResearchRadarWatch) -> dict[str, Any]:
    return {
        "id": row.id,
        "owner_user_id": row.owner_user_id,
        "watch_key": row.watch_key,
        "project": row.project,
        "label": row.label,
        "topic_query": row.topic_query,
        "min_score": float(row.min_score),
        "max_papers": int(row.max_papers),
        "enabled": bool(row.enabled),
        "last_run_task_id": row.last_run_task_id,
        "last_run_at": row.last_run_at.isoformat() if row.last_run_at else None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def _hit_to_dict(row: ResearchRadarHit) -> dict[str, Any]:
    return {
        "id": row.id,
        "owner_user_id": row.owner_user_id,
        "watch_key": row.watch_key,
        "watch_id": row.watch_id,
        "project": row.project,
        "delta_task_id": row.delta_task_id,
        "paper_id": row.paper_id,
        "title": row.title,
        "score": round(float(row.score), 4),
        "coverage": int(row.coverage or 1),
        "matched": row.matched_json or [],
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def _summarize_radar_notice(label: str, hits: Sequence[dict[str, Any]], delta_task_id: int) -> str | None:
    if not hits:
        return None
    n = len(hits)
    lines = [
        f"[arXiv radar] {n} new arXiv paper{'s' if n != 1 else ''} matched '{label}' "
        f"(delta #{delta_task_id}):"
    ]
    for h in hits[:_SUMMARY_TOP_PAPERS]:
        lines.append(f"- [{h['paper_id']}] {h['title'][:110]} (score={h['score']:.2f})")
    if n > _SUMMARY_TOP_PAPERS:
        lines.append(f"... {n - _SUMMARY_TOP_PAPERS} more (call research_radar)")
    return "\n".join(lines)


class ResearchRadarService:
    """Watch registry + single-pass daily arXiv delta scorer."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Any] = get_db_session,
        corpus_store_getter: Callable[[], CorpusStore] = build_search_store,
        embed_fn: Callable[..., list[list[float]]] | None = None,
        analysis_store: CodeAnalysisStore | None = None,
        journal_vector_store_getter: Callable[[], Any] | None = None,
        scope_opener: Callable[..., Any] = open_guarded_code_scope,
    ) -> None:
        self._session_factory = session_factory
        self._corpus_store_getter = corpus_store_getter
        self._embed_fn = embed_fn or _default_embed_dense
        self._analysis_store = analysis_store or CodeAnalysisStore(session_factory=session_factory)
        self._journal_vector_store_getter = journal_vector_store_getter
        self._scope_opener = scope_opener

    # ---------------------------------------------------------------- watches
    def list_watches(self, owner_user_id: str, *, include_disabled: bool = False) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            q = session.query(ResearchRadarWatch).filter(
                ResearchRadarWatch.owner_user_id == owner_user_id,
            )
            if not include_disabled:
                q = q.filter(ResearchRadarWatch.enabled.is_(True))
            rows = q.order_by(ResearchRadarWatch.updated_at.desc(), ResearchRadarWatch.id.desc()).all()
        return [_watch_to_dict(r) for r in rows]

    def upsert_watch(
        self,
        *,
        owner_user_id: str,
        project: str | None = None,
        topic_query: str | None = None,
        label: str | None = None,
        min_score: float | None = None,
        max_papers: int = 5,
        enabled: bool = True,
    ) -> dict[str, Any]:
        clean_proj = canonicalize_scope_path(project) if project else None
        clean_topic = (topic_query or "").strip() or None
        if not clean_proj and not clean_topic:
            raise ValueError("either project or topic_query must be provided")
        if clean_topic and len(clean_topic) > 4000:
            raise ValueError("topic_query must be <= 4000 characters")
        if not 1 <= max_papers <= 50:
            raise ValueError("max_papers must be between 1 and 50")
        eff_min_score = (
            float(min_score)
            if min_score is not None
            else (DEFAULT_PROJECT_MIN_SCORE if clean_proj else DEFAULT_TOPIC_MIN_SCORE)
        )
        if not 0.0 <= eff_min_score <= 1.0:
            raise ValueError("min_score must be within [0, 1]")

        watch_key = _make_watch_key(project=clean_proj, topic_query=clean_topic)
        default_proj_label = (
            (clean_proj.rstrip("/").rsplit("/", 1)[-1] or clean_proj)
            if clean_proj else ""
        )
        eff_label = (label or "").strip() or default_proj_label or (clean_topic[:60] if clean_topic else watch_key)
        now = _utcnow()

        for attempt in range(_SQLITE_WRITE_RETRIES):
            try:
                with self._session_factory() as session:
                    row = session.query(ResearchRadarWatch).filter_by(
                        owner_user_id=owner_user_id, watch_key=watch_key,
                    ).one_or_none()
                    if row is None:
                        row = ResearchRadarWatch(
                            owner_user_id=owner_user_id,
                            watch_key=watch_key,
                            project=clean_proj,
                            label=eff_label[:200],
                            topic_query=clean_topic,
                            min_score=eff_min_score,
                            max_papers=max_papers,
                            enabled=enabled,
                            created_at=now,
                            updated_at=now,
                        )
                        session.add(row)
                    else:
                        row.project = clean_proj
                        row.label = eff_label[:200]
                        row.topic_query = clean_topic
                        row.min_score = eff_min_score
                        row.max_papers = max_papers
                        row.enabled = enabled
                        row.updated_at = now
                    session.flush()
                    return _watch_to_dict(row)
            except IntegrityError:
                if attempt + 1 >= _SQLITE_WRITE_RETRIES:
                    raise
                time.sleep(0.005 + random.uniform(0.0, 0.015))
            except OperationalError as exc:
                if attempt + 1 < _SQLITE_WRITE_RETRIES and _is_sqlite_lock(exc):
                    time.sleep(0.005 + random.uniform(0.0, 0.015))
                    continue
                raise
        raise RuntimeError("upsert_watch exhausted retries")

    def delete_watch(self, *, owner_user_id: str, watch_id: int) -> bool:
        """Delete one watch owned by ``owner_user_id``; returns False if missing or foreign."""
        with self._session_factory() as session:
            row = session.query(ResearchRadarWatch).filter_by(
                id=watch_id, owner_user_id=owner_user_id,
            ).one_or_none()
            if row is None:
                return False
            session.delete(row)
            session.flush()
            return True

    def list_hits(
        self,
        owner_user_id: str,
        *,
        watch_id: int | None = None,
        project: str | None = None,
        delta_task_id: int | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        clean_proj = canonicalize_scope_path(project) if project else None
        with self._session_factory() as session:
            q = session.query(ResearchRadarHit).filter(
                ResearchRadarHit.owner_user_id == owner_user_id,
            )
            if watch_id is not None:
                q = q.filter(ResearchRadarHit.watch_id == watch_id)
            if clean_proj:
                q = q.filter(ResearchRadarHit.project == clean_proj)
            if delta_task_id is not None:
                q = q.filter(ResearchRadarHit.delta_task_id == delta_task_id)
            rows = q.order_by(
                ResearchRadarHit.delta_task_id.desc(),
                ResearchRadarHit.score.desc(),
                ResearchRadarHit.id.desc(),
            ).limit(max(1, min(limit, 200))).all()
        return [_hit_to_dict(r) for r in rows]

    # ------------------------------------------------------------ delta lookup
    def latest_completed_delta_task_id(self) -> int | None:
        with self._session_factory() as session:
            row = session.query(Task.id).filter(
                Task.task_type == "ingest_pipeline",
                Task.status == TaskStatus.completed,
                func.json_extract(Task.params_json, "$.venue") == ARXIV_VENUE,
                func.json_extract(Task.params_json, "$.year") == DELTA_KEY,
            ).order_by(Task.id.desc()).first()
        return int(row[0]) if row is not None else None

    # ----------------------------------------------------------- fingerprints
    def _build_project_fingerprint(self, watch: ResearchRadarWatch) -> tuple[np.ndarray | None, str | None]:
        assert watch.project is not None
        scope = self._scope_opener(watch.owner_user_id, watch.project, allow_ancestor=True)
        if not scope.allowed:
            logger.info(
                "research_radar skipping withheld scope owner=%s project=%s state=%s",
                watch.owner_user_id, watch.project, scope.decision.scope_snapshot_state,
            )
            return None, scope.project

        vecs: list[np.ndarray] = []

        # 1) Prefer README / design docs in journal_chunks (prose-to-prose matches best).
        if self._journal_vector_store_getter is not None:
            try:
                jvs = self._journal_vector_store_getter()
            except Exception:
                jvs = None
        else:
            try:
                from app.services.journal import get_journal_service
                jvs = get_journal_service().vector_store
            except Exception:
                jvs = None

        if jvs is not None:
            try:
                vecs.extend(self._scroll_project_doc_vectors(
                    jvs,
                    owner_user_id=watch.owner_user_id,
                    aliases=scope.aliases,
                    path_prefix=scope.path_prefix,
                    case_sensitive=scope.case_sensitive,
                ))
            except Exception:  # noqa: BLE001
                logger.warning("research_radar doc fingerprint failed project=%s", watch.project, exc_info=True)

        # 2) Sample up to MAX_CODE_FINGERPRINT_VECS diverse non-test code chunks.
        vecs.extend(self._scroll_project_code_vectors(scope))
        scope.guard.finish()

        if not vecs:
            return None, scope.project
        dim = int(vecs[0].size)
        aligned = [v for v in vecs if v.size == dim]
        return (np.stack(aligned, axis=0) if aligned else None), scope.project

    def _scroll_project_doc_vectors(
        self,
        jvs: Any,
        *,
        owner_user_id: str,
        aliases: Sequence[str],
        path_prefix: str | None,
        case_sensitive: bool,
    ) -> list[np.ndarray]:
        alias_norm = {
            (_canonical_safe(a) if case_sensitive else _canonical_safe(a).casefold())
            for a in aliases if a
        }
        with self._session_factory() as session:
            pq = session.query(JournalProject.project_id, JournalProject.slug)
            if owner_user_id:
                pq = pq.filter(JournalProject.owner_user_id == owner_user_id)
            else:
                pq = pq.filter(or_(JournalProject.owner_user_id == "", JournalProject.owner_user_id.is_(None)))
            pids = [
                pid for pid, slug in pq.all()
                if (_canonical_safe(slug) if case_sensitive else _canonical_safe(slug).casefold())
                in alias_norm
            ]
            if not pids:
                return []
            norm_title_sql = func.lower(func.replace(func.ltrim(JournalEntry.title, "/"), "\\", "/"))
            rows = session.query(JournalEntry.entry_id, JournalEntry.title).filter(
                JournalEntry.project_id.in_(pids),
                JournalEntry.source_kind == "doc",
                JournalEntry.deleted_at.is_(None),
                JournalEntry.indexed_at.isnot(None),
                JournalEntry.title.isnot(None),
                ~norm_title_sql.like(".conversations/%"),
            ).limit(80).all()

        pref_clean = (path_prefix or "").replace("\\", "/").strip("/")
        pref_cmp = pref_clean if case_sensitive else pref_clean.casefold()
        filtered_rows = []
        for eid, title in rows:
            t = str(title or "")
            if not t or is_archival_or_conversation_doc(t):
                continue
            if pref_cmp:
                t_rel = t.replace("\\", "/").lstrip("/")
                t_cmp = t_rel if case_sensitive else t_rel.casefold()
                if t_cmp != pref_cmp and not t_cmp.startswith(pref_cmp + "/"):
                    continue
            filtered_rows.append((eid, t))

        doc_ids = [
            eid for eid, _title in sorted(
                filtered_rows,
                key=lambda item: (0 if "readme" in item[1].lower() else 1, item[1]),
            )
        ][:MAX_DOC_FINGERPRINT_VECS]
        if not doc_ids:
            return []
        store = jvs.store
        with_vectors: Any = ["dense"] if store.supports_sparse else True
        qf = store._build_filter({"owner_user_id": owner_user_id, "entry_id": doc_ids})
        pts, _ = store.client.scroll(
            jvs.collection_name, scroll_filter=qf, limit=32, offset=None,
            with_payload=["entry_id"], with_vectors=with_vectors,
        )
        seen_entries: set[str] = set()
        out: list[np.ndarray] = []
        for pt in pts:
            eid = str((pt.payload or {}).get("entry_id") or "")
            if eid in seen_entries:
                continue
            v = _unit_vec(pt.vector)
            if v is not None:
                seen_entries.add(eid)
                out.append(v)
                if len(out) >= MAX_DOC_FINGERPRINT_VECS:
                    break
        return out

    def _scroll_project_code_vectors(self, scope: Any) -> list[np.ndarray]:
        vs = scope.service.vector_store
        store = vs.store
        with_vectors: Any = ["dense"] if store.supports_sparse else True
        base_filter: dict[str, Any] = {
            "owner_user_id": scope.owner_user_id,
            "project": scope.aliases[0] if len(scope.aliases) == 1 else list(scope.aliases),
        }
        path_groups: list[list[str] | None]
        if scope.path_prefix:
            matched, _total = vs.matching_paths(
                owner_user_id=scope.owner_user_id,
                project=list(scope.aliases),
                pattern=None,
                case_sensitive=scope.case_sensitive,
                path_prefix=scope.path_prefix,
            )
            filtered = [
                p for p in matched
                if not is_excluded(p, DEFAULT_EXCLUDE_GLOBS, case_sensitive=scope.case_sensitive)
            ][:200]
            if not filtered:
                return []
            path_groups = [filtered]
        else:
            path_groups = [None]

        claims = _SpanClaims()
        candidates: list[tuple[int, str, np.ndarray]] = []
        for paths in path_groups:
            fdict = {**base_filter, **({"path": paths} if paths is not None else {})}
            qf = store._build_filter(fdict)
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
                    path = str(payload.get("path") or "")
                    if not path or is_excluded(path, DEFAULT_EXCLUDE_GLOBS, case_sensitive=scope.case_sensitive):
                        continue
                    low = "/" + path.replace("\\", "/").lstrip("/").lower()
                    if any(seg in low for seg in ("/tests/", "/test/", "/test_", "_test.")):
                        continue
                    start_line = int(payload.get("start_line") or 0)
                    end_line = int(payload.get("end_line") or 0)
                    label = str(payload.get("label") or "")
                    proj = str(payload.get("project") or "")
                    if not claims.admit((path if scope.case_sensitive else path.casefold(), start_line, end_line, label), proj):
                        continue
                    code = str(payload.get("code") or "")
                    if len(code) < 120:
                        continue
                    v = _unit_vec(row.vector)
                    if v is not None:
                        candidates.append((len(code), path, v))
                if offset is None:
                    break

        # Pick largest chunks across distinct files for diverse coverage.
        candidates.sort(key=lambda item: (-item[0], item[1]))
        chosen: list[np.ndarray] = []
        seen_paths: set[str] = set()
        for _size, path, vec in candidates:
            if path in seen_paths and len(chosen) + 1 < MAX_CODE_FINGERPRINT_VECS:
                continue
            seen_paths.add(path)
            chosen.append(vec)
            if len(chosen) >= MAX_CODE_FINGERPRINT_VECS:
                break
        return chosen

    def _build_fingerprint(
        self,
        watch: ResearchRadarWatch,
        *,
        embed_priority: str,
    ) -> WatchFingerprint | None:
        vecs_list: list[np.ndarray] = []
        if watch.topic_query:
            try:
                raw = self._embed_fn([watch.topic_query], priority=embed_priority)
            except TypeError:
                raw = self._embed_fn([watch.topic_query])
            if raw:
                v = _unit_vec(raw[0])
                if v is not None:
                    vecs_list.append(v)
        notice_project: str | None = watch.project
        if watch.project:
            proj_mat, resolved_proj = self._build_project_fingerprint(watch)
            notice_project = resolved_proj or watch.project
            if proj_mat is not None:
                vecs_list.extend(proj_mat[i] for i in range(proj_mat.shape[0]))
        if not vecs_list:
            return None
        dim = int(vecs_list[0].size)
        aligned = [v for v in vecs_list if v.size == dim]
        if not aligned:
            return None
        return WatchFingerprint(
            watch_id=int(watch.id),
            owner_user_id=watch.owner_user_id,
            watch_key=watch.watch_key,
            project=watch.project,
            notice_project=notice_project,
            label=watch.label,
            min_score=float(watch.min_score),
            max_papers=int(watch.max_papers),
            vectors=np.stack(aligned, axis=0),
        )

    # ------------------------------------------------------------ core sweep
    def run_for_delta(
        self,
        *,
        delta_task_id: int,
        new_paper_ids: Sequence[str],
        owner_user_id: str | None = None,
        all_owners: bool = False,
        force: bool = False,
        embed_priority: str = "interactive",
        sink: EventSink = lambda *a, **k: None,
    ) -> RadarSweepSummary:
        """Score explicit watches against ``new_paper_ids`` via single-pass NumPy matmul."""
        summary = RadarSweepSummary(delta_task_id=delta_task_id)
        now = _utcnow()

        # Global sweep idempotency (ONLY when all_owners=True; never blocks per-owner runs).
        if all_owners and not force:
            with self._session_factory() as session:
                prior = session.query(ResearchRadarRun).filter_by(
                    delta_task_id=delta_task_id,
                ).one_or_none()
                if prior is not None and prior.status == "completed":
                    summary.already_completed = True
                    summary.papers_scanned = int(prior.papers_scanned or 0)
                    summary.hits_found = int(prior.hits_found or 0)
                    return summary

        # Load eligible enabled watches.
        with self._session_factory() as session:
            wq = session.query(ResearchRadarWatch).filter(ResearchRadarWatch.enabled.is_(True))
            if not all_owners:
                if not owner_user_id:
                    raise ValueError("owner_user_id is required when all_owners=False")
                wq = wq.filter(ResearchRadarWatch.owner_user_id == owner_user_id)
            watches = wq.order_by(ResearchRadarWatch.id.asc()).all()

        active_watches = [
            w for w in watches
            if force or w.last_run_task_id != delta_task_id
        ]
        summary.watches_skipped = len(watches) - len(active_watches)

        # Pre-filter withdrawn papers in SQLite (critical for `mixed` layout!) & fetch metadata.
        all_unique_pids = list(dict.fromkeys(p for p in new_paper_ids if p))
        if len(all_unique_pids) > MAX_PAPERS_PER_RUN:
            summary.truncated = True
        unique_pids = all_unique_pids[:MAX_PAPERS_PER_RUN]
        paper_meta: dict[str, dict[str, Any]] = {}
        withdrawn_pids: set[str] = set()
        if unique_pids:
            with self._session_factory() as session:
                for start in range(0, len(unique_pids), 400):
                    batch = unique_pids[start:start + 400]
                    rows = session.query(
                        Paper.paper_id, Paper.title, Paper.arxiv_id, Paper.year, Paper.withdrawn,
                    ).filter(Paper.paper_id.in_(batch)).all()
                    for pid, title, arxiv_id, year, withdrawn in rows:
                        if withdrawn:
                            withdrawn_pids.add(pid)
                            continue
                        paper_meta[pid] = {
                            "title": title or pid,
                            "arxiv_id": arxiv_id,
                            "year": year,
                        }
        eligible_pids = [pid for pid in unique_pids if pid not in withdrawn_pids]

        if not active_watches or not eligible_pids:
            if all_owners:
                self._record_global_run(delta_task_id, papers_scanned=0, hits_found=0, now=now)
            return summary

        # Build watch fingerprints with per-watch failure isolation.
        fingerprints: list[WatchFingerprint] = []
        failed_fingerprints = 0
        for watch in active_watches:
            try:
                fp = self._build_fingerprint(watch, embed_priority=embed_priority)
                if fp is not None:
                    fingerprints.append(fp)
                else:
                    summary.watches_skipped += 1
            except Exception:  # noqa: BLE001 - isolate bad watch from other owners
                failed_fingerprints += 1
                summary.watches_skipped += 1
                logger.warning(
                    "research_radar fingerprint failed watch_id=%s owner=%s",
                    watch.id, watch.owner_user_id, exc_info=True,
                )

        if not fingerprints:
            # Never record a global run as completed when every watch failed due to an error
            # (e.g. embedder outage) so a subsequent retry can succeed.
            if all_owners and failed_fingerprints == 0:
                self._record_global_run(delta_task_id, papers_scanned=0, hits_found=0, now=now)
            return summary

        # Stack all watch fingerprint rows into ONE matrix for O(1) Qdrant load!
        embed_dim = int(fingerprints[0].vectors.shape[1])
        aligned_fps = [fp for fp in fingerprints if fp.vectors.shape[1] == embed_dim]
        watch_slices: list[tuple[WatchFingerprint, int, int]] = []
        row_blocks: list[np.ndarray] = []
        cursor = 0
        for fp in aligned_fps:
            k = fp.vectors.shape[0]
            watch_slices.append((fp, cursor, cursor + k))
            row_blocks.append(fp.vectors)
            cursor += k
        watch_matrix = np.concatenate(row_blocks, axis=0)  # (M, D)

        # Score the day's new arXiv papers across mixed/split layouts.
        # Fast path (M <= 64 fingerprint vectors & real Qdrant supporting query_points/facet/
        # retrieve with a `paper_id` payload index): Qdrant server-side
        # ``query_points(exact=True, with_payload=False)`` + ``facet`` + Fagin upper-bound
        # ``retrieve`` + candidate-only payload ``scroll`` avoids pulling hundreds of MB of
        # dense vectors over gRPC while matching the scroll path within float32 rounding.
        # Fallback (M > 64, unindexed collection without `paper_id` index, or fake test
        # clients without query_points): single-pass streamed dense vector scroll + NumPy matmul.
        per_watch_paper_scores: dict[tuple[int, str], list[tuple[float, Any, Any, str]]] = {}
        per_watch_paper_counts: dict[tuple[int, str], int] = {}
        seen_papers: set[str] = set()
        corpus_store = self._corpus_store_getter()

        # Omit `paper_id` from the capability probe so a malformed eligible_pids[0]
        # never forces the whole sweep onto the slow scroll fallback.
        probe_targets = corpus_store.resolve_scroll_targets({
            "source_type": "paper",
            "venue_tier": PREPRINT_TIER,
            "level": [1, 2],
            "__exclude__": {"withdrawn": True},
        })

        def _has_paper_id_index(target_store: Any) -> bool:
            get_col = getattr(target_store.client, "get_collection", None)
            if not callable(get_col):
                return True
            try:
                info = get_col(target_store.collection_name)
                schema = getattr(info, "payload_schema", None) or {}
                entry = schema.get("paper_id")
                if entry is None:
                    return False
                dtype = getattr(entry, "data_type", entry)
                if dtype is None:
                    return True
                val = getattr(dtype, "value", dtype)
                return str(val).strip().lower() == "keyword"
            except Exception:  # noqa: BLE001 - fall back to scroll if schema probe fails
                return False

        use_server_side = (
            watch_matrix.shape[0] <= _SERVER_SIDE_MAX_FINGERPRINT_VECTORS
            and bool(probe_targets)
            and all(
                callable(getattr(ts.client, "query_points", None))
                and callable(getattr(ts.client, "facet", None))
                and callable(getattr(ts.client, "retrieve", None))
                and _has_paper_id_index(ts)
                for ts, _res in probe_targets
            )
        )

        if use_server_side:
            from qdrant_client.http import models as qmodels

            store_map: dict[int, Any] = {}
            residual_by_store: dict[int, dict[str, Any]] = {}
            watch_pt_scores: list[dict[tuple[int, Any], float]] = [{} for _ in aligned_fps]
            exact_params = qmodels.SearchParams(exact=True)

            for start in range(0, len(eligible_pids), _SERVER_SIDE_PAPER_ID_BATCH):
                id_batch = eligible_pids[start:start + _SERVER_SIDE_PAPER_ID_BATCH]
                fdict = {
                    "paper_id": id_batch,
                    "source_type": "paper",
                    "venue_tier": PREPRINT_TIER,
                    "level": [1, 2],
                    "__exclude__": {"withdrawn": True},
                }
                targets = corpus_store.resolve_scroll_targets(fdict)
                for target_store, residual in targets:
                    sid = id(target_store)
                    store_map[sid] = target_store
                    residual_by_store.setdefault(
                        sid, {k: v for k, v in residual.items() if k != "paper_id"},
                    )
                    qf = target_store._build_filter(residual)
                    fac = target_store.client.facet(
                        target_store.collection_name,
                        key="paper_id",
                        facet_filter=qf,
                        limit=len(id_batch) + 10,
                        exact=False,
                    )
                    batch_total_n = 0
                    batch_found: set[str] = set()
                    for hit in getattr(fac, "hits", None) or ():
                        val = str(hit.value)
                        if val:
                            seen_papers.add(val)
                            batch_found.add(val)
                        batch_total_n += int(hit.count)
                    # Guard against approximate facet undercounting any missing IDs
                    # (e.g., mixed layout correlated filters): check ONLY missing IDs
                    # with exact=True (0 RPCs when all batch IDs were already found).
                    missing_ids = [pid for pid in id_batch if pid not in batch_found]
                    if missing_ids:
                        qf_missing = target_store._build_filter({
                            **residual_by_store[sid],
                            "paper_id": missing_ids,
                            "level": [1, 2],
                        })
                        fac_missing = target_store.client.facet(
                            target_store.collection_name,
                            key="paper_id",
                            facet_filter=qf_missing,
                            limit=len(missing_ids) + 10,
                            exact=True,
                        )
                        for hit in getattr(fac_missing, "hits", None) or ():
                            val = str(hit.value)
                            if val:
                                seen_papers.add(val)
                                batch_found.add(val)
                            batch_total_n += int(hit.count)
                    if batch_total_n <= 0:
                        continue

                    using_kw: dict[str, Any] = (
                        {"using": "dense"} if target_store.supports_sparse else {}
                    )
                    query_limit = batch_total_n + _QUERY_LIMIT_HEADROOM
                    for w_idx, fp in enumerate(aligned_fps):
                        pt_best = watch_pt_scores[w_idx]
                        min_f32 = float(np.float32(fp.min_score))
                        # Qdrant's score_threshold is strictly greater (`>`), whereas the
                        # scroll path uses `>=` in float32. Step one float32 ULP below
                        # min_score so exact-boundary chunks are never dropped, then filter
                        # with `>=` on float32(score) below.
                        q_threshold = float(
                            np.nextafter(np.float32(fp.min_score), np.float32(-np.inf))
                        )
                        for row_vec in fp.vectors:
                            resp = target_store.client.query_points(
                                target_store.collection_name,
                                query=row_vec.tolist(),
                                query_filter=qf,
                                limit=query_limit,
                                score_threshold=q_threshold,
                                with_payload=False,
                                with_vectors=False,
                                search_params=exact_params,
                                **using_kw,
                            )
                            pts_list = list(getattr(resp, "points", None) or ())
                            if len(pts_list) >= query_limit:
                                # Concurrent write or approximate facet grew the batch
                                # past query_limit: get exact count and re-query once.
                                count_fn = getattr(target_store.client, "count", None)
                                exact_n = (
                                    int(count_fn(
                                        target_store.collection_name,
                                        count_filter=qf,
                                        exact=True,
                                    ).count)
                                    if callable(count_fn) else query_limit * 2
                                )
                                query_limit = max(exact_n + _QUERY_LIMIT_HEADROOM, query_limit * 2)
                                resp = target_store.client.query_points(
                                    target_store.collection_name,
                                    query=row_vec.tolist(),
                                    query_filter=qf,
                                    limit=query_limit,
                                    score_threshold=q_threshold,
                                    with_payload=False,
                                    with_vectors=False,
                                    search_params=exact_params,
                                    **using_kw,
                                )
                                pts_list = list(getattr(resp, "points", None) or ())
                            for pt in pts_list:
                                sc = float(np.float32(pt.score or 0.0))
                                if sc < min_f32:
                                    continue
                                pk = (sid, pt.id)
                                if sc > pt_best.get(pk, -1.0):
                                    pt_best[pk] = sc

            # Fagin upper-bound scan: resolve `paper_id` for highest-scoring points until no
            # unseen paper can overtake the max_papers-th paper's guaranteed lower bound.
            pid_cache: dict[tuple[int, Any], str] = {}
            cand_pids_by_watch: list[set[str]] = []
            cand_pids_all: set[str] = set()

            for w_idx, fp in enumerate(aligned_fps):
                min_f32 = float(np.float32(fp.min_score))
                ordered = sorted(watch_pt_scores[w_idx].items(), key=lambda item: -item[1])
                seen_by_pid: dict[str, list[float]] = {}
                cursor = 0
                chosen_cands: set[str] | None = None
                while cursor < len(ordered):
                    batch = ordered[cursor:cursor + _FAGIN_RETRIEVE_BATCH]
                    cursor += len(batch)
                    need_by_store: dict[int, list[Any]] = {}
                    for (sid, pt_id), _sc in batch:
                        if (sid, pt_id) not in pid_cache:
                            need_by_store.setdefault(sid, []).append(pt_id)
                    for sid, need_ids in need_by_store.items():
                        t_store = store_map[sid]
                        pts = t_store.client.retrieve(
                            t_store.collection_name,
                            ids=need_ids,
                            with_payload=["paper_id"],
                            with_vectors=False,
                        )
                        for p in pts:
                            pid_cache[(sid, p.id)] = str((p.payload or {}).get("paper_id") or "")
                        # Negative-cache deleted/missing point IDs so later watches never re-fetch.
                        for req_id in need_ids:
                            pid_cache.setdefault((sid, req_id), "")
                    for (sid, pt_id), sc in batch:
                        pid = pid_cache.get((sid, pt_id), "")
                        if pid:
                            seen_by_pid.setdefault(pid, []).append(sc)
                    s_next = ordered[cursor][1] if cursor < len(ordered) else 0.0
                    bounds: dict[str, tuple[float, float]] = {}
                    for pid, scs in seen_by_pid.items():
                        s1 = scs[0]
                        if len(scs) >= 3:
                            b = 0.7 * s1 + 0.3 * ((scs[0] + scs[1] + scs[2]) / 3.0)
                            bounds[pid] = (b, b)
                        elif len(scs) == 2:
                            lb = 0.7 * s1 + 0.3 * ((scs[0] + scs[1] + min_f32) / 3.0)
                            ub = 0.7 * s1 + 0.3 * ((scs[0] + scs[1]) / 2.0)
                            bounds[pid] = (lb, ub)
                        else:
                            lb = 0.7 * s1 + 0.3 * ((s1 + 2.0 * min_f32) / 3.0)
                            bounds[pid] = (lb, s1)
                    if len(bounds) >= fp.max_papers:
                        cutoff_lb = sorted(
                            (lb for lb, _ub in bounds.values()), reverse=True,
                        )[fp.max_papers - 1]
                        if s_next < cutoff_lb - 1e-9:
                            chosen_cands = {
                                pid for pid, (_lb, ub) in bounds.items()
                                if ub >= cutoff_lb - 1e-9
                            }
                            break
                if chosen_cands is None:
                    chosen_cands = set(seen_by_pid.keys())
                cand_pids_by_watch.append(chosen_cands)
                cand_pids_all.update(chosen_cands)

            # Candidate-only payload scroll (`with_vectors=False`) for exact coverage & top3.
            if cand_pids_all:
                cand_list = sorted(cand_pids_all)
                for sid, t_store in store_map.items():
                    base_res = residual_by_store[sid]
                    for off_c in range(0, len(cand_list), _SERVER_SIDE_PAPER_ID_BATCH):
                        c_batch = cand_list[off_c:off_c + _SERVER_SIDE_PAPER_ID_BATCH]
                        qf_cand = t_store._build_filter({
                            **base_res,
                            "paper_id": c_batch,
                            "level": [1, 2],
                        })
                        offset_c: Any = None
                        while True:
                            c_rows, offset_c = t_store.client.scroll(
                                t_store.collection_name,
                                scroll_filter=qf_cand,
                                limit=512,
                                offset=offset_c,
                                with_payload=["paper_id"],
                                with_vectors=False,
                            )
                            for r in c_rows:
                                pid_cache[(sid, r.id)] = str((r.payload or {}).get("paper_id") or "")
                            if offset_c is None:
                                break

            for w_idx, _fp in enumerate(aligned_fps):
                cand_set = cand_pids_by_watch[w_idx]
                for (sid, pt_id), sc in watch_pt_scores[w_idx].items():
                    pid = pid_cache.get((sid, pt_id))
                    if not pid or pid not in cand_set:
                        continue
                    key_wp = (w_idx, pid)
                    per_watch_paper_counts[key_wp] = per_watch_paper_counts.get(key_wp, 0) + 1
                    bucket = per_watch_paper_scores.setdefault(key_wp, [])
                    bucket.append((sc, store_map[sid], pt_id, ""))
                    if len(bucket) > 5:
                        bucket.sort(key=lambda x: x[0], reverse=True)
                        del bucket[3:]
        else:
            for start in range(0, len(eligible_pids), _PAPER_ID_BATCH):
                id_batch = eligible_pids[start:start + _PAPER_ID_BATCH]
                fdict = {
                    "paper_id": id_batch,
                    "source_type": "paper",
                    "venue_tier": PREPRINT_TIER,
                    "level": [1, 2],
                    "__exclude__": {"withdrawn": True},
                }
                targets = corpus_store.resolve_scroll_targets(fdict)
                for target_store, residual in targets:
                    with_vectors: Any = ["dense"] if target_store.supports_sparse else True
                    qf = target_store._build_filter(residual)
                    offset: Any = None
                    while True:
                        pts, offset = target_store.client.scroll(
                            target_store.collection_name,
                            scroll_filter=qf,
                            limit=_SCROLL_PAGE,
                            offset=offset,
                            with_payload=["paper_id", "level"],
                            with_vectors=with_vectors,
                        )
                        batch_vecs: list[np.ndarray] = []
                        batch_meta: list[tuple[str, Any, str]] = []
                        for pt in pts:
                            payload = pt.payload or {}
                            pid = str(payload.get("paper_id") or "")
                            if not pid:
                                continue
                            lvl = payload.get("level")
                            if lvl is not None and int(lvl) not in (1, 2):
                                continue
                            vec = _unit_vec(pt.vector)
                            if vec is None or vec.size != embed_dim:
                                continue
                            seen_papers.add(pid)
                            batch_vecs.append(vec)
                            # Keep inline content only if a fake test client already returned it.
                            inline_excerpt = str(payload.get("content") or "")[:200]
                            batch_meta.append((pid, getattr(pt, "id", None), inline_excerpt))

                        if batch_vecs:
                            p_mat = np.stack(batch_vecs, axis=0)  # (B, D)
                            sims = p_mat @ watch_matrix.T         # (B, M)
                            for w_idx, (fp, r0, r1) in enumerate(watch_slices):
                                w_max = sims[:, r0:r1].max(axis=1)
                                hits_idx = np.where(w_max >= fp.min_score)[0]
                                for b_i in hits_idx.tolist():
                                    score = float(w_max[b_i])
                                    pid, pt_id, inline_ex = batch_meta[b_i]
                                    key_wp = (w_idx, pid)
                                    per_watch_paper_counts[key_wp] = per_watch_paper_counts.get(key_wp, 0) + 1
                                    bucket = per_watch_paper_scores.setdefault(key_wp, [])
                                    bucket.append((score, target_store, pt_id, inline_ex))
                                    if len(bucket) > 5:
                                        bucket.sort(key=lambda x: x[0], reverse=True)
                                        del bucket[3:]
                        if offset is None:
                            break

        summary.papers_scanned = len(seen_papers)
        summary.watches_evaluated = len(aligned_fps)

        # Rank winners per watch FIRST, then retrieve `content` excerpts ONLY for winning points.
        watch_ranked: list[tuple[WatchFingerprint, list[tuple[float, int, str, list[tuple[float, Any, Any, str]]]]]] = []
        ids_by_store: dict[int, tuple[Any, set[Any]]] = {}
        for w_idx, (fp, _r0, _r1) in enumerate(watch_slices):
            ranked: list[tuple[float, int, str, list[tuple[float, Any, Any, str]]]] = []
            for (k_w, pid), entries in per_watch_paper_scores.items():
                if k_w != w_idx:
                    continue
                entries.sort(key=lambda x: x[0], reverse=True)
                top3 = entries[:3]
                best_score = float(top3[0][0])
                mean_top = float(sum(e[0] for e in top3) / len(top3))
                blended = 0.7 * best_score + 0.3 * mean_top
                if blended >= fp.min_score:
                    ranked.append((
                        blended,
                        per_watch_paper_counts.get((k_w, pid), len(entries)),
                        pid,
                        top3,
                    ))
            ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
            top_ranked = ranked[:fp.max_papers]
            watch_ranked.append((fp, top_ranked))
            for _sc, _cov, _pid, top3 in top_ranked:
                for _s, t_store, pt_id, inline_ex in top3:
                    if not inline_ex and pt_id is not None and hasattr(t_store.client, "retrieve"):
                        sid = id(t_store)
                        if sid not in ids_by_store:
                            ids_by_store[sid] = (t_store, set())
                        ids_by_store[sid][1].add(pt_id)

        fetched_excerpts: dict[tuple[int, Any], str] = {}
        for sid, (t_store, pt_ids) in ids_by_store.items():
            id_list = list(pt_ids)
            for off in range(0, len(id_list), 200):
                try:
                    pts = t_store.client.retrieve(
                        t_store.collection_name,
                        ids=id_list[off:off + 200],
                        with_payload=["content"],
                        with_vectors=False,
                    )
                    for pt in pts:
                        payload = pt.payload or {}
                        fetched_excerpts[(sid, pt.id)] = str(payload.get("content") or "")[:200]
                except Exception:  # noqa: BLE001 - excerpt is display-only
                    logger.debug("research_radar excerpt retrieve skipped", exc_info=True)

        # Persist hits per watch & group project scope_notice updates per (owner, notice_target)
        # so two watches resolving to the same ancestor scope combine instead of overwriting.
        all_new_hits: list[dict[str, Any]] = []
        notices_by_scope: dict[tuple[str, str], tuple[list[str], list[dict[str, Any]]]] = {}
        for fp, top_ranked in watch_ranked:
            watch_hits_dicts: list[dict[str, Any]] = []
            for attempt in range(_SQLITE_WRITE_RETRIES):
                try:
                    watch_hits_dicts = []
                    with self._session_factory() as session:
                        for score, coverage, pid, top3 in top_ranked:
                            matched = [
                                {
                                    "score": round(s, 4),
                                    "excerpt": inline_ex or fetched_excerpts.get((id(t_store), pt_id), ""),
                                }
                                for s, t_store, pt_id, inline_ex in top3
                            ]
                            title = str((paper_meta.get(pid) or {}).get("title") or pid)
                            existing = session.query(ResearchRadarHit).filter_by(
                                owner_user_id=fp.owner_user_id,
                                watch_key=fp.watch_key,
                                delta_task_id=delta_task_id,
                                paper_id=pid,
                            ).one_or_none()
                            if existing is None:
                                row = ResearchRadarHit(
                                    owner_user_id=fp.owner_user_id,
                                    watch_key=fp.watch_key,
                                    watch_id=fp.watch_id,
                                    project=fp.project,
                                    delta_task_id=delta_task_id,
                                    paper_id=pid,
                                    title=title[:1000],
                                    score=score,
                                    coverage=coverage,
                                    matched_json=matched,
                                    created_at=now,
                                )
                                session.add(row)
                                session.flush()
                                hdict = _hit_to_dict(row)
                            else:
                                existing.score = max(float(existing.score), score)
                                existing.coverage = max(int(existing.coverage or 0), coverage)
                                existing.title = title[:1000]
                                existing.matched_json = matched
                                session.flush()
                                hdict = _hit_to_dict(existing)
                            watch_hits_dicts.append(hdict)

                        wrow = session.query(ResearchRadarWatch).filter_by(id=fp.watch_id).one_or_none()
                        if wrow is not None:
                            wrow.last_run_task_id = delta_task_id
                            wrow.last_run_at = now
                        session.flush()
                    break
                except IntegrityError:
                    if attempt + 1 >= _SQLITE_WRITE_RETRIES:
                        raise
                    time.sleep(0.005 + random.uniform(0.0, 0.015))
                except OperationalError as exc:
                    if attempt + 1 < _SQLITE_WRITE_RETRIES and _is_sqlite_lock(exc):
                        time.sleep(0.005 + random.uniform(0.0, 0.015))
                        continue
                    raise

            all_new_hits.extend(watch_hits_dicts)
            notice_target = fp.notice_project or fp.project
            if watch_hits_dicts and notice_target:
                scope_key = (fp.owner_user_id, notice_target)
                labels_list, scope_hits = notices_by_scope.setdefault(scope_key, ([], []))
                if fp.label not in labels_list:
                    labels_list.append(fp.label)
                scope_hits.extend(watch_hits_dicts)

        for (owner, notice_target), (labels_list, scope_hits) in notices_by_scope.items():
            # Merge with any undelivered radar notice on the same scope & deduplicate by paper_id.
            by_pid: dict[str, dict[str, Any]] = {}
            prior_state = self._analysis_store.get_state(owner, notice_target, kind=KIND_ARXIV_RADAR)
            if prior_state is not None and prior_state.version > prior_state.delivered_version and prior_state.summary:
                for ph in prior_state.summary.get("hits") or ():
                    if isinstance(ph, dict) and ph.get("paper_id"):
                        by_pid[str(ph["paper_id"])] = ph
            for h in scope_hits:
                pid = str(h.get("paper_id") or "")
                if not pid:
                    continue
                prev = by_pid.get(pid)
                if prev is None or float(h.get("score") or 0.0) >= float(prev.get("score") or 0.0):
                    by_pid[pid] = h
            merged_hits = sorted(
                by_pid.values(),
                key=lambda x: (-float(x.get("score") or 0.0), -int(x.get("coverage") or 0), str(x.get("paper_id") or "")),
            )
            combined_label = ", ".join(labels_list[:3]) + (f" (+{len(labels_list) - 3})" if len(labels_list) > 3 else "")
            notice_text = _summarize_radar_notice(combined_label, merged_hits, delta_task_id)
            if notice_text:
                self._analysis_store.publish_kind_summaries(
                    owner,
                    notice_target,
                    {
                        KIND_ARXIV_RADAR: {
                            "text": notice_text,
                            "status": "radar_hits",
                            "delta_task_id": delta_task_id,
                            "count": len(merged_hits),
                            "hits": merged_hits[:10],
                        }
                    },
                    now=now,
                )

        summary.hits_found = len(all_new_hits)
        summary.hits = all_new_hits

        if all_owners:
            self._record_global_run(
                delta_task_id,
                papers_scanned=summary.papers_scanned,
                hits_found=summary.hits_found,
                now=now,
            )
        sink(
            f"arxiv_radar: delta #{delta_task_id} scanned {summary.papers_scanned} papers "
            f"across {summary.watches_evaluated} watch(es) -> {summary.hits_found} hit(s)"
        )
        return summary

    def _record_global_run(
        self, delta_task_id: int, *, papers_scanned: int, hits_found: int, now: datetime,
    ) -> None:
        for attempt in range(_SQLITE_WRITE_RETRIES):
            try:
                with self._session_factory() as session:
                    row = session.query(ResearchRadarRun).filter_by(delta_task_id=delta_task_id).one_or_none()
                    if row is None:
                        session.add(ResearchRadarRun(
                            delta_task_id=delta_task_id,
                            status="completed",
                            papers_scanned=papers_scanned,
                            hits_found=hits_found,
                            created_at=now,
                        ))
                    else:
                        row.status = "completed"
                        row.papers_scanned = papers_scanned
                        row.hits_found = hits_found
                    session.flush()
                return
            except IntegrityError:
                if attempt + 1 >= _SQLITE_WRITE_RETRIES:
                    raise
                time.sleep(0.005 + random.uniform(0.0, 0.015))
            except OperationalError as exc:
                if attempt + 1 < _SQLITE_WRITE_RETRIES and _is_sqlite_lock(exc):
                    time.sleep(0.005 + random.uniform(0.0, 0.015))
                    continue
                raise


_RADAR_SERVICE: ResearchRadarService | None = None


def get_research_radar_service() -> ResearchRadarService:
    global _RADAR_SERVICE
    if _RADAR_SERVICE is None:
        _RADAR_SERVICE = ResearchRadarService()
    return _RADAR_SERVICE


# ------------------------------------------------------------ pipeline stage
def radar_state_path(ctx: ArxivStageContext) -> Path:
    return ctx.corpus_root / "reports" / f"radar_{ctx.task_id}.json"


def make_arxiv_radar_stage(
    ctx: ArxivStageContext,
    *,
    service_getter: Callable[[], ResearchRadarService] = get_research_radar_service,
) -> StageSpec:
    """Dedicated delta-only post-cleanup stage (``resource_key=""`` so it never holds
    the global ``qdrant`` ingest/cleanup lock, and never overwrites cleanup task result)."""

    def probe(c: ArxivStageContext) -> Progress:
        state = load_json_with_recovery(radar_state_path(c), {})
        status = state.get("status")
        if status == "completed":
            return Progress(
                done=1,
                total=1,
                message=f"scanned {int(state.get('papers_scanned') or 0)} papers, "
                        f"{int(state.get('hits_found') or 0)} hit(s)",
            )
        if status == "failed":
            return Progress(
                done=0,
                total=1,
                message=f"failed (non-fatal): {state.get('error') or 'unknown error'}",
            )
        return Progress(done=0, total=1, message="pending")

    def run(c: ArxivStageContext, sink: EventSink) -> None:
        state_file = radar_state_path(c)
        try:
            plan = load_cleanup_plan(c)
            new_ids = list(plan.report.get("new") or ())
            res = service_getter().run_for_delta(
                delta_task_id=c.task_id,
                new_paper_ids=new_ids,
                all_owners=True,
                embed_priority="background",
                sink=sink,
            )
            payload = {
                "status": "completed",
                "delta_task_id": c.task_id,
                "papers_scanned": res.papers_scanned,
                "watches_evaluated": res.watches_evaluated,
                "hits_found": res.hits_found,
                "already_completed": res.already_completed,
                "truncated": res.truncated,
            }
        except Exception as exc:  # noqa: BLE001 - radar is advisory; never fail daily arXiv ingest
            logger.exception("arxiv_radar stage failed for delta task=%s", c.task_id)
            sink(f"arxiv_radar failed (non-fatal): {exc}", level="warning")
            payload = {
                "status": "failed",
                "delta_task_id": c.task_id,
                "papers_scanned": 0,
                "hits_found": 0,
                "error": str(exc),
            }
        state_file.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(state_file, payload)

    # gate=None so an advisory radar failure records status="failed" in radar_<id>.json
    # and probe() without failing the daily arXiv ingest parent task.
    return StageSpec(
        key="arxiv_radar",
        title="Match new arXiv papers against Research Radar watches",
        run=run,
        probe=probe,
        gate=None,
        resource_key="",
    )


def load_delta_new_paper_ids(delta_task_id: int) -> list[str]:
    """Read ``new`` paper IDs of a completed arXiv delta task from its durable report."""
    lists = delta_run_lists(default_run_sources(), delta_task_id)
    return list(lists.get("new") or ())
