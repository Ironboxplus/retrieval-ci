"""Background duplicate-code analysis, run by the server after code indexing.

Why it exists: a duplicated design is cheapest to remove right after it is written, and
nobody calls `find_duplicate_code` right after writing it. The index job that just
finished is the one moment the server knows which files changed, so it tells this
scheduler, and the scheduler checks those files against the rest of the scope.

What it decides, and where each decision lives:

* *Did anything change?* ``index_catalog.content_changed_at`` / ``deleted_at`` against the
  scope's persisted watermark (analysis_store.py). Nothing is remembered in process, so a
  restart loses nothing, many index runs merge into one question, and an index that
  changed no content never runs an analysis or leaves a Tasks row.
* *Is it safe to look now?* Only when the scope's durable snapshot marker is completed.
  The scan itself holds the owner fence per query batch only and is discarded if the
  scope was written to meanwhile (CodeKBService.scan_guard), so it never blocks a search.
* *How often?* Two analyses of one scope are at least ``min_interval_seconds`` apart; index
  runs inside the interval coalesce into one later run, started by a timer. The last run
  is read back from SQLite, so the interval also holds across a restart. Nothing is
  scanned at startup: the next index completion covers any backlog through the watermark.
* *How much?* Only the chunks of the changed files are queried (`scan_changed_files`), and
  a change above ``max_chunks`` is reported as too large instead of being scanned.

Each analysis is a ``code_duplicates`` Task row (observation only, like the index and
journal queues) with the full pair lists, so the Tasks page shows what a short summary
could not. The summary text is stored with a version for later delivery.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Sequence

from app.services.code_kb.analysis_store import (
    KIND_DOC_STALENESS,
    CodeAnalysisStore,
    ChangedFiles,
    pair_to_json,
)
from app.services.code_kb.clone_drift import detect_clone_drift
from app.services.code_kb.doc_staleness import (
    detect_doc_staleness,
    has_non_conversation_docs,
)
from app.services.code_kb.duplicates import ScopeChangedDuringScan, scan_changed_files
from app.services.code_kb.mistake_guard import detect_mistake_memories
from app.services.code_kb.service import CodeKBService, get_code_kb_service
from app.services.index_catalog.service import IndexCatalogService, get_index_catalog_service
from app.services.journal.jobs import (
    DocJobCompletedEvent,
    get_existing_journal_index_queue,
    register_doc_job_listener,
    unregister_doc_job_listener,
)
from app.services.pipeline.queue_tasks import QueueTaskRunner, QueueTasks
from app.services.pipeline.runner_registry import TaskNotCancellable, register_runner
from app.services.pipeline.store import TaskStore
from app.services.scope_paths import (
    canonicalize_scope_path,
    is_windows_scope,
    scopes_share_files,
    stored_relative_path_identity,
)
from config import settings
from core.code_kb.duplicate_rollup import DuplicateFilePair

logger = logging.getLogger("code_kb.analysis")

TASK_TYPE = "code_duplicates"

# Pairs the summary names; the rest are counted and left to the Tasks page.
SUMMARY_PAIRS = 3
# Pairs kept in a Tasks row's result; a large change must not make one row enormous.
RESULT_PAIRS = 100

_ScopeKey = tuple[str, str]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _rank(pair: DuplicateFilePair) -> tuple:
    return (-pair.shared_chunks, -pair.max_score, pair.path_a, pair.path_b)


def _pair_line(pair: DuplicateFilePair) -> str:
    detail = f"{pair.shared_chunks} shared chunks, max similarity {pair.max_score:.2f}"
    if not pair.examples:
        return f"{pair.path_a} <-> {pair.path_b} ({detail})"
    a, b = pair.examples[0].a, pair.examples[0].b
    return (f"{a.path}:{a.start_line}-{a.end_line} <-> "
            f"{b.path}:{b.start_line}-{b.end_line} ({detail})")


def summarize(
    *, first_analysis: bool, new_pairs: Sequence[DuplicateFilePair], gone_pairs: int,
    changed_files: int, task_id: int | None,
) -> str | None:
    """The English summary of one analysis, or None when there is nothing worth saying.

    The first analysis of a scope has no baseline, so what it finds is "found", never
    "new". Later ones report the pairs that did not stand before and the number of
    pairs that stopped standing."""
    if not new_pairs and not gone_pairs:
        return None
    ordered = sorted(new_pairs, key=_rank)
    lines: list[str] = []
    if ordered:
        noun = f"{len(ordered)} file pair{'s' if len(ordered) != 1 else ''}"
        if first_analysis:
            lines.append(
                f"Duplicate code found in the {changed_files} file(s) changed by the last "
                f"index: {noun}.")
        else:
            lines.append(
                f"New duplicate code after the last index ({changed_files} file(s) "
                f"changed): {noun}.")
        lines.extend(f"- {_pair_line(pair)}" for pair in ordered[:SUMMARY_PAIRS])
        if len(ordered) > SUMMARY_PAIRS:
            more = len(ordered) - SUMMARY_PAIRS
            lines.append(f"... {more} more" + (
                f" on Tasks page #{task_id}" if task_id is not None else ""))
    if gone_pairs:
        lines.append(
            f"{gone_pairs} earlier duplicate file pair{'s' if gone_pairs != 1 else ''} "
            f"no longer {'exists' if gone_pairs == 1 else 'exist'}.")
    return "\n".join(lines)


_MAX_DOC_DEFER_RETRIES = 10
_DOC_DEFER_RETRY_SECONDS = 15.0


@dataclass
class _Job:
    job_id: str
    owner_user_id: str
    project: str
    task_id: int | None
    cancelled: bool = False
    job_kind: str = "duplicates"  # "duplicates" | "doc_staleness"

    @property
    def key(self) -> _ScopeKey:
        return (self.owner_user_id, self.project)


class CodeAnalysisScheduler:
    """Throttled, coalescing, single-worker background code analysis of scopes."""

    def __init__(
        self,
        *,
        service: CodeKBService,
        catalog_service: IndexCatalogService,
        store: CodeAnalysisStore | None = None,
        tasks: QueueTasks | None = None,
        min_interval_seconds: float | None = None,
        max_chunks: int | None = None,
        doc_settle_seconds: float | None = None,
        journal_queue: Any = None,
        journal_vector_store_getter: Callable[[], Any] | None = None,
        reranker_getter: Callable[[], Any] | None = None,
        register_doc_listener: bool = False,
        clock: Callable[[], float] = time.time,
    ) -> None:
        config = settings.code_analysis
        self.service = service
        self.catalog_service = catalog_service
        self.store = store or CodeAnalysisStore()
        # Direct constructions (tests) record nothing unless they pass one.
        self.tasks = tasks
        self.min_interval_seconds = (
            config.min_interval_seconds if min_interval_seconds is None else min_interval_seconds)
        self.max_chunks = config.max_chunks if max_chunks is None else max_chunks
        self.doc_settle_seconds = (
            config.doc_settle_seconds if doc_settle_seconds is None else doc_settle_seconds)
        self._journal_queue = journal_queue
        self._journal_vector_store_getter = journal_vector_store_getter
        self._reranker_getter = reranker_getter
        self._clock = clock
        # How many index completions told us about a scope; lets a caller wait for one.
        self.notifications = 0
        self._lock = threading.Lock()
        self._state_changed = threading.Condition(self._lock)
        self._scheduled: dict[_ScopeKey, threading.Timer] = {}
        self._queued: dict[_ScopeKey, _Job] = {}
        self._running: dict[_ScopeKey, _Job] = {}
        self._dirty: set[_ScopeKey] = set()
        self._last_started: dict[_ScopeKey, float] = {}
        # Deferred Module 3 (doc staleness) state, serialized onto the SAME worker thread.
        self._staleness_timers: dict[_ScopeKey, tuple[int, threading.Timer]] = {}
        self._staleness_gen = 0
        self._staleness_queued: dict[_ScopeKey, _Job] = {}
        self._staleness_running: dict[_ScopeKey, _Job] = {}
        self._staleness_retries: dict[_ScopeKey, int] = {}
        self._doc_event_epoch: dict[_ScopeKey, int] = {}
        self._registered_doc_listener = False
        self._closed = False
        self._q: queue.Queue[_Job | None] = queue.Queue()
        if register_doc_listener:
            register_doc_job_listener(self.on_doc_job_completed)
            self._registered_doc_listener = True
        self._worker = threading.Thread(
            target=self._work, name="code-analysis-worker", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------ public

    def notify(self, owner_user_id: str, project: str) -> None:
        """An index job of this scope completed. Cheap and never raises into the caller:
        it only records that the scope may have changed; every database read happens on
        the timer/worker threads."""
        key = (owner_user_id, self._canonical(project))
        with self._lock:
            self.notifications += 1
            if self._closed:
                return
            if key in self._running:
                self._dirty.add(key)  # changes after this run read its watermark
            elif key not in self._scheduled and key not in self._queued:
                self._schedule_locked(key, 0.0)
            self._state_changed.notify_all()

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Block until no analysis is scheduled, queued or running."""
        with self._state_changed:
            return self._state_changed.wait_for(self._idle_locked, timeout)

    def cancel(self, job_id: str, owner_user_id: str | None) -> bool:
        """Cancel an analysis that has not started. KeyError: no such queued/running job."""
        with self._lock:
            for key, job in list(self._queued.items()):
                if job.job_id == job_id and owner_user_id in (None, "", job.owner_user_id):
                    job.cancelled = True
                    del self._queued[key]
                    self._state_changed.notify_all()
                    break
            else:
                if any(job.job_id == job_id for job in self._running.values()):
                    raise TaskNotCancellable("重复代码检测已开始运行，无法取消")
                raise KeyError(job_id)
        self._finish(job, "cancelled")
        return True

    def shutdown(self, timeout: float = 10.0) -> None:
        if self._registered_doc_listener:
            unregister_doc_job_listener(self.on_doc_job_completed)
            self._registered_doc_listener = False
        with self._lock:
            self._closed = True
            timers = [*self._scheduled.values(), *(t for _g, t in self._staleness_timers.values())]
            self._scheduled.clear()
            self._staleness_timers.clear()
            self._state_changed.notify_all()
        for timer in timers:
            timer.cancel()
        self._q.put(None)
        self._worker.join(timeout=timeout)

    def on_doc_job_completed(self, event: DocJobCompletedEvent) -> None:
        """Wake deferred doc-staleness checks and retire stale undelivered doc alerts."""
        owner = event.owner_user_id
        proj = self._canonical(event.project_slug)
        with self._lock:
            if self._closed:
                return
            active_keys = (
                set(self._staleness_timers)
                | set(self._staleness_queued)
                | set(self._staleness_running)
            )
            matching_keys = [
                key for key in active_keys
                if key[0] == owner and (
                    key[1] == proj or scopes_share_files(key[1], proj)
                )
            ]
            for key in matching_keys:
                self._doc_event_epoch[key] = self._doc_event_epoch.get(key, 0) + 1
                old = self._staleness_timers.pop(key, None)
                if old is not None:
                    old[1].cancel()
                    self._schedule_staleness_locked(key, 0.0)
            self._state_changed.notify_all()

        # Invalidate undelivered doc_staleness notices ONLY when every affected doc was
        # actually updated or removed by this doc job (never blindly on any replace=True).
        try:
            candidate_projects = list(dict.fromkeys([proj, *(k[1] for k in matching_keys)]))
            for target_proj in candidate_projects:
                case_sensitive = not is_windows_scope(target_proj)
                updated_norm = {
                    n for n in (
                        stored_relative_path_identity(t, case_sensitive=case_sensitive)
                        for t in event.updated_titles if t
                    ) if n
                }
                live_norm = {
                    n for n in (
                        stored_relative_path_identity(t, case_sensitive=case_sensitive)
                        for t in event.live_titles if t
                    ) if n
                }
                # Only infer deletion from absence in `live_titles` when the job reconciled
                # the entire scope (no patterns/max_depth filter); filtered jobs only list
                # live titles within their scan subset.
                removed_flag = bool(
                    event.replaced
                    and event.removed_entries > 0
                    and not getattr(event, "scope_filtered", False)
                )
                if not updated_norm and not removed_flag:
                    continue
                state = self.store.get_state(owner, target_proj, kind=KIND_DOC_STALENESS)
                if (
                    state is None
                    or state.version <= state.delivered_version
                    or not isinstance(state.summary, dict)
                ):
                    continue
                affected = state.summary.get("affected_docs") or []
                if not affected:
                    continue
                resolved = True
                for doc in affected:
                    dnorm = stored_relative_path_identity(str(doc), case_sensitive=case_sensitive)
                    if not dnorm:
                        resolved = False
                        break
                    if dnorm in updated_norm:
                        continue
                    if removed_flag and dnorm not in live_norm:
                        continue
                    resolved = False
                    break
                if resolved:
                    self.store.invalidate_undelivered(
                        owner, target_proj, KIND_DOC_STALENESS,
                        reason="docs_updated", expected_version=state.version,
                    )
        except Exception:  # noqa: BLE001 - never fail a doc job callback
            logger.warning("doc completion staleness invalidation failed project=%s", proj, exc_info=True)

    # ----------------------------------------------------------------- internals

    @staticmethod
    def _canonical(project: str) -> str:
        try:
            return canonicalize_scope_path(project) or project
        except ValueError:
            return project  # not a path scope: use the name as given

    def _idle_locked(self) -> bool:
        return not (
            self._scheduled
            or self._queued
            or self._running
            or self._staleness_timers
            or self._staleness_queued
            or self._staleness_running
        )

    def _schedule_locked(self, key: _ScopeKey, delay: float) -> None:
        timer = threading.Timer(delay, self._dispatch, args=(key,))
        timer.daemon = True
        self._scheduled[key] = timer
        timer.start()

    def _schedule_staleness_locked(self, key: _ScopeKey, delay: float) -> None:
        old = self._staleness_timers.pop(key, None)
        if old is not None:
            old[1].cancel()
        if self._closed:
            return
        self._staleness_gen += 1
        gen = self._staleness_gen
        timer = threading.Timer(max(0.0, delay), self._dispatch_staleness, args=(key, gen))
        timer.daemon = True
        self._staleness_timers[key] = (gen, timer)
        timer.start()

    def _doc_job_active(self, owner: str, aliases: Sequence[str]) -> bool:
        jq = self._journal_queue if self._journal_queue is not None else get_existing_journal_index_queue()
        if jq is None or not hasattr(jq, "has_active_job"):
            return False
        try:
            return bool(jq.has_active_job(owner, aliases))
        except Exception:  # noqa: BLE001
            return False

    def _dispatch_staleness(self, key: _ScopeKey, gen: int) -> None:
        owner, project = key
        with self._lock:
            current = self._staleness_timers.get(key)
            if current is None or current[0] != gen:
                return  # superseded by a rescheduled timer
            self._staleness_timers.pop(key, None)
            if self._closed or key in self._staleness_queued or key in self._staleness_running:
                self._state_changed.notify_all()
                return
            job = _Job(uuid.uuid4().hex[:16], owner, project, None, job_kind="doc_staleness")
            self._staleness_queued[key] = job
            self._q.put(job)
            self._state_changed.notify_all()

    def _aliases(self, owner_user_id: str, project: str) -> list[str]:
        try:
            return self.catalog_service.equivalent_project_scopes(
                owner_user_id=owner_user_id, project=project, kind="code")
        except Exception:  # noqa: BLE001 - a catalog hiccup must not stop the analysis
            logger.warning("code analysis scope-alias lookup failed project=%s", project,
                           exc_info=True)
            return [project]

    def _scope_completed(self, owner_user_id: str, aliases: Sequence[str]) -> bool:
        """The durable snapshot marker, the same authority search uses. A scope with no
        marker at all predates markers and is judged by its catalog rows alone."""
        reader = getattr(self.catalog_service, "code_scope_visibility", None)
        if reader is None:
            return True
        try:
            marker = reader(owner_user_id=owner_user_id, projects=list(aliases))
        except Exception:  # noqa: BLE001 - cannot prove it is complete, so do not look
            logger.warning("code analysis scope marker unreadable", exc_info=True)
            return False
        return marker is None or marker.get("state") == "completed"

    def _remaining_wait(self, key: _ScopeKey) -> float:
        with self._lock:
            last = self._last_started.get(key)
        if last is None:
            state = self.store.get_state(*key)
            if state is not None and state.last_run_at is not None:
                last = state.last_run_at.replace(tzinfo=timezone.utc).timestamp()
        if last is None:
            return 0.0
        return last + self.min_interval_seconds - self._clock()

    def _dispatch(self, key: _ScopeKey) -> None:
        """Timer thread: it is this scope's turn. Either wait out the interval, drop the
        request (nothing to do), or open the Tasks row and hand the job to the worker."""
        owner, project = key
        job: _Job | None = None
        try:
            wait = self._remaining_wait(key)
            if wait > 0:
                with self._lock:
                    if not self._closed and key in self._scheduled:
                        self._schedule_locked(key, wait)
                return
            aliases = self._aliases(owner, project)
            if self._scope_completed(owner, aliases):
                state = self.store.get_state(owner, project)
                changes = self.store.changed_files(
                    owner, aliases, state.watermark if state else None)
                if changes:
                    job_id = uuid.uuid4().hex[:16]
                    task_id = None
                    if self.tasks is not None:
                        task_id = self.tasks.open(
                            TASK_TYPE,
                            {"job_id": job_id, "project": project,
                             "changed_files": len(changes.changed),
                             "removed_files": len(changes.removed)},
                            0, owner)
                    job = _Job(job_id, owner, project, task_id)
        except Exception:  # noqa: BLE001 - one scope's failure must not kill the timer
            logger.exception("code analysis dispatch failed owner=%s project=%s", owner, project)
        with self._lock:
            self._scheduled.pop(key, None)
            if job is not None and not self._closed:
                self._queued[key] = job
                self._q.put(job)
            self._state_changed.notify_all()

    def _work(self) -> None:
        while True:
            job = self._q.get()
            if job is None:
                return
            key = job.key
            if job.job_kind == "doc_staleness":
                with self._lock:
                    self._staleness_queued.pop(key, None)
                    if self._closed:
                        self._state_changed.notify_all()
                        continue
                    self._staleness_running[key] = job
                redefer_delay: float | None = None
                try:
                    redefer_delay = self._run_deferred_doc_staleness(key)
                except Exception:  # noqa: BLE001 - never kill the shared worker
                    logger.exception("deferred doc staleness failed owner=%s project=%s", *key)
                finally:
                    with self._lock:
                        self._staleness_running.pop(key, None)
                        if redefer_delay is not None and not self._closed:
                            self._schedule_staleness_locked(key, redefer_delay)
                        self._state_changed.notify_all()
                continue

            with self._lock:
                if job.cancelled:
                    continue
                self._queued.pop(key, None)
                self._running[key] = job
                self._last_started[key] = self._clock()
            if self.tasks is not None:
                self.tasks.started(job.task_id)
            outcome: dict | None = None
            try:
                outcome = self._analyze(job)
                self._finish(job, "completed", result=outcome)
            except Exception as exc:  # noqa: BLE001 - record, never kill the worker
                logger.exception("code analysis failed owner=%s project=%s", *key)
                self._finish(job, "failed", error=str(exc))
            finally:
                with self._lock:
                    self._running.pop(key, None)
                    again = key in self._dirty or (
                        outcome is not None and outcome.get("status") == "discarded")
                    self._dirty.discard(key)
                    if again and not self._closed:
                        self._schedule_locked(key, 0.0)
                    self._state_changed.notify_all()

    def _run_deferred_doc_staleness(self, key: _ScopeKey) -> float | None:
        """Execute Module 3 on the worker thread; returns retry delay if re-deferred."""
        owner, project = key
        aliases = self._aliases(owner, project)
        if not self._scope_completed(owner, aliases):
            return None
        if self._doc_job_active(owner, aliases):
            with self._lock:
                retries = self._staleness_retries.get(key, 0) + 1
                self._staleness_retries[key] = retries
            if retries <= _MAX_DOC_DEFER_RETRIES:
                return _DOC_DEFER_RETRY_SECONDS
            logger.info("doc staleness max defer retries reached owner=%s project=%s", owner, project)
            return None
        with self._lock:
            self._staleness_retries.pop(key, None)
            epoch_before = self._doc_event_epoch.get(key, 0)

        guard = self.service.scan_guard(
            owner_user_id=owner, projects=aliases,
            still_complete=lambda: self._scope_completed(owner, aliases))

        def _epoch_unchanged() -> bool:
            with self._lock:
                return self._doc_event_epoch.get(key, 0) == epoch_before

        try:
            ds = detect_doc_staleness(
                vector_store=self.service.vector_store,
                store=self.store,
                owner_user_id=owner,
                project=project,
                aliases=aliases,
                session_factory=self.store._session_factory,
                case_sensitive=not is_windows_scope(project),
                guard=guard,
                still_valid=_epoch_unchanged,
                now=_utcnow(),
            )
        except ScopeChangedDuringScan as exc:
            logger.info("doc staleness discarded owner=%s project=%s: %s", owner, project, exc)
            return None

        # If a doc job finished while we were scanning, detect_doc_staleness aborted
        # BEFORE committing snapshots/watermark/summary; re-run immediately on fresh docs.
        with self._lock:
            epoch_after = self._doc_event_epoch.get(key, 0)
            if epoch_after == epoch_before:
                self._doc_event_epoch.pop(key, None)
                return None
        if ds.skipped_reason == "doc_epoch_changed" or epoch_after != epoch_before:
            return 0.0
        return None

    def _trigger_doc_staleness(
        self,
        *,
        key: _ScopeKey,
        aliases: Sequence[str],
        prior_dup_watermark: datetime | None,
        started: datetime,
    ) -> dict[str, Any]:
        """Seed rollout watermark if needed, then run or defer Module 3 cleanly."""
        owner, project = key
        case_sensitive = not is_windows_scope(project)
        has_docs = has_non_conversation_docs(
            self.store._session_factory,
            owner_user_id=owner,
            project=project,
            aliases=aliases,
            case_sensitive=case_sensitive,
        )
        if not has_docs:
            return {"status": "skipped", "reason": "no_project_docs"}

        # Rollout seeding: capture the PRE-run duplicates watermark BEFORE `_record`
        # advanced it, so the first edit after deploy scans ONLY newly changed files
        # rather than being livelocked at `changes.newest`!
        if prior_dup_watermark is not None and self.store.get_state(
            owner, project, kind=KIND_DOC_STALENESS
        ) is None:
            self.store.apply_doc_staleness_run(
                owner,
                project,
                updated_snapshots={},
                removed_paths=(),
                watermark=prior_dup_watermark,
                summary=None,
                now=started,
                case_sensitive=case_sensitive,
            )

        if self._doc_job_active(owner, aliases) or self.doc_settle_seconds > 0:
            delay = max(self.doc_settle_seconds, 0.0)
            with self._lock:
                self._schedule_staleness_locked(key, delay)
            return {"status": "deferred", "delay_seconds": delay}

        ds_guard = self.service.scan_guard(
            owner_user_id=owner, projects=aliases,
            still_complete=lambda: self._scope_completed(owner, aliases))
        ds = detect_doc_staleness(
            vector_store=self.service.vector_store,
            store=self.store,
            owner_user_id=owner,
            project=project,
            aliases=aliases,
            session_factory=self.store._session_factory,
            case_sensitive=case_sensitive,
            guard=ds_guard,
            now=started,
        )
        return {
            "status": "ok",
            "findings": len(ds.findings),
            "checked_code_files": ds.checked_code_files,
            "checked_docs": ds.checked_docs,
            "skipped_reason": ds.skipped_reason,
        }

    def _finish(self, job: _Job, status: str, *, result: dict | None = None,
                error: str | None = None) -> None:
        if self.tasks is not None:
            self.tasks.finished(job.task_id, status, result=result, error=error)

    def _analyze(self, job: _Job) -> dict[str, Any]:
        owner, project = job.key
        aliases = self._aliases(owner, project)
        if not self._scope_completed(owner, aliases):
            return {"status": "skipped", "reason": "the scope is being indexed"}
        started = _utcnow()
        state = self.store.get_state(owner, project)
        changes = self.store.changed_files(owner, aliases, state.watermark if state else None)
        if not changes:
            return {"status": "no_changes"}
        first_analysis = state is None
        prior_dup_watermark = state.watermark if state is not None else None
        touched = [*changes.changed, *changes.removed]
        guard = self.service.scan_guard(
            owner_user_id=owner, projects=aliases,
            still_complete=lambda: self._scope_completed(owner, aliases))
        try:
            scan = scan_changed_files(
                self.service.vector_store, owner_user_id=owner, project=aliases,
                changed_paths=list(changes.changed), max_chunks=self.max_chunks,
                case_sensitive=not is_windows_scope(project), guard=guard)
        except ScopeChangedDuringScan as exc:
            logger.info("code analysis discarded owner=%s project=%s: %s", owner, project, exc)
            return {"status": "discarded", "reason": str(exc)}

        counts = {"changed_files": len(changes.changed),
                  "removed_files": len(changes.removed),
                  "scanned_chunks": scan.scanned_chunks,
                  "first_analysis": first_analysis}
        if scan.too_large:
            text = (
                "Duplicate-code check skipped: the last index change is too large (more "
                f"than {self.max_chunks} chunks) to check automatically. Use "
                "find_duplicate_code for a full scan of this scope.")
            # The removals still apply; the changed files' pairs cannot be recomputed.
            version = self._record(
                owner, project, touched=list(changes.removed), pairs=[], changes=changes,
                started=started, summary={"text": text, "status": "too_large"})
            # Doc staleness has its own file/watermark bounds; still trigger it on large commits.
            if settings.code_analysis.enable_doc_staleness:
                try:
                    self._trigger_doc_staleness(
                        key=job.key,
                        aliases=aliases,
                        prior_dup_watermark=prior_dup_watermark,
                        started=started,
                    )
                except Exception:  # noqa: BLE001 - never fail too_large handling
                    logger.exception("doc staleness trigger failed on too_large owner=%s project=%s", owner, project)
            return {"status": "too_large", "summary": text, "version": version, **counts}

        stored = self.store.pairs_touching(owner, project, touched)
        found = {(pair.path_a, pair.path_b): pair for pair in scan.pairs}
        new_pairs = sorted((pair for key, pair in found.items() if key not in stored), key=_rank)
        gone = sorted(key for key in stored if key not in found)
        text = summarize(
            first_analysis=first_analysis, new_pairs=new_pairs, gone_pairs=len(gone),
            changed_files=len(changes.changed), task_id=job.task_id)
        version = self._record(
            owner, project, touched=touched, pairs=scan.pairs, changes=changes,
            started=started,
            summary=({"text": text, "status": "analyzed", "new": len(new_pairs),
                      "gone": len(gone), "first_analysis": first_analysis,
                      "task_id": job.task_id} if text else None))

        analyzers: dict[str, Any] = {}
        if not first_analysis and settings.code_analysis.enable_clone_drift:
            try:
                drift_guard = self.service.scan_guard(
                    owner_user_id=owner, projects=aliases,
                    still_complete=lambda: self._scope_completed(owner, aliases))
                drift = detect_clone_drift(
                    vector_store=self.service.vector_store,
                    store=self.store,
                    owner_user_id=owner,
                    project=project,
                    aliases=aliases,
                    changed_paths=changes.changed,
                    removed_paths=changes.removed,
                    stored_pairs=stored,
                    found_pairs=found,
                    case_sensitive=not is_windows_scope(project),
                    guard=drift_guard,
                    now=started,
                )
                analyzers["clone_drift"] = {
                    "status": "ok",
                    "findings": len(drift.findings),
                    "checked_pairs": drift.checked_pairs,
                    "suppressed_refactors": drift.suppressed_refactors,
                    "suppressed_cooldown": drift.suppressed_cooldown,
                    "invalidated_previous": drift.invalidated_previous,
                }
            except ScopeChangedDuringScan as exc:
                logger.info("clone drift skipped owner=%s project=%s: %s", owner, project, exc)
                analyzers["clone_drift"] = {"status": "discarded", "reason": str(exc)}
            except Exception as exc:  # noqa: BLE001 - secondary analyzer must not fail duplicates
                logger.exception("clone drift failed owner=%s project=%s", owner, project)
                analyzers["clone_drift"] = {"status": "error", "error": str(exc)}

        if not first_analysis and settings.code_analysis.enable_mistake_guard:
            try:
                mg_guard = self.service.scan_guard(
                    owner_user_id=owner, projects=aliases,
                    still_complete=lambda: self._scope_completed(owner, aliases))
                jvs_getter = self._journal_vector_store_getter
                if jvs_getter is None:
                    def _default_jvs():
                        from app.services.journal import get_journal_service
                        return get_journal_service().vector_store
                    jvs_getter = _default_jvs
                mg = detect_mistake_memories(
                    vector_store=self.service.vector_store,
                    store=self.store,
                    owner_user_id=owner,
                    project=project,
                    aliases=aliases,
                    changed_paths=changes.changed,
                    removed_paths=changes.removed,
                    session_factory=self.store._session_factory,
                    journal_vector_store_getter=jvs_getter,
                    reranker_getter=self._reranker_getter,
                    case_sensitive=not is_windows_scope(project),
                    guard=mg_guard,
                    now=started,
                )
                analyzers["mistake_guard"] = {
                    "status": "ok",
                    "findings": len(mg.findings),
                    "scanned_chunks": mg.scanned_chunks,
                    "rules_checked": mg.rules_checked,
                    "semantic_candidates": mg.semantic_candidates,
                    "rerank_calls": mg.rerank_calls,
                    "rerank_skipped_reason": mg.rerank_skipped_reason,
                    "suppressed_cooldown": mg.suppressed_cooldown,
                }
            except ScopeChangedDuringScan as exc:
                logger.info("mistake guard skipped owner=%s project=%s: %s", owner, project, exc)
                analyzers["mistake_guard"] = {"status": "discarded", "reason": str(exc)}
            except Exception as exc:  # noqa: BLE001 - secondary analyzer must not fail duplicates
                logger.exception("mistake guard failed owner=%s project=%s", owner, project)
                analyzers["mistake_guard"] = {"status": "error", "error": str(exc)}

        if settings.code_analysis.enable_doc_staleness:
            try:
                analyzers["doc_staleness"] = self._trigger_doc_staleness(
                    key=job.key,
                    aliases=aliases,
                    prior_dup_watermark=prior_dup_watermark,
                    started=started,
                )
            except ScopeChangedDuringScan as exc:
                logger.info("doc staleness skipped owner=%s project=%s: %s", owner, project, exc)
                analyzers["doc_staleness"] = {"status": "discarded", "reason": str(exc)}
            except Exception as exc:  # noqa: BLE001 - secondary analyzer must not fail duplicates
                logger.exception("doc staleness failed owner=%s project=%s", owner, project)
                analyzers["doc_staleness"] = {"status": "error", "error": str(exc)}

        return {
            "status": "analyzed", "summary": text, "version": version,
            "new_pairs": [pair_to_json(pair) for pair in new_pairs[:RESULT_PAIRS]],
            "new_pairs_total": len(new_pairs),
            "gone_pairs": [{"path_a": a, "path_b": b} for a, b in gone[:RESULT_PAIRS]],
            "gone_pairs_total": len(gone),
            **({"analyzers": analyzers} if analyzers else {}),
            **counts,
        }

    def _record(self, owner: str, project: str, *, touched: Sequence[str],
                pairs: Sequence[DuplicateFilePair], changes: ChangedFiles, started: datetime,
                summary: dict | None) -> int:
        return self.store.apply_run(
            owner, project, touched_paths=touched, pairs=pairs,
            watermark=changes.newest, summary=summary, now=started)


# ------------------------------------------------------------------ process singleton

_SCHEDULER: CodeAnalysisScheduler | None = None
_INIT_LOCK = threading.Lock()


def get_code_analysis_scheduler(
    *, service: CodeKBService | None = None,
    catalog_service: IndexCatalogService | None = None,
) -> CodeAnalysisScheduler:
    """The process scheduler. Dependencies only matter for the call that creates it."""
    global _SCHEDULER
    if _SCHEDULER is None:
        with _INIT_LOCK:
            if _SCHEDULER is None:
                _SCHEDULER = CodeAnalysisScheduler(
                    service=service or get_code_kb_service(),
                    catalog_service=catalog_service or get_index_catalog_service(),
                    tasks=QueueTasks(),
                    register_doc_listener=True)
    return _SCHEDULER


def _cancel_task_job(job_id: str, owner_user_id: str | None) -> bool:
    scheduler = _SCHEDULER  # never construct the scheduler just to cancel
    if scheduler is None:
        raise KeyError(job_id)
    return scheduler.cancel(job_id, owner_user_id)


def build_task_runner(store: TaskStore | None = None) -> QueueTaskRunner:
    return QueueTaskRunner(TASK_TYPE, _cancel_task_job, store=store)


_TASK_RUNNER: QueueTaskRunner | None = None


def get_task_runner() -> QueueTaskRunner:
    global _TASK_RUNNER
    if _TASK_RUNNER is None:
        _TASK_RUNNER = build_task_runner()
    return _TASK_RUNNER


register_runner(TASK_TYPE, get_task_runner)
