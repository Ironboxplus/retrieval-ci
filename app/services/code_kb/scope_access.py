"""Shared Code KB scope visibility, ancestor resolution, and guarded scan access.

Extracted from ``app/api/routes/code_kb.py`` so background/intelligence services
(Modules 4B, 5A, 5B, 6, 7) and REST routes apply the IDENTICAL visibility rules:
  - canonical scope path + Windows legacy-case alias lookup;
  - ancestor-scope fallback when a caller names a subdirectory inside an indexed repo;
  - single-lock ``open_guarded_code_scope`` that checks ``private_scope_decision`` AND
    captures ``CodeKBService.scan_guard`` write epochs inside the SAME ``scope_snapshot``
    lock (eliminating TOCTOU races between visibility verdict and scan start);
  - decision-10 incomplete scope enumeration for owner-wide cross-project scans.

All helper functions accept injectable service/catalog/queue getter callables so route
modules can preserve existing monkeypatch seams in tests.
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Any, Callable, Sequence

from app.services.code_kb import get_code_kb_service
from app.services.code_kb.duplicates import ScanGuard, UNGUARDED
from app.services.code_kb.jobs import get_existing_code_index_queue
from app.services.index_catalog.service import ResolvedScope, get_index_catalog_service
from app.services.scope_paths import canonicalize_scope_path, is_windows_scope

logger = logging.getLogger("code_kb.scope_access")


@dataclasses.dataclass(frozen=True)
class PrivateScopeDecision:
    """Can ONE scope (its canonical spelling plus Windows-case aliases) be searched or
    scanned right now?"""

    allowed: bool
    active_job_id: str | None = None
    previous_completed_snapshot_available: bool | None = None
    mutation_started: bool = False
    recovery_required: bool = False
    catalog_unavailable: bool = False
    allowed_with_newer_job: bool = False
    newer_job_active_id: str | None = None

    @property
    def scope_snapshot_state(self) -> str:
        if self.catalog_unavailable:
            return "unavailable"
        if self.recovery_required:
            return "recovery_required"
        return "preparing"


@dataclasses.dataclass(frozen=True)
class GuardedCodeScope:
    """Resolved, visibility-checked scope plus its matching ``ScanGuard``."""

    owner_user_id: str
    requested_project: str
    project: str
    aliases: tuple[str, ...]
    path_prefix: str | None
    resolved_ancestor: bool
    case_sensitive: bool
    decision: PrivateScopeDecision
    guard: ScanGuard
    service: Any

    @property
    def allowed(self) -> bool:
        return self.decision.allowed


def durable_completed_snapshot_available(
    *,
    owner_user_id: str,
    projects: Sequence[str],
    catalog_getter: Callable[[], Any] = get_index_catalog_service,
) -> bool:
    """Use catalog evidence after a queue/history restart, failing conservatively."""
    try:
        catalog = catalog_getter()
        checker = getattr(catalog, "has_completed_code_scope", None)
        return bool(checker and any(
            checker(owner_user_id=owner_user_id, project=project)
            for project in projects
        ))
    except Exception:  # noqa: BLE001 - a catalog outage must not expose partial vectors
        logger.warning("code scope access could not verify previous completed snapshot")
        return False


def durable_scope_visibility(
    *,
    owner_user_id: str,
    projects: Sequence[str],
    catalog_getter: Callable[[], Any] = get_index_catalog_service,
) -> dict | None:
    """Read the SQLite visibility marker without exposing a vector partial on failure."""
    try:
        catalog = catalog_getter()
        getter = getattr(catalog, "code_scope_visibility", None)
        return getter(owner_user_id=owner_user_id, projects=list(projects)) if getter else None
    except Exception:  # noqa: BLE001 - a marker read failure is handled fail-closed
        logger.warning("code scope access could not read durable scope visibility")
        return {
            "state": "unavailable",
            "previous_completed_snapshot_available": False,
        }


def private_scope_decision(
    *,
    owner: str,
    projects: Sequence[str],
    queue: Any,
    catalog_getter: Callable[[], Any] = get_index_catalog_service,
) -> PrivateScopeDecision:
    """Judge whether one scope is safe to read. Caller MUST hold ``service.scope_snapshot``."""
    project_list = list(dict.fromkeys(projects))
    durable = durable_scope_visibility(
        owner_user_id=owner, projects=project_list, catalog_getter=catalog_getter,
    )
    state = (
        queue.scope_search_state(owner_user_id=owner, projects=project_list)
        if queue is not None else None
    )

    if state is not None and getattr(state, "recovery_required", False):
        return PrivateScopeDecision(
            allowed=False,
            previous_completed_snapshot_available=bool(
                state.previous_completed_snapshot_available),
            mutation_started=True,
            recovery_required=True,
        )
    if durable is not None and durable.get("state") != "completed":
        durable_state = str(durable.get("state") or "preparing")
        return PrivateScopeDecision(
            allowed=False,
            active_job_id=(
                str(durable["job_id"])
                if durable_state == "preparing" and durable.get("job_id") else None
            ),
            previous_completed_snapshot_available=bool(
                durable.get("previous_completed_snapshot_available")),
            mutation_started=True,
            recovery_required=(durable_state == "recovery_required"),
            catalog_unavailable=(durable_state == "unavailable"),
        )
    if state is None:
        return PrivateScopeDecision(allowed=True)

    prior_completed = bool(state.previous_completed_snapshot_available)
    if not prior_completed:
        prior_completed = durable_completed_snapshot_available(
            owner_user_id=owner, projects=project_list, catalog_getter=catalog_getter,
        )
    if (
        state.mutation_started
        or getattr(state, "recovery_required", False)
        or not prior_completed
    ):
        return PrivateScopeDecision(
            allowed=False,
            active_job_id=state.active_job_id,
            previous_completed_snapshot_available=prior_completed,
            mutation_started=state.mutation_started,
            recovery_required=bool(getattr(state, "recovery_required", False)),
        )
    return PrivateScopeDecision(
        allowed=True,
        allowed_with_newer_job=True,
        newer_job_active_id=state.active_job_id,
    )


def scope_aliases(
    *,
    owner: str,
    project: str,
    catalog_getter: Callable[[], Any] = get_index_catalog_service,
) -> list[str]:
    """The canonical spelling plus any Windows-case aliases the catalog knows about."""
    canonical = canonicalize_scope_path(project)
    if not is_windows_scope(canonical):
        return [canonical]
    try:
        aliases = catalog_getter().equivalent_project_scopes(
            owner_user_id=owner, project=canonical, kind="code",
        )
        return list(dict.fromkeys([canonical, *(aliases or [])]))
    except Exception:  # noqa: BLE001 - preserve availability on catalog outage
        logger.exception("scope alias lookup failed for project=%s", canonical)
        return [canonical]


def resolve_indexed_ancestor(
    *,
    owner: str,
    project: str | None,
    aliases: list[str] | None,
    catalog_getter: Callable[[], Any] = get_index_catalog_service,
) -> ResolvedScope | None:
    """The indexed ancestor covering a requested directory nobody indexed, if any."""
    if not project:
        return None
    try:
        return catalog_getter().resolve_indexed_scope(
            owner_user_id=owner, kind="code", scope=project, known_scopes=aliases,
        )
    except Exception:  # noqa: BLE001 - preserve availability on catalog outage
        logger.exception("ancestor-scope lookup failed for project=%s", project)
        return None


def incomplete_scope_projects(
    *,
    owner_user_id: str,
    queue: Any,
    catalog_getter: Callable[[], Any] = get_index_catalog_service,
) -> list[str] | None:
    """Candidate incomplete scopes for owner-wide decision-10 exclusion.

    Returns ``None`` when the durable catalog read itself failed (fail closed).
    """
    try:
        catalog = catalog_getter()
        lister = getattr(catalog, "list_incomplete_code_scopes", None)
        rows = lister(owner_user_id=owner_user_id) if lister else []
    except Exception:  # noqa: BLE001 - fail closed when catalog cannot be read
        logger.warning("code scope access could not list incomplete code scopes")
        return None
    candidates = {row["project"] for row in rows if row.get("project")}
    if queue is not None:
        try:
            inventory = queue.inventory_scope_states(owner_user_id=owner_user_id)
        except Exception:  # noqa: BLE001 - queue is best-effort evidence
            logger.exception("code scope access could not read in-flight scope states")
        else:
            candidates.update(key[2] for key in inventory)
    return sorted(candidates)


def open_guarded_code_scope(
    owner_user_id: str,
    project: str,
    *,
    allow_ancestor: bool = True,
    service_getter: Callable[[], Any] = get_code_kb_service,
    catalog_getter: Callable[[], Any] = get_index_catalog_service,
    queue_getter: Callable[[], Any] = get_existing_code_index_queue,
) -> GuardedCodeScope:
    """Resolve one private scope, verify visibility, and capture a ``ScanGuard`` atomically.

    Checks ``private_scope_decision`` and constructs ``service.scan_guard`` inside ONE
    ``service.scope_snapshot`` lock so no writer can slip in between the visibility check
    and write-epoch capture.
    """
    canonical = canonicalize_scope_path(project)
    aliases = scope_aliases(owner=owner_user_id, project=canonical, catalog_getter=catalog_getter)
    path_prefix: str | None = None
    resolved_ancestor = False
    effective_project = canonical
    if allow_ancestor:
        resolved = resolve_indexed_ancestor(
            owner=owner_user_id, project=canonical, aliases=aliases,
            catalog_getter=catalog_getter,
        )
        if resolved is not None:
            effective_project = resolved.scope
            aliases = list(dict.fromkeys([resolved.scope, *resolved.aliases]))
            path_prefix = resolved.path_prefix
            resolved_ancestor = True

    service = service_getter()
    case_sensitive = not is_windows_scope(effective_project)

    def _still_complete() -> bool:
        return private_scope_decision(
            owner=owner_user_id,
            projects=aliases,
            queue=queue_getter(),
            catalog_getter=catalog_getter,
        ).allowed

    if hasattr(service, "scope_snapshot"):
        with service.scope_snapshot(owner_user_id=owner_user_id):
            queue = queue_getter()
            decision = private_scope_decision(
                owner=owner_user_id,
                projects=aliases,
                queue=queue,
                catalog_getter=catalog_getter,
            )
            if decision.allowed and hasattr(service, "scan_guard"):
                guard: ScanGuard = service.scan_guard(
                    owner_user_id=owner_user_id,
                    projects=aliases,
                    still_complete=_still_complete,
                )
            else:
                guard = UNGUARDED
    else:
        queue = queue_getter()
        decision = private_scope_decision(
            owner=owner_user_id,
            projects=aliases,
            queue=queue,
            catalog_getter=catalog_getter,
        )
        guard = UNGUARDED

    return GuardedCodeScope(
        owner_user_id=owner_user_id,
        requested_project=canonical,
        project=effective_project,
        aliases=tuple(aliases),
        path_prefix=path_prefix,
        resolved_ancestor=resolved_ancestor,
        case_sensitive=case_sensitive,
        decision=decision,
        guard=guard,
        service=service,
    )
