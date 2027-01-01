"""Tests for Module 7: Misplaced Files (7A) & AI Dead-Code Candidates (7B)."""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np

from app.services.code_kb.code_health import analyze_code_health
from app.services.code_kb.duplicates import UNGUARDED
from app.services.code_kb.scope_access import GuardedCodeScope, PrivateScopeDecision
from tests.catalog_sqlite import CatalogDb

OWNER = "internal-admin"
PROJECT = "/repo"
NOW = datetime(2027, 1, 1, 12, 0, 0)


def _unit(*vals: float) -> list[float]:
    arr = np.asarray(vals, dtype=np.float32)
    return (arr / np.linalg.norm(arr)).tolist()


class _FakePt:
    def __init__(self, pid: int, payload: dict, vector=None):
        self.id = pid
        self.payload = payload
        self.vector = vector


class _FakeVS:
    def __init__(self, points: list[_FakePt]):
        self.collection_name = "code_chunks"
        self.points = points
        self.store = SimpleNamespace(
            supports_sparse=True,
            client=self,
            _build_filter=lambda d: d,
        )

    def scroll(self, collection_name, *, scroll_filter, limit, offset, with_payload, with_vectors):
        allowed = set(scroll_filter.get("path") or ())
        matched = [p for p in self.points if not allowed or p.payload.get("path") in allowed]
        return matched, None


def test_misplaced_files_flags_outlier_and_excludes_architectural_layers(tmp_path):
    db = CatalogDb(tmp_path / "health7a.db")
    # Dir A (core/billing): 4 cohesive files on basis 0, PLUS 1 misplaced file on basis 1!
    # Dir B (core/storage): 5 cohesive files on basis 1.
    # Layer dir (app/routes): 3 files near basis 1 -> MUST be excluded as architectural layer!
    paths = [
        "core/billing/b1.py", "core/billing/b2.py", "core/billing/b3.py",
        "core/billing/b4.py", "core/billing/qdrant_stray.py",
        "core/storage/s1.py", "core/storage/s2.py", "core/storage/s3.py",
        "core/storage/s4.py", "core/storage/s5.py",
        "app/routes/r1.py", "app/routes/r2.py", "app/routes/r3.py",
    ]
    db.add_files(PROJECT, paths, owner=OWNER, chunk_count=1, changed_at=NOW)

    v_bill = _unit(1.0, 0.0, 0.0, 0.0)
    v_stor = _unit(0.0, 1.0, 0.0, 0.0)
    pts = []
    for i, p in enumerate(paths, start=1):
        vec = v_bill if (p.startswith("core/billing/") and "stray" not in p) else v_stor
        pts.append(_FakePt(
            i,
            {"path": p, "language": "python", "start_line": 1, "end_line": 5, "label": "fn",
             "project": PROJECT, "code": "def fn():\n    return 1\n"},
            {"dense": vec},
        ))
    fake_service = SimpleNamespace(vector_store=_FakeVS(pts))

    def _opener(owner, proj, *, allow_ancestor=True):
        return GuardedCodeScope(
            owner_user_id=owner, requested_project=proj, project=proj, aliases=(proj,),
            path_prefix=None, resolved_ancestor=False, case_sensitive=True,
            decision=PrivateScopeDecision(allowed=True), guard=UNGUARDED, service=fake_service,
        )

    res = analyze_code_health(
        owner_user_id=OWNER, project=PROJECT,
        include_misplaced=True, include_dead_code=False,
        include_doc_staleness=False, include_alerts=False,
        session_factory=db.session, scope_opener=_opener,
    )
    assert len(res.misplaced_files) == 1
    hit = res.misplaced_files[0]
    assert hit["path"] == "core/billing/qdrant_stray.py"
    assert hit["current_dir"] == "core/billing"
    assert hit["suggested_dir"] == "core/storage"


def test_dead_code_checks_same_file_and_full_scope_refs_and_fails_closed_when_oversized(tmp_path):
    db = CatalogDb(tmp_path / "health7b.db")
    paths = [
        "core/billing/engine.py",
        "app/routes/billing_api.py",
        "tests/test_billing.py",
    ]
    db.add_files(PROJECT, paths, owner=OWNER, chunk_count=1, changed_at=NOW)

    engine_code = (
        "def calculate_price(x):\n"
        "    return _internal_tax(x)\n\n"
        "def _internal_tax(x):\n"
        "    return x * 1.1\n\n"
        "def legacy_test_only_fn(x):\n"
        "    return x + 1\n\n"
        "def zombie_orphan_fn(x):\n"
        "    return x + 2\n"
    )
    route_code = "import engine\ndef endpoint(x):\n    return engine.calculate_price(x)\n"
    test_code = "def test_old():\n    assert legacy_test_only_fn(1) == 2\n"

    pts = [
        _FakePt(1, {"path": "core/billing/engine.py", "language": "python", "start_line": 1, "end_line": 12,
                    "label": "calculate_price", "project": PROJECT, "code": engine_code}),
        _FakePt(2, {"path": "app/routes/billing_api.py", "language": "python", "start_line": 1, "end_line": 3,
                    "label": "endpoint", "project": PROJECT, "code": route_code}),
        _FakePt(3, {"path": "tests/test_billing.py", "language": "python", "start_line": 1, "end_line": 2,
                    "label": "test_old", "project": PROJECT, "code": test_code}),
    ]
    fake_service = SimpleNamespace(vector_store=_FakeVS(pts))

    def _opener(owner, proj, *, allow_ancestor=True):
        return GuardedCodeScope(
            owner_user_id=owner, requested_project=proj, project=proj, aliases=(proj,),
            path_prefix=None, resolved_ancestor=False, case_sensitive=True,
            decision=PrivateScopeDecision(allowed=True), guard=UNGUARDED, service=fake_service,
        )

    # Even with path_glob="core/billing/", reference universe R MUST include app/routes/ & tests/!
    res = analyze_code_health(
        owner_user_id=OWNER, project=PROJECT, path_glob="core/billing/",
        include_misplaced=False, include_dead_code=True,
        include_doc_staleness=False, include_alerts=False,
        session_factory=db.session, scope_opener=_opener,
    )
    unref_names = {r["name"] for r in res.orphan_unreferenced}
    test_only_names = {r["name"] for r in res.test_only_orphan}
    assert unref_names == {"zombie_orphan_fn"}        # _internal_tax (same-file) & calculate_price (route) LIVE!
    assert test_only_names == {"legacy_test_only_fn"}  # called ONLY in tests/test_billing.py!

    # Oversized scope MUST fail closed (skip dead_code) even when path_glob is provided!
    db.add_files(PROJECT, ["huge/big.py"], owner=OWNER, chunk_count=20000)
    res_big = analyze_code_health(
        owner_user_id=OWNER, project=PROJECT, path_glob="core/billing/",
        include_misplaced=False, include_dead_code=True,
        include_doc_staleness=False, include_alerts=False,
        max_chunks=5000,
        session_factory=db.session, scope_opener=_opener,
    )
    assert res_big.dead_code_skipped_reason == "scope_exceeds_max_chunks"
    assert res_big.orphan_unreferenced == []


def test_windows_mixed_case_dirs_do_not_split_in_7a_and_root_anchored_exclude_allowed(tmp_path):
    db = CatalogDb(tmp_path / "health_win.db")
    win_proj = "E:/work/repo"
    paths = [
        "Core/Billing/b1.py", "core/billing/b2.py", "CORE/BILLING/b3.py",
        "core/storage/s1.py", "core/storage/s2.py", "core/storage/s3.py",
    ]
    db.add_files(win_proj, paths, owner=OWNER, chunk_count=1, changed_at=NOW)
    v_bill = _unit(1.0, 0.0, 0.0, 0.0)
    v_stor = _unit(0.0, 1.0, 0.0, 0.0)
    pts = [
        _FakePt(i, {"path": p, "language": "python", "start_line": 1, "end_line": 4,
                    "label": "fn", "project": win_proj, "code": "def fn(): return 1\n"},
                {"dense": v_bill if "billing" in p.lower() else v_stor})
        for i, p in enumerate(paths, start=1)
    ]
    fake_service = SimpleNamespace(vector_store=_FakeVS(pts))

    def _opener(owner, proj, *, allow_ancestor=True):
        return GuardedCodeScope(
            owner_user_id=owner, requested_project=proj, project=win_proj, aliases=(win_proj,),
            path_prefix=None, resolved_ancestor=False, case_sensitive=False,
            decision=PrivateScopeDecision(allowed=True), guard=UNGUARDED, service=fake_service,
        )

    res = analyze_code_health(
        owner_user_id=OWNER, project=win_proj,
        include_misplaced=True, include_dead_code=False,
        include_doc_staleness=False, include_alerts=False,
        exclude_globs=["/storage/"],
        session_factory=db.session, scope_opener=_opener,
    )
    # Mixed-case Core/Billing vs core/billing MUST merge into one directory -> 0 misplaced files!
    assert res.misplaced_files == []
    assert res.files_analyzed_7a == 6


def test_7a_still_scans_selected_dirs_when_catalog_exceeds_max_chunks_and_409_propagates(tmp_path):
    db = CatalogDb(tmp_path / "health_trunc.db")
    # 3 directories: dir_a (3 files, 3 chunks), dir_b (4 files, 4 chunks — >= _MIN_FOREIGN_COUNT=4),
    # dir_huge (3 files, 900 chunks).
    # With max_chunks=100, dir_huge is skipped during budgeting (dirs_truncated=True),
    # yet dir_a & dir_b MUST still be scrolled and the misplaced file in dir_a MUST be detected!
    db.add_files(
        PROJECT,
        [
            "dir_a/a1.py", "dir_a/a2.py", "dir_a/wrong_in_a.py",
            "dir_b/b1.py", "dir_b/b2.py", "dir_b/b3.py", "dir_b/b4.py",
        ],
        owner=OWNER, chunk_count=1, changed_at=NOW,
    )
    db.add_files(
        PROJECT,
        ["dir_huge/h1.py", "dir_huge/h2.py", "dir_huge/h3.py"],
        owner=OWNER, chunk_count=300, changed_at=NOW,
    )
    v_a = _unit(1.0, 0.0, 0.0, 0.0)
    v_b = _unit(0.0, 1.0, 0.0, 0.0)
    pts = [
        _FakePt(1, {"path": "dir_a/a1.py", "language": "python", "start_line": 1, "end_line": 4, "label": "f", "project": PROJECT, "code": "def f(): pass"}, {"dense": v_a}),
        _FakePt(2, {"path": "dir_a/a2.py", "language": "python", "start_line": 1, "end_line": 4, "label": "f", "project": PROJECT, "code": "def f(): pass"}, {"dense": v_a}),
        _FakePt(3, {"path": "dir_a/wrong_in_a.py", "language": "python", "start_line": 1, "end_line": 4, "label": "f", "project": PROJECT, "code": "def f(): pass"}, {"dense": v_b}),
        _FakePt(4, {"path": "dir_b/b1.py", "language": "python", "start_line": 1, "end_line": 4, "label": "f", "project": PROJECT, "code": "def f(): pass"}, {"dense": v_b}),
        _FakePt(5, {"path": "dir_b/b2.py", "language": "python", "start_line": 1, "end_line": 4, "label": "f", "project": PROJECT, "code": "def f(): pass"}, {"dense": v_b}),
        _FakePt(6, {"path": "dir_b/b3.py", "language": "python", "start_line": 1, "end_line": 4, "label": "f", "project": PROJECT, "code": "def f(): pass"}, {"dense": v_b}),
        _FakePt(7, {"path": "dir_b/b4.py", "language": "python", "start_line": 1, "end_line": 4, "label": "f", "project": PROJECT, "code": "def f(): pass"}, {"dense": v_b}),
    ]
    fake_service = SimpleNamespace(vector_store=_FakeVS(pts))

    def _opener(owner, proj, *, allow_ancestor=True):
        return GuardedCodeScope(
            owner_user_id=owner, requested_project=proj, project=proj, aliases=(proj,),
            path_prefix=None, resolved_ancestor=False, case_sensitive=True,
            decision=PrivateScopeDecision(allowed=True), guard=UNGUARDED, service=fake_service,
        )

    res = analyze_code_health(
        owner_user_id=OWNER, project=PROJECT, path_glob="dir_a/",
        include_misplaced=True, include_dead_code=False,
        include_doc_staleness=False, include_alerts=False,
        max_chunks=100,
        session_factory=db.session, scope_opener=_opener,
    )
    assert res.truncated is True
    assert res.files_analyzed_7a == 7
    assert [m["path"] for m in res.misplaced_files] == ["dir_a/wrong_in_a.py"]

    # Repeated ScopeChangedDuringScan MUST propagate so REST layer maps to HTTP 409!
    from app.services.code_kb.duplicates import ScopeChangedDuringScan
    import pytest

    class _AlwaysMutatingGuard:
        from contextlib import contextmanager
        @contextmanager
        def batch(self):
            raise ScopeChangedDuringScan("mutated")
            yield  # pragma: no cover
        def finish(self):
            raise ScopeChangedDuringScan("mutated")

    def _mutating_opener(owner, proj, *, allow_ancestor=True):
        return GuardedCodeScope(
            owner_user_id=owner, requested_project=proj, project=proj, aliases=(proj,),
            path_prefix=None, resolved_ancestor=False, case_sensitive=True,
            decision=PrivateScopeDecision(allowed=True), guard=_AlwaysMutatingGuard(), service=fake_service,
        )

    with pytest.raises(ScopeChangedDuringScan):
        analyze_code_health(
            owner_user_id=OWNER, project=PROJECT,
            include_misplaced=True, include_dead_code=False,
            include_doc_staleness=False, include_alerts=False,
            session_factory=db.session, scope_opener=_mutating_opener,
        )

