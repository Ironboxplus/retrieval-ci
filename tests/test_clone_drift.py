"""Tests for Module 1: Diff-driven Clone Drift / Missed Sibling Fix."""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np

from app.services.code_kb.analysis_store import (
    KIND_CLONE_DRIFT,
    CodeAnalysisStore,
    StoredPair,
    claim_scope_notice,
)
from app.services.code_kb.clone_drift import detect_clone_drift
from core.code_kb.duplicate_rollup import ChunkRef, DuplicateChunkPair, DuplicateFilePair
from tests.catalog_sqlite import CatalogDb

OWNER = "internal-admin"
PROJECT = "/repo"
NOW = datetime(2027, 1, 1, 12, 0, 0)


class _FakePoint:
    def __init__(self, pid: int, payload: dict, vector):
        self.id = pid
        self.payload = payload
        self.vector = vector


class _FakeClient:
    def __init__(self, points: list[_FakePoint]):
        self.points = points
        self.scroll_calls: list[dict] = []

    def scroll(self, collection_name, *, scroll_filter, limit, offset, with_payload, with_vectors):
        self.scroll_calls.append({"with_vectors": with_vectors, "with_payload": with_payload})
        allowed_paths = set()
        if scroll_filter and getattr(scroll_filter, "must", None):
            for cond in scroll_filter.must:
                if cond.key == "path":
                    if hasattr(cond.match, "any"):
                        allowed_paths.update(cond.match.any)
                    elif hasattr(cond.match, "value"):
                        allowed_paths.add(cond.match.value)
        matched = [
            p for p in self.points
            if not allowed_paths or p.payload.get("path") in allowed_paths
        ]
        return matched, None


class _FakeVectorStore:
    def __init__(self, points: list[_FakePoint], *, supports_sparse: bool = True):
        self.collection_name = "code_chunks"
        self.client = _FakeClient(points)
        self.store = SimpleNamespace(
            supports_sparse=supports_sparse,
            client=self.client,
            _build_filter=self._build_filter,
        )

    @staticmethod
    def _build_filter(d: dict):
        must = []
        for k, v in d.items():
            if isinstance(v, list):
                must.append(SimpleNamespace(key=k, match=SimpleNamespace(any=v)))
            else:
                must.append(SimpleNamespace(key=k, match=SimpleNamespace(value=v)))
        return SimpleNamespace(must=must)


def _unit(*vals: float) -> list[float]:
    arr = np.asarray(vals, dtype=np.float32)
    return (arr / np.linalg.norm(arr)).tolist()


def _make_pair(a: str, b: str, *, shared: int = 2, score: float = 0.99) -> StoredPair:
    return StoredPair(
        path_a=a, path_b=b, shared_chunks=shared, max_score=score,
        first_seen_at=NOW,
        examples=[
            {"a": {"path": a, "start_line": 1, "end_line": 10, "label": "f"},
             "b": {"path": b, "start_line": 1, "end_line": 10, "label": "f"},
             "score": score}
            for _ in range(shared)
        ],
    )


def test_targeted_one_line_bugfix_at_high_cosine_triggers_clone_drift_and_diff_preview(tmp_path):
    db = CatalogDb(tmp_path / "drift1.db")
    db.add_files(PROJECT, ["a.py", "b.py"], owner=OWNER)
    store = CodeAnalysisStore(db.session)

    # 1-line fix: cosine stays 0.995 (>= 0.92), yet diff detects missed sibling fix!
    v_a = _unit(1.0, 0.08, 0.0, 0.0)
    v_b = _unit(1.0, 0.0, 0.0, 0.0)
    pts = [
        _FakePoint(1, {"path": "a.py", "start_line": 1, "end_line": 6, "label": "retry", "project": PROJECT,
                       "code": "def retry(x):\n    if x is None:\n        raise ValueError('bad')\n    return x + 1\n"},
                   {"dense": v_a}),
        _FakePoint(2, {"path": "b.py", "start_line": 1, "end_line": 5, "label": "retry", "project": PROJECT,
                       "code": "def retry(x):\n    return x + 1\n"},
                   {"dense": v_b}),
    ]
    vs = _FakeVectorStore(pts, supports_sparse=True)
    stored = {("a.py", "b.py"): _make_pair("a.py", "b.py", shared=1, score=1.0)}
    found = {
        ("a.py", "b.py"): DuplicateFilePair(
            path_a="a.py", path_b="b.py", shared_chunks=1, max_score=0.996, mean_score=0.996,
            examples=(DuplicateChunkPair(
                a=ChunkRef(1, "a.py", 1, 6, "retry"),
                b=ChunkRef(2, "b.py", 1, 5, "retry"),
                score=0.996,
            ),),
        )
    }

    res = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["a.py"], removed_paths=[], stored_pairs=stored, found_pairs=found, now=NOW,
    )
    assert len(res.findings) == 1
    f = res.findings[0]
    assert f.edited_path == "a.py" and f.sibling_path == "b.py"
    assert f.drift_kind == "targeted_diff"
    assert "+    if x is None:" in f.diff_preview
    assert vs.client.scroll_calls[0]["with_vectors"] == ["dense"]

    notice = claim_scope_notice(OWNER, PROJECT, store=store)
    assert notice is not None and "[Clone drift]" in notice and "b.py" in notice


def test_bare_vector_store_uses_with_vectors_true_and_detects_vector_divergence(tmp_path):
    db = CatalogDb(tmp_path / "drift_bare.db")
    db.add_files(PROJECT, ["a.py", "b.py"], owner=OWNER)
    store = CodeAnalysisStore(db.session)

    # Cosine ~0.85 (dropped below 0.92 so absent from found, inside [0.78, 0.92)).
    v_a = _unit(0.85, 0.5268, 0.0, 0.0)
    v_b = _unit(1.0, 0.0, 0.0, 0.0)
    pts = [
        _FakePoint(1, {"path": "a.py", "start_line": 1, "end_line": 6, "label": "calc", "project": PROJECT,
                       "code": "def calc(a, b):\n    if b == 0:\n        return 0\n    return a / b\n"},
                   v_a),
        _FakePoint(2, {"path": "b.py", "start_line": 1, "end_line": 4, "label": "calc", "project": PROJECT,
                       "code": "def calc(a, b):\n    return a / b\n"},
                   v_b),
    ]
    vs = _FakeVectorStore(pts, supports_sparse=False)
    res = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["a.py"], removed_paths=[],
        stored_pairs={("a.py", "b.py"): _make_pair("a.py", "b.py", shared=1, score=0.98)},
        found_pairs={}, now=NOW,
    )
    assert vs.client.scroll_calls[0]["with_vectors"] is True
    assert len(res.findings) == 1
    assert res.findings[0].drift_kind == "vector_divergence"


def test_extract_to_helper_suppresses_only_when_new_pair_not_preexisting_3way(tmp_path):
    db = CatalogDb(tmp_path / "drift_helper.db")
    db.add_files(PROJECT, ["a.py", "b.py", "c.py"], owner=OWNER)
    store = CodeAnalysisStore(db.session)
    v = _unit(1.0, 0.0, 0.0, 0.0)
    pts = [
        _FakePoint(1, {"path": "a.py", "start_line": 1, "end_line": 4, "label": "f", "project": PROJECT,
                       "code": "def f(x):\n    return x + 2\n"}, {"dense": v}),
        _FakePoint(2, {"path": "b.py", "start_line": 1, "end_line": 4, "label": "f", "project": PROJECT,
                       "code": "def f(x):\n    return x + 1\n"}, {"dense": v}),
    ]
    vs = _FakeVectorStore(pts, supports_sparse=True)

    # Case 1: c.py is a NEW helper sharing code with b.py -> (b.py, c.py) in found & NOT in stored -> suppress!
    res1 = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["a.py", "c.py"], removed_paths=[],
        stored_pairs={("a.py", "b.py"): _make_pair("a.py", "b.py", shared=1, score=0.99)},
        found_pairs={
            ("b.py", "c.py"): DuplicateFilePair("b.py", "c.py", 1, 0.99, 0.99),
        },
        now=NOW,
    )
    assert res1.findings == [] and res1.suppressed_refactors == 1

    # Case 2: pre-existing 3-way clone (a, b, c) where a & c edited but b forgotten -> MUST NOT suppress!
    res2 = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["a.py", "c.py"], removed_paths=[],
        stored_pairs={
            ("a.py", "b.py"): _make_pair("a.py", "b.py", shared=1, score=0.99),
            ("b.py", "c.py"): _make_pair("b.py", "c.py", shared=1, score=0.99),
        },
        found_pairs={
            ("b.py", "c.py"): DuplicateFilePair("b.py", "c.py", 1, 0.95, 0.95),
        },
        now=NOW,
    )
    assert len(res2.findings) == 1 and res2.findings[0].sibling_path == "b.py"


def test_commit_2_sibling_catchup_invalidates_undelivered_commit_1_drift_alert(tmp_path):
    db = CatalogDb(tmp_path / "drift_inv.db")
    db.add_files(PROJECT, ["a.py", "b.py"], owner=OWNER)
    store = CodeAnalysisStore(db.session)
    v = _unit(1.0, 0.05, 0.0, 0.0)
    pts = [
        _FakePoint(1, {"path": "a.py", "start_line": 1, "end_line": 5, "label": "f", "project": PROJECT,
                       "code": "def f(x):\n    if x < 0: return 0\n    return x\n"}, {"dense": v}),
        _FakePoint(2, {"path": "b.py", "start_line": 1, "end_line": 4, "label": "f", "project": PROJECT,
                       "code": "def f(x):\n    return x\n"}, {"dense": _unit(1.0, 0.0, 0.0, 0.0)}),
    ]
    vs = _FakeVectorStore(pts, supports_sparse=True)

    # Commit 1 edits a.py -> publishes undelivered drift alert (NOT claimed yet!)
    res1 = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["a.py"], removed_paths=[],
        stored_pairs={("a.py", "b.py"): _make_pair("a.py", "b.py", shared=1, score=1.0)},
        found_pairs={}, now=NOW,
    )
    assert len(res1.findings) == 1

    # Commit 2 edits b.py so it matches a.py -> must invalidate Commit 1's undelivered notice!
    pts[1].payload["code"] = pts[0].payload["code"]
    pts[1].vector = {"dense": v}
    res2 = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["b.py"], removed_paths=[],
        stored_pairs={("a.py", "b.py"): _make_pair("a.py", "b.py", shared=1, score=1.0)},
        found_pairs={}, now=NOW,
    )
    assert res2.findings == [] and res2.invalidated_previous is True
    assert claim_scope_notice(OWNER, PROJECT, store=store) is None


def test_adding_unrelated_chunk_to_preexisting_clone_does_not_false_alarm(tmp_path):
    db = CatalogDb(tmp_path / "drift_unrelated.db")
    db.add_files(PROJECT, ["a.py", "b.py"], owner=OWNER)
    store = CodeAnalysisStore(db.session)
    v0 = _unit(1.0, 0.0, 0.0, 0.0)
    # Chunk 1 of a.py is identical to chunk 1 of b.py; chunk 2 is a brand-new chunk in a.py
    # whose vector happens to be ~0.85 similar to b.py's chunk 1.
    v_new = _unit(0.85, 0.5268, 0.0, 0.0)
    pts = [
        _FakePoint(1, {"path": "a.py", "start_line": 1, "end_line": 4, "label": "same", "project": PROJECT,
                       "code": "def same(x):\n    return x * 2\n"}, {"dense": v0}),
        _FakePoint(2, {"path": "a.py", "start_line": 10, "end_line": 14, "label": "extra", "project": PROJECT,
                       "code": "def extra(y):\n    return y + 99\n"}, {"dense": v_new}),
        _FakePoint(3, {"path": "b.py", "start_line": 1, "end_line": 4, "label": "same", "project": PROJECT,
                       "code": "def same(x):\n    return x * 2\n"}, {"dense": v0}),
    ]
    vs = _FakeVectorStore(pts, supports_sparse=True)
    res = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["a.py"], removed_paths=[],
        stored_pairs={("a.py", "b.py"): _make_pair("a.py", "b.py", shared=1, score=1.0)},
        found_pairs={("a.py", "b.py"): DuplicateFilePair("a.py", "b.py", 1, 1.0, 1.0)},
        now=NOW,
    )
    assert res.findings == []


def test_repeat_edit_to_same_file_is_suppressed_by_cooldown_until_sibling_changes(tmp_path):
    db = CatalogDb(tmp_path / "drift_cd.db")
    db.add_files(PROJECT, ["a.py", "b.py"], owner=OWNER)
    store = CodeAnalysisStore(db.session)
    v_a = _unit(1.0, 0.08, 0.0, 0.0)
    v_b = _unit(1.0, 0.0, 0.0, 0.0)
    pts = [
        _FakePoint(1, {"path": "a.py", "start_line": 1, "end_line": 6, "label": "retry", "project": PROJECT,
                       "code": "def retry(x):\n    if x is None:\n        raise ValueError('bad')\n    return x + 1\n"},
                   {"dense": v_a}),
        _FakePoint(2, {"path": "b.py", "start_line": 1, "end_line": 5, "label": "retry", "project": PROJECT,
                       "code": "def retry(x):\n    return x + 1\n"},
                   {"dense": v_b}),
    ]
    vs = _FakeVectorStore(pts, supports_sparse=True)
    stored = {("a.py", "b.py"): _make_pair("a.py", "b.py", shared=1, score=1.0)}

    res1 = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["a.py"], removed_paths=[], stored_pairs=stored, found_pairs={}, now=NOW,
    )
    assert len(res1.findings) == 1
    assert claim_scope_notice(OWNER, PROJECT, store=store) is not None

    # Second edit to a.py while b.py is unchanged -> MUST be suppressed by cooldown!
    res2 = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["a.py"], removed_paths=[], stored_pairs=stored, found_pairs={}, now=NOW,
    )
    assert res2.findings == [] and res2.suppressed_cooldown == 1


def test_windows_case_insensitive_paths_and_deleted_sibling_filtered(tmp_path):
    db = CatalogDb(tmp_path / "drift_win.db")
    db.add_files("E:/work/repo", ["Z_helper.py", "a_service.py"], owner=OWNER)
    store = CodeAnalysisStore(db.session)
    v = _unit(1.0, 0.05, 0.0, 0.0)
    pts = [
        _FakePoint(1, {"path": "a_service.py", "start_line": 1, "end_line": 4, "label": "f", "project": "E:/work/repo",
                       "code": "def f(x):\n    return x + 2\n"}, {"dense": v}),
        _FakePoint(2, {"path": "Z_helper.py", "start_line": 1, "end_line": 4, "label": "f", "project": "E:/work/repo",
                       "code": "def f(x):\n    return x + 1\n"}, {"dense": _unit(1.0, 0.0, 0.0, 0.0)}),
    ]
    vs = _FakeVectorStore(pts, supports_sparse=True)

    # Deleted sibling (not in catalog at all -> live_hashes empty) MUST be filtered out!
    res_del = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project="E:/work/repo", aliases=["E:/work/repo"],
        changed_paths=["A_Service.py"], removed_paths=[],
        stored_pairs={("A_Service.py", "missing_sib.py"): _make_pair("A_Service.py", "missing_sib.py", shared=1, score=0.99)},
        found_pairs={}, case_sensitive=False, now=NOW,
    )
    assert res_del.findings == []

    # Mixed-case Windows edit detects drift cleanly.
    res_win = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project="E:/work/repo", aliases=["E:/work/repo"],
        changed_paths=["A_SERVICE.py"], removed_paths=[],
        stored_pairs={("Z_helper.py", "a_service.py"): _make_pair("Z_helper.py", "a_service.py", shared=1, score=0.99)},
        found_pairs={}, case_sensitive=False, now=NOW,
    )
    assert len(res_win.findings) == 1


def test_clone_drift_merges_undelivered_and_prunes_without_bumping_version(tmp_path):
    db = CatalogDb(tmp_path / "drift_merge.db")
    db.add_files(PROJECT, ["a1.py", "b1.py", "a2.py", "b2.py"], owner=OWNER)
    store = CodeAnalysisStore(db.session)
    v_ed = _unit(1.0, 0.08, 0.0, 0.0)
    v_sib = _unit(1.0, 0.0, 0.0, 0.0)
    pts = [
        _FakePoint(1, {"path": "a1.py", "start_line": 1, "end_line": 5, "label": "f1", "project": PROJECT,
                       "code": "def f1(x):\n    if x < 0: raise ValueError()\n    return x + 1\n"}, {"dense": v_ed}),
        _FakePoint(2, {"path": "b1.py", "start_line": 1, "end_line": 4, "label": "f1", "project": PROJECT,
                       "code": "def f1(x):\n    return x + 1\n"}, {"dense": v_sib}),
        _FakePoint(3, {"path": "a2.py", "start_line": 1, "end_line": 5, "label": "f2", "project": PROJECT,
                       "code": "def f2(y):\n    if y < 0: raise ValueError()\n    return y + 2\n"}, {"dense": v_ed}),
        _FakePoint(4, {"path": "b2.py", "start_line": 1, "end_line": 4, "label": "f2", "project": PROJECT,
                       "code": "def f2(y):\n    return y + 2\n"}, {"dense": v_sib}),
    ]
    vs = _FakeVectorStore(pts, supports_sparse=True)

    # First edit produces drift on (a1.py, b1.py) — undelivered.
    r1 = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["a1.py"], removed_paths=[],
        stored_pairs={("a1.py", "b1.py"): _make_pair("a1.py", "b1.py", shared=1, score=1.0)},
        found_pairs={}, now=NOW,
    )
    assert len(r1.findings) == 1

    # Second edit BEFORE delivery produces drift on (a2.py, b2.py) — MUST merge, not overwrite!
    r2 = detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["a2.py"], removed_paths=[],
        stored_pairs={("a2.py", "b2.py"): _make_pair("a2.py", "b2.py", shared=1, score=1.0)},
        found_pairs={}, now=NOW,
    )
    assert len(r2.findings) == 1
    st_merged = store.get_state(OWNER, PROJECT, kind="clone_drift")
    assert st_merged is not None and st_merged.summary["count"] == 2
    assert ":0-0" not in (st_merged.summary.get("text") or "")
    assert "a1.py:1-5" in (st_merged.summary.get("text") or "")
    assert "b1.py:1-4" in (st_merged.summary.get("text") or "")
    v_before_prune = st_merged.version

    # Sibling b1.py catches up -> prune (a1.py, b1.py) in-place WITHOUT bumping version,
    # and ensure text no longer mentions b1.py and keeps real line numbers for b2.py!
    detect_clone_drift(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["b1.py"], removed_paths=[], stored_pairs={}, found_pairs={}, now=NOW,
    )
    st_pruned = store.get_state(OWNER, PROJECT, kind="clone_drift")
    assert st_pruned is not None
    assert st_pruned.version == v_before_prune
    assert st_pruned.summary["count"] == 1
    assert "b1.py" not in (st_pruned.summary.get("text") or "")
    assert "b2.py:1-4" in (st_pruned.summary.get("text") or "")
    assert ":0-0" not in (st_pruned.summary.get("text") or "")

