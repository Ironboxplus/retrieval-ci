"""Tests for Module 5: Cross-Private Reuse (5A) & Public Code Reference (5B)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client.http import models as qmodels

from app.services.code_kb.duplicates import UNGUARDED
from app.services.code_kb.reuse import (
    EMPTY_FILE_SHA256,
    find_oss_reference,
    scan_cross_private_reuse,
)
from app.services.code_kb.scope_access import GuardedCodeScope, PrivateScopeDecision
from tests.catalog_sqlite import CatalogDb

OWNER = "internal-admin"


def _unit(*vals: float) -> list[float]:
    arr = np.asarray(vals, dtype=np.float32)
    return (arr / np.linalg.norm(arr)).tolist()


class _FakePt:
    def __init__(self, pid: int, payload: dict, vector=None, score: float = 0.95):
        self.id = pid
        self.payload = payload
        self.vector = vector
        self.score = score


def test_cross_private_reuse_excludes_clones_by_sql_jaccard_and_fails_closed_on_catalog_error(tmp_path):
    db = CatalogDb(tmp_path / "reuse5a.db")
    # /repo_a and /repo_clone share 4 identical non-empty hashes -> Jaccard = 4/4 = 1.0 >= 0.30 -> excluded!
    # /repo_other shares only 0 file hashes (e.g. refactored helper) + empty __init__.py -> NOT excluded!
    for idx in range(4):
        db.add_files("/repo_a", [f"src/f{idx}.py"], owner=OWNER, content_hash=f"hash_{idx}")
        db.add_files("/repo_clone", [f"src/f{idx}.py"], owner=OWNER, content_hash=f"hash_{idx}")
    db.add_files("/repo_a", ["src/__init__.py"], owner=OWNER, content_hash=EMPTY_FILE_SHA256)
    db.add_files("/repo_other", ["lib/__init__.py"], owner=OWNER, content_hash=EMPTY_FILE_SHA256)
    db.add_files("/repo_other", ["lib/util.py"], owner=OWNER, content_hash="different_hash")

    src_points = [
        _FakePt(1, {"path": "src/f0.py", "start_line": 1, "end_line": 10, "label": "a", "project": "/repo_a"}),
        _FakePt(2, {"path": "src/f0.py", "start_line": 12, "end_line": 20, "label": "b", "project": "/repo_a"}),
    ]
    seen_filters: list[qmodels.Filter] = []

    class _FakeClient:
        def scroll(self, collection_name, *, scroll_filter, limit, offset, with_payload, with_vectors):
            return src_points, None

        def query_batch_points(self, *, collection_name, requests):
            seen_filters.append(requests[0].filter)
            return [
                SimpleNamespace(points=[
                    _FakePt(101, {"path": "lib/util.py", "start_line": 1, "end_line": 10, "label": "a", "project": "/repo_other"}, score=0.94),
                ]),
                SimpleNamespace(points=[
                    _FakePt(102, {"path": "lib/util.py", "start_line": 12, "end_line": 20, "label": "b", "project": "/repo_other"}, score=0.93),
                ]),
            ]

    def _build_real_filter(d: dict) -> qmodels.Filter:
        must = []
        must_not = []
        for k, v in d.items():
            if k == "__exclude__":
                for ek, ev in v.items():
                    if isinstance(ev, list):
                        must_not.append(qmodels.FieldCondition(key=ek, match=qmodels.MatchAny(any=ev)))
                    else:
                        must_not.append(qmodels.FieldCondition(key=ek, match=qmodels.MatchValue(value=ev)))
            elif isinstance(v, list):
                must.append(qmodels.FieldCondition(key=k, match=qmodels.MatchAny(any=v)))
            else:
                must.append(qmodels.FieldCondition(key=k, match=qmodels.MatchValue(value=v)))
        return qmodels.Filter(must=must or None, must_not=must_not or None)

    fake_vs = SimpleNamespace(
        collection_name="code_chunks",
        store=SimpleNamespace(
            supports_sparse=True,
            client=_FakeClient(),
            _build_filter=_build_real_filter,
            _dense_search_params=lambda: None,
        ),
    )
    fake_service = SimpleNamespace(vector_store=fake_vs)

    def _opener(owner, proj, *, allow_ancestor=True):
        return GuardedCodeScope(
            owner_user_id=owner, requested_project=proj, project=proj, aliases=(proj,),
            path_prefix=None, resolved_ancestor=False, case_sensitive=True,
            decision=PrivateScopeDecision(allowed=True), guard=UNGUARDED, service=fake_service,
        )

    res = scan_cross_private_reuse(
        owner_user_id=OWNER,
        project="/repo_a",
        session_factory=db.session,
        scope_opener=_opener,
        catalog_getter=lambda: db.service,
        queue_getter=lambda: None,
    )
    assert "/repo_clone" in res.excluded_clone_scopes
    assert "/repo_other" not in res.excluded_clone_scopes
    excluded_proj_vals = set()
    for cond in (seen_filters[0].must_not or ()):
        if cond.key == "project":
            excluded_proj_vals.update(getattr(cond.match, "any", []) or [])
    assert "/repo_clone" in excluded_proj_vals
    assert len(res.similar_implementations) == 1
    assert res.similar_implementations[0]["other_project"] == "/repo_other"

    # Fail closed when catalog cannot list incomplete scopes!
    class _BrokenCatalog:
        def list_incomplete_code_scopes(self, **kw):
            raise RuntimeError("sqlite down")

    res_broken = scan_cross_private_reuse(
        owner_user_id=OWNER,
        project="/repo_a",
        session_factory=db.session,
        scope_opener=_opener,
        catalog_getter=lambda: _BrokenCatalog(),
        queue_getter=lambda: None,
    )
    assert res_broken.scope_snapshot_state == "unavailable"


def test_find_oss_reference_separates_vendored_copies_from_references_and_short_circuits_empty():
    v = _unit(1.0, 0.0, 0.0, 0.0)

    class _FakePubRepo:
        def __init__(self, active):
            self._active = active

        def resolve_search_scope(self, *, source_ids, domains):
            return SimpleNamespace(source_ids=tuple(self._active.keys()), active_revisions=self._active)

    class _FakePubVS:
        def search(self, *, dense_vector, top_k, active_revisions, mode, source_ids, language):
            assert mode == "dense"
            return [
                {"source_id": "vllm", "revision": "abc123", "domain": "llm", "path": "vllm/kv.py",
                 "language": "python", "start_line": 1, "end_line": 20, "label": "kv", "score": 0.999, "code": "exact fork"},
                {"source_id": "pytorch", "revision": "def456", "domain": "ml", "path": "torch/kv.py",
                 "language": "python", "start_line": 10, "end_line": 30, "label": "kv_ref", "score": 0.86, "code": "oss ref"},
            ]

    pub_service = SimpleNamespace(
        _repository=_FakePubRepo({"vllm": "abc123", "pytorch": "def456"}),
        _vector_store=_FakePubVS(),
    )
    res = find_oss_reference(
        owner_user_id=OWNER,
        code="def kv_cache_update(k, v):\n    return k + v\n",
        public_search_service_getter=lambda: pub_service,
        embed_fn=lambda texts: [v for _ in texts],
    )
    assert len(res.vendored_or_fork_copies) == 1
    assert res.vendored_or_fork_copies[0]["source_id"] == "vllm"
    assert len(res.reference_implementations) == 1
    assert res.reference_implementations[0]["source_id"] == "pytorch"

    # Empty active revisions must short-circuit cleanly (never raise in build_scope_pair_filter).
    empty_pub = SimpleNamespace(_repository=_FakePubRepo({}), _vector_store=_FakePubVS())
    res_empty = find_oss_reference(
        owner_user_id=OWNER,
        code="def x(): return 1\n",
        public_search_service_getter=lambda: empty_pub,
        embed_fn=lambda texts: [v for _ in texts],
    )
    assert res_empty.reference_implementations == [] and res_empty.notice is not None


def test_find_oss_reference_reranks_only_references_not_vendored_copies():
    v = _unit(1.0, 0.0, 0.0, 0.0)

    class _FakePubRepo:
        def resolve_search_scope(self, *, source_ids, domains):
            return SimpleNamespace(source_ids=("vllm", "pytorch", "qdrant"), active_revisions={"vllm": "1", "pytorch": "2", "qdrant": "3"})

    class _FakePubVS:
        def search(self, *, dense_vector, top_k, active_revisions, mode, source_ids, language):
            return [
                {"source_id": "vllm", "revision": "1", "domain": "llm", "path": "vllm/kv.py",
                 "language": "python", "start_line": 1, "end_line": 10, "label": "kv", "score": 0.999, "code": "vendored"},
                {"source_id": "pytorch", "revision": "2", "domain": "ml", "path": "torch/kv.py",
                 "language": "python", "start_line": 1, "end_line": 10, "label": "kv", "score": 0.88, "code": "pytorch ref"},
                {"source_id": "qdrant", "revision": "3", "domain": "vec", "path": "qdrant/kv.py",
                 "language": "python", "start_line": 1, "end_line": 10, "label": "kv", "score": 0.82, "code": "qdrant ref"},
            ]

    seen_docs: list[str] = []

    class _FakeReranker:
        def score_pairs(self, q, texts):
            seen_docs.extend(texts)
            # Rank qdrant higher than pytorch to verify rerank reorders references only.
            return [0.40 if "pytorch" in t else 0.95 for t in texts]

    pub_service = SimpleNamespace(_repository=_FakePubRepo(), _vector_store=_FakePubVS())
    res = find_oss_reference(
        owner_user_id=OWNER,
        code="def kv_cache_update(k, v):\n    return k + v\n",
        rerank=True,
        public_search_service_getter=lambda: pub_service,
        embed_fn=lambda texts: [v for _ in texts],
        reranker_getter=lambda: _FakeReranker(),
    )
    assert res.rerank_applied is True
    assert "vendored" not in seen_docs  # vendored copy never consumed rerank budget!
    assert res.reference_implementations[0]["source_id"] == "qdrant"
    assert len(res.vendored_or_fork_copies) == 1


def test_cross_private_reuse_finds_exact_hash_copies_via_sql_and_stratifies_qdrant_queries(tmp_path):
    db = CatalogDb(tmp_path / "reuse5a_sql.db")
    # /repo_a and /repo_other share ONLY 1 identical helper file (Jaccard = 1/6 = 0.167 < 0.30 -> NOT a clone!)
    db.add_files("/repo_a", ["utils/hash_helper.py"], owner=OWNER, content_hash="shared_helper_sha", chunk_count=2)
    for i in range(5):
        db.add_files("/repo_a", [f"src/mod_{i}.py"], owner=OWNER, content_hash=f"a_only_{i}", chunk_count=4)
    db.add_files("/repo_other", ["pkg/hash_helper.py"], owner=OWNER, content_hash="shared_helper_sha", chunk_count=2)

    # 2 chunks for utils/hash_helper.py (longest spans so Pass 1 selects BOTH) + 20 chunks across 5 mods.
    # Cap max_chunks=10 (> _PRIVATE_QUERY_BATCH=8) must split into [8, 2]!
    src_points = [
        _FakePt(101, {"path": "utils/hash_helper.py", "start_line": 1, "end_line": 40, "label": "h1", "project": "/repo_a"}),
        _FakePt(102, {"path": "utils/hash_helper.py", "start_line": 41, "end_line": 80, "label": "h2", "project": "/repo_a"}),
        *[
            _FakePt(i + 1, {"path": f"src/mod_{i // 4}.py", "start_line": (i % 4) * 20 + 1,
                            "end_line": (i % 4) * 20 + 15, "label": f"fn_{i}", "project": "/repo_a"})
            for i in range(20)
        ],
    ]
    batch_sizes: list[int] = []

    class _FakeClient:
        def scroll(self, collection_name, *, scroll_filter, limit, offset, with_payload, with_vectors):
            return src_points, None

        def query_batch_points(self, *, collection_name, requests, timeout=None):
            batch_sizes.append(len(requests))
            assert timeout == 60
            # Return 2 quantized 0.991 hits for the exact-hash pair (utils/hash_helper.py <-> pkg/hash_helper.py)
            # meeting min_shared_chunks=2 -> seen_exact_keys dedup MUST block it from leaking into similar!
            return [
                SimpleNamespace(points=[
                    _FakePt(990 + req.query, {"path": "pkg/hash_helper.py", "start_line": 1, "end_line": 40,
                                              "label": "h", "project": "/repo_other"}, score=0.991)
                ] if req.query in (101, 102) else [])
                for req in requests
            ]

    fake_vs = SimpleNamespace(
        collection_name="code_chunks",
        store=SimpleNamespace(
            supports_sparse=True,
            client=_FakeClient(),
            _build_filter=lambda d: qmodels.Filter(),
            _dense_search_params=lambda: None,
        ),
    )
    fake_service = SimpleNamespace(vector_store=fake_vs)

    def _opener(owner, proj, *, allow_ancestor=True):
        return GuardedCodeScope(
            owner_user_id=owner, requested_project=proj, project=proj, aliases=(proj,),
            path_prefix=None, resolved_ancestor=False, case_sensitive=True,
            decision=PrivateScopeDecision(allowed=True), guard=UNGUARDED, service=fake_service,
        )

    res = scan_cross_private_reuse(
        owner_user_id=OWNER,
        project="/repo_a",
        max_chunks=10,
        session_factory=db.session,
        scope_opener=_opener,
        catalog_getter=lambda: db.service,
        queue_getter=lambda: None,
    )
    assert res.truncated is True
    assert res.scanned_chunks == 10
    assert batch_sizes == [8, 2]
    assert len(res.exact_copies) == 1
    assert res.exact_copies[0]["local_path"] == "utils/hash_helper.py"
    assert res.exact_copies[0]["other_project"] == "/repo_other"
    assert res.exact_copies[0]["other_path"] == "pkg/hash_helper.py"
    assert res.exact_copies[0]["match_source"] == "exact_hash"
    assert res.similar_implementations == []

    # Single-file stratification with 15 chunks and cap=10 MUST fill full budget=10 (not stop at 2)!
    from app.services.code_kb.reuse import _stratify_private_refs
    single_file_refs = [(i, "only.py", i * 10, i * 10 + 9, f"f{i}") for i in range(15)]
    picked, trunc = _stratify_private_refs(single_file_refs, cap=10, min_shared_chunks=3, case_sensitive=True)
    assert trunc is True and len(picked) == 10

