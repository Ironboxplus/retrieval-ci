"""Tests for Module 6: Semantic Test-Gap & Template Recommender."""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np

from app.services.code_kb.duplicates import UNGUARDED
from app.services.code_kb.scope_access import GuardedCodeScope, PrivateScopeDecision
from app.services.code_kb.test_gaps import find_untested_code, is_test_path
from tests.catalog_sqlite import CatalogDb

OWNER = "internal-admin"
PROJECT = "/repo"
NOW = datetime(2027, 1, 1, 12, 0, 0)


def _unit(*vals: float) -> list[float]:
    arr = np.asarray(vals, dtype=np.float32)
    return (arr / np.linalg.norm(arr)).tolist()


class _FakePt:
    def __init__(self, pid: int, payload: dict, vector):
        self.id = pid
        self.payload = payload
        self.vector = vector


class _FakeVS:
    def __init__(self, points: list[_FakePt], *, supports_sparse: bool = True):
        self.collection_name = "code_chunks"
        self.points = points
        self.store = SimpleNamespace(
            supports_sparse=supports_sparse,
            client=self,
            _build_filter=lambda d: d,
        )

    def scroll(self, collection_name, *, scroll_filter, limit, offset, with_payload, with_vectors):
        allowed = set(scroll_filter.get("path") or ())
        matched = [p for p in self.points if not allowed or p.payload.get("path") in allowed]
        return matched, None


def test_is_test_path_does_not_misclassify_latest_or_contest():
    assert is_test_path("tests/test_billing.py") is True
    assert is_test_path("pkg/foo_test.go") is True
    assert is_test_path("src/app.spec.ts") is True
    assert is_test_path("app/latest.py") is False
    assert is_test_path("app/contest_runner.py") is False


def test_find_untested_code_checks_routes_recommends_nearest_tested_sibling_and_honors_path_glob(tmp_path):
    db = CatalogDb(tmp_path / "tg.db")
    # Multi-host duplicate catalog rows for the same file MUST deduplicate cleanly!
    db.add_files(PROJECT, ["app/billing/tested_calc.py", "app/billing/untested_calc.py",
                           "app/api/routes.py", "tests/test_billing.py", "docs/openapi.json"],
                 owner=OWNER, host="h1", chunk_count=1, changed_at=NOW)
    db.add_files(PROJECT, ["app/billing/tested_calc.py"], owner=OWNER, host="h2", chunk_count=1)

    v_billing = _unit(1.0, 0.0, 0.0, 0.0)
    v_untested_billing = _unit(0.95, 0.31, 0.0, 0.0)  # close to tested_calc, distinct from unrelated test vec
    v_test_billing = _unit(0.3, 0.95, 0.0, 0.0)       # cosine ~0.58 with untested_calc (< 0.68)

    tested_code = (
        "def compute_invoice_total(items):\n"
        + "\n".join(f"    x{i} = {i}" for i in range(10))
        + "\n    return sum(items)\n"
    )
    untested_code = (
        "def compute_refund_amount(items):\n"
        + "\n".join(f"    y{i} = {i}" for i in range(10))
        + "\n    return sum(items)\n"
    )
    route_code = (
        "@router.post('/api/custom/untested')\n"
        "def handle_custom_refund(req):\n"
        + "\n".join(f"    z{i} = {i}" for i in range(10))
        + "\n    return req\n"
    )
    test_code = (
        "def test_invoice():\n"
        "    assert compute_invoice_total([1, 2]) == 3\n"
    )

    pts = [
        _FakePt(1, {"path": "app/billing/tested_calc.py", "language": "python", "start_line": 1, "end_line": 13,
                    "label": "compute_invoice_total", "project": PROJECT, "code": tested_code}, {"dense": v_billing}),
        _FakePt(2, {"path": "app/billing/untested_calc.py", "language": "python", "start_line": 1, "end_line": 13,
                    "label": "compute_refund_amount", "project": PROJECT, "code": untested_code}, {"dense": v_untested_billing}),
        _FakePt(3, {"path": "app/api/routes.py", "language": "python", "start_line": 1, "end_line": 14,
                    "label": "handle_custom_refund", "project": PROJECT, "code": route_code}, {"dense": _unit(0.0, 0.0, 1.0, 0.0)}),
        _FakePt(4, {"path": "tests/test_billing.py", "language": "python", "start_line": 1, "end_line": 3,
                    "label": "test_invoice", "project": PROJECT, "code": test_code}, {"dense": v_test_billing}),
    ]
    fake_service = SimpleNamespace(vector_store=_FakeVS(pts))

    def _opener(owner, proj, *, allow_ancestor=True):
        return GuardedCodeScope(
            owner_user_id=owner, requested_project=proj, project=proj, aliases=(proj,),
            path_prefix=None, resolved_ancestor=False, case_sensitive=True,
            decision=PrivateScopeDecision(allowed=True), guard=UNGUARDED, service=fake_service,
        )

    # Full scan: BOTH untested_calc.py AND routes.py (decorated @router.post!) MUST be caught!
    res = find_untested_code(
        owner_user_id=OWNER, project=PROJECT, min_lines=10,
        session_factory=db.session, scope_opener=_opener,
    )
    by_path = {g["path"]: g for g in res.gaps}
    assert "app/billing/tested_calc.py" not in by_path
    assert "app/billing/untested_calc.py" in by_path
    assert "app/api/routes.py" in by_path  # is_entrypoint NOT skipped in M6!
    # Sibling template recommender points to tested_calc -> tests/test_billing.py!
    tpl = by_path["app/billing/untested_calc.py"]["recommended_template"]
    assert tpl is not None and tpl["sibling_path"] == "app/billing/tested_calc.py"
    assert "tests/test_billing.py" in tpl["test_files"]

    # Narrow path_glob targeting ONLY untested_calc.py MUST still find tests/ AND sibling template!
    res_narrow = find_untested_code(
        owner_user_id=OWNER, project=PROJECT, path_glob="app/billing/untested_calc.py", min_lines=10,
        session_factory=db.session, scope_opener=_opener,
    )
    assert res_narrow.test_files_count == 1
    assert len(res_narrow.gaps) == 1
    assert res_narrow.gaps[0]["recommended_template"]["test_files"] == ["tests/test_billing.py"]


def test_per_route_lexical_coverage_root_anchored_exclude_and_rust_reversed_chunks(tmp_path):
    db = CatalogDb(tmp_path / "tg_edge.db")
    db.add_files(
        PROJECT,
        ["app/routes.py", "src/kernel.rs", "tests/test_routes.py", "storage/junk.py"],
        owner=OWNER, chunk_count=1, changed_at=NOW,
    )
    routes_code = (
        "@router.post('/api/v1/tested-route')\n"
        "def tested_route_handler(x):\n"
        + "\n".join(f"    a{i} = {i}" for i in range(10))
        + "\n    return x\n\n"
        "@router.post('/api/v1/untested-route')\n"
        "def untested_route_handler(x):\n"
        + "\n".join(f"    b{i} = {i}" for i in range(10))
        + "\n    return x\n"
    )
    # Rust chunks stored in REVERSED scroll order (#[cfg(test)] chunk before prod chunk)
    rust_test_chunk = "#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { rust_tested_fn(); }\n}\n"
    rust_prod_chunk = (
        "fn rust_tested_fn() {\n" + "\n".join(f"    let a{i} = {i};" for i in range(10)) + "\n}\n"
        "fn rust_untested_fn() {\n" + "\n".join(f"    let b{i} = {i};" for i in range(10)) + "\n}\n"
    )
    v_a = _unit(1.0, 0.0, 0.0, 0.0)
    v_b = _unit(0.0, 1.0, 0.0, 0.0)
    pts = [
        _FakePt(1, {"path": "app/routes.py", "language": "python", "start_line": 1, "end_line": 28,
                    "label": "tested_route_handler", "project": PROJECT, "code": routes_code}, {"dense": v_a}),
        _FakePt(2, {"path": "src/kernel.rs", "language": "rust", "start_line": 30, "end_line": 35,
                    "label": "tests", "project": PROJECT, "code": rust_test_chunk}, {"dense": v_a}),
        _FakePt(3, {"path": "src/kernel.rs", "language": "rust", "start_line": 1, "end_line": 25,
                    "label": "rust_tested_fn", "project": PROJECT, "code": rust_prod_chunk}, {"dense": v_a}),
        _FakePt(4, {"path": "tests/test_routes.py", "language": "python", "start_line": 1, "end_line": 3,
                    "label": "test_r", "project": PROJECT,
                    "code": "def test_r(client):\n    client.post('/api/v1/tested-route')\n"}, {"dense": v_b}),
    ]
    fake_service = SimpleNamespace(vector_store=_FakeVS(pts))

    def _opener(owner, proj, *, allow_ancestor=True):
        return GuardedCodeScope(
            owner_user_id=owner, requested_project=proj, project=proj, aliases=(proj,),
            path_prefix=None, resolved_ancestor=False, case_sensitive=True,
            decision=PrivateScopeDecision(allowed=True), guard=UNGUARDED, service=fake_service,
        )

    # Root-anchored "/storage/" must be accepted without ValueError!
    res = find_untested_code(
        owner_user_id=OWNER, project=PROJECT, min_lines=10,
        exclude_globs=["/storage/"],
        session_factory=db.session, scope_opener=_opener,
    )
    by_path = {g["path"]: g for g in res.gaps}
    # Only untested_route_handler flagged (tested_route_handler covered by /api/v1/tested-route!)
    assert [s["name"] for s in by_path["app/routes.py"]["untested_symbols"]] == ["untested_route_handler"]
    assert by_path["app/routes.py"]["recommended_template"]["reason"] == "same_file_existing_tests"
    # Rust reversed scroll order still credits rust_tested_fn and flags rust_untested_fn!
    assert [s["name"] for s in by_path["src/kernel.rs"]["untested_symbols"]] == ["rust_untested_fn"]


def test_comment_mention_in_test_file_does_not_count_as_lexical_coverage(tmp_path):
    db = CatalogDb(tmp_path / "tg_comment.db")
    db.add_files(
        PROJECT,
        ["app/calc.py", "tests/test_calc.py"],
        owner=OWNER, chunk_count=1, changed_at=NOW,
    )
    prod_code = (
        "def compute_secret_score(vals):\n"
        + "\n".join(f"    v{i} = {i}" for i in range(10))
        + "\n    return sum(vals)\n"
    )
    test_code = (
        "# TODO: write unit tests for compute_secret_score soon\n"
        "def test_placeholder():\n"
        "    note = 'compute_secret_score not tested yet'\n"
        "    assert True\n"
    )
    pts = [
        _FakePt(1, {"path": "app/calc.py", "language": "python", "start_line": 1, "end_line": 15,
                    "label": "compute_secret_score", "project": PROJECT, "code": prod_code},
                {"dense": _unit(1.0, 0.0, 0.0, 0.0)}),
        _FakePt(2, {"path": "tests/test_calc.py", "language": "python", "start_line": 1, "end_line": 5,
                    "label": "test_placeholder", "project": PROJECT, "code": test_code},
                {"dense": _unit(0.0, 1.0, 0.0, 0.0)}),
    ]
    fake_service = SimpleNamespace(vector_store=_FakeVS(pts))

    def _opener(owner, proj, *, allow_ancestor=True):
        return GuardedCodeScope(
            owner_user_id=owner, requested_project=proj, project=proj, aliases=(proj,),
            path_prefix=None, resolved_ancestor=False, case_sensitive=True,
            decision=PrivateScopeDecision(allowed=True), guard=UNGUARDED, service=fake_service,
        )

    res = find_untested_code(
        owner_user_id=OWNER, project=PROJECT, min_lines=10,
        session_factory=db.session, scope_opener=_opener,
    )
    assert len(res.gaps) == 1
    assert [s["name"] for s in res.gaps[0]["untested_symbols"]] == ["compute_secret_score"]

