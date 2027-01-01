"""Red tests from the pre-release audit of Module 2 (Mistake-Memory Guard).

1. A rule hit suppressed by the 24 h cooldown must not retire the still-undelivered
   notice of the same hit: the file still contains the anti-pattern.
2. The ReDoS validator must reject patterns whose backtracking is polynomial-catastrophic
   on the scanned chunk size (three adjacent overlapping unbounded quantifiers).
"""
from __future__ import annotations

import time
from datetime import timedelta

import pytest

from app.services.code_kb.analysis_store import KIND_MISTAKE_GUARD, CodeAnalysisStore
from app.services.code_kb.mistake_guard import detect_mistake_memories
from app.services.playbook.schemas import PlaybookRecordRequest
from app.services.playbook.service import PlaybookService
from core.code_kb.anti_pattern import validate_anti_pattern
from tests.catalog_sqlite import CatalogDb
from tests.test_mistake_guard import NOW, OWNER, PROJECT, _FakePoint, _FakeStore, _unit


def _code_store(code: str) -> _FakeStore:
    return _FakeStore(
        [_FakePoint(1, {"path": "core/storage/q.py", "language": "python", "start_line": 1,
                        "end_line": 5, "label": "up", "project": PROJECT, "code": code},
                    {"dense": _unit(0.0, 1.0, 0.0, 0.0)})],
        collection="code_chunks",
    )


def test_cooldown_suppressed_rule_hit_keeps_pending_notice(tmp_path):
    db = CatalogDb(tmp_path / "mg_cooldown.db")
    store = CodeAnalysisStore(db.session)
    PlaybookService(
        embed_fn=lambda texts: [_unit(1.0, 0.0, 0.0, 0.0) for _ in texts],
        session_factory=db.session,
    ).record(
        PlaybookRecordRequest(
            project_slug=PROJECT, content="All Qdrant upserts must use wait=True",
            section="failure_mode", anti_pattern=r"wait\s*=\s*False",
        ),
        owner_user_id=OWNER,
    )
    kwargs = dict(
        store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        changed_paths=["core/storage/q.py"], removed_paths=[], session_factory=db.session,
        journal_vector_store_getter=lambda: None, reranker_getter=lambda: None,
    )
    first = detect_mistake_memories(
        vector_store=_code_store("def up(p):\n    client.upsert(p, wait=False)\n"),
        now=NOW, **kwargs)
    assert len(first.findings) == 1
    pending = store.get_state(OWNER, PROJECT, kind=KIND_MISTAKE_GUARD)
    assert pending is not None and pending.version > pending.delivered_version

    # Second edit of the same file 1 h later, unrelated line; the bad call is still there.
    second = detect_mistake_memories(
        vector_store=_code_store("def up(p):\n    # retry\n    client.upsert(p, wait=False)\n"),
        now=NOW + timedelta(hours=1), **kwargs)
    assert second.suppressed_cooldown == 1
    state = store.get_state(OWNER, PROJECT, kind=KIND_MISTAKE_GUARD)
    assert state.version > state.delivered_version, (
        "the undelivered rule-match notice was retired although the file still matches")
    assert not (state.summary or {}).get("invalidated")


@pytest.mark.parametrize("pattern", [
    r".*.*.*x",
    r"\w*\w*\w*!",
    # Cross-ASCII Unicode case-folding bypasses (Opus R3 P0 + Neon R2 P0)
    "(?i)k*\u212ak*\u212ak*!",
    "(?i)s*\u017fs*\u017fs*!",
    "(?i)i*\u0131i*\u0131i*!",
    "(?i)i*\u0130i*\u0130i*!",
    "(?i:k*\u212ak*\u212ak*)!",
    r"(?i:\u212a)+k+(?i:\u212a)+k{1,50}(?i:\u212a){1,50}k{1,50}!",
    # Wrapper / lookaround / scoped-flag / Unicode \s & U+0345 bypasses (Neon R2/R3 + Opus R4)
    r"(?:a+a+a+b){1}",
    "(?:" + "(?:a|aa)" * 22 + "b){1}",
    "(?=" + "(?:a|aa)" * 22 + "b)",
    r"(?a)(?u:\d)+[^\x00-\x7f]+(?u:\d)+[^\x00-\x7f]{1,50}(?u:\d){1,50}[^\x00-\x7f]{1,50}!",
    r"\s*\x1c*!",
    "(?i)\\w*\u0345*!",
    "(?i)\u0345+\u03b9+\u0345+\u03b9+\u0345+\u03b9+!",
    "(?i)\u03b9+\\W+\u03b9+\\W+\u03b9+\\W+!",
])
def test_validator_rejects_polynomial_backtracking(pattern):
    with pytest.raises(ValueError):
        validate_anti_pattern(pattern)


@pytest.mark.parametrize("pattern", [
    r"wait\s*=\s*False",
    r"upsert\([^)]*wait\s*=\s*False",
    r"(?:timeout\s*=\s*None|verify\s*=\s*False)",
    r"(?:async\s+)?def\s+\w+",
    r"(?:def\s+foo|class\s+Bar)\s*\(",
    r"a*(?:ab|c)a*",
])
def test_validator_accepts_linear_real_code_rules(pattern):
    assert validate_anti_pattern(pattern) == pattern


def test_accepted_pattern_scans_a_chunk_quickly():
    import re
    code = "\n".join(["a" * 499] * 16)
    accepted = []
    for pattern in (r".*.*x", r"\s*.*\s*x"):
        try:
            accepted.append(validate_anti_pattern(pattern))
        except ValueError:
            pass
    for pattern in accepted:
        t = time.perf_counter()
        re.search(pattern, code)
        assert time.perf_counter() - t < 0.25, f"{pattern!r} took too long on one 8 KB chunk"
