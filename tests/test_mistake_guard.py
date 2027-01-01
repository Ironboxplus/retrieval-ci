"""Tests for Module 2: Proactive Mistake-Memory Guard & ReDoS-safe anti-patterns."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from app.services.code_kb.analysis_store import CodeAnalysisStore, claim_scope_notice
from app.services.code_kb.mistake_guard import detect_mistake_memories
from app.services.journal import fts as journal_fts
from app.services.playbook.schemas import PlaybookRecordRequest
from app.services.playbook.service import PlaybookService
from core.code_kb.anti_pattern import (
    match_anti_pattern_on_code,
    validate_anti_pattern,
)
from core.db.models import JournalEntry, JournalProject
from core.retrieval.reranker import (
    LocalRerankerStoppedError,
    LocalServiceLauncher,
    RerankerServiceError,
    VllmReranker,
)
from tests.catalog_sqlite import CatalogDb

OWNER = "internal-admin"
PROJECT = "/repo"
NOW = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=1)


def _unit(*vals: float) -> list[float]:
    arr = np.asarray(vals, dtype=np.float32)
    return (arr / np.linalg.norm(arr)).tolist()


class _FakePoint:
    def __init__(self, pid: int, payload: dict, vector):
        self.id = pid
        self.payload = payload
        self.vector = vector


class _FakeStore:
    def __init__(self, points: list[_FakePoint], *, collection: str, supports_sparse: bool = True):
        self.collection_name = collection
        self._points = points
        self.scroll_calls: list[dict] = []
        self.store = SimpleNamespace(
            supports_sparse=supports_sparse,
            client=self,
            _build_filter=lambda d: d,
        )

    def scroll(self, collection_name, *, scroll_filter, limit, offset, with_payload, with_vectors):
        self.scroll_calls.append({"with_vectors": with_vectors, "filter": scroll_filter})
        matched = []
        for p in self._points:
            if "path" in scroll_filter and p.payload.get("path") not in scroll_filter["path"]:
                continue
            if "entry_id" in scroll_filter and p.payload.get("entry_id") not in scroll_filter["entry_id"]:
                continue
            matched.append(p)
        return matched, None


def test_anti_pattern_validator_blocks_redos_and_skips_comment_matches():
    assert validate_anti_pattern(r"wait\s*=\s*False") == r"wait\s*=\s*False"
    with pytest.raises(ValueError, match="nested quantifiers"):
        validate_anti_pattern(r"(a+)+$")
    with pytest.raises(ValueError, match="nested quantifiers"):
        validate_anti_pattern(r"(?>(a+)+b)")
    with pytest.raises(ValueError, match="nested quantifiers"):
        validate_anti_pattern(r"((a+)+b)?+")
    with pytest.raises(ValueError, match="nested quantifiers"):
        validate_anti_pattern(r"(a?){22}a{22}")
    with pytest.raises(ValueError, match="alternation"):
        validate_anti_pattern(r"(a|a)+$")
    with pytest.raises(ValueError, match="backreferences"):
        validate_anti_pattern(r"(foo)\1")
    with pytest.raises(ValueError, match="backreferences"):
        validate_anti_pattern(r"(?>(foo)\1)")
    with pytest.raises(ValueError, match="unbounded"):
        validate_anti_pattern(r".*a.*b.*c.*d")
    with pytest.raises(ValueError, match="DOTALL"):
        validate_anti_pattern(r"(?s)foo.*bar")

    # Comment line must NOT trigger; real code lines (including `*args` and Python `//`) MUST trigger!
    comment_only = "# never pass wait=False to qdrant\nx = upsert(points, wait=True)\n"
    assert match_anti_pattern_on_code(r"wait\s*=\s*False", comment_only, language="python") is None
    bad_code = "def save(pts):\n    client.upsert('p', pts, wait=False)\n"
    hit = match_anti_pattern_on_code(r"wait\s*=\s*False", bad_code, language="python")
    assert hit is not None and hit[0] == 1 and "wait=False" in hit[1]
    floor_div_code = "n = total // 2; client.upsert('p', pts, wait=False)\n"
    assert match_anti_pattern_on_code(r"wait\s*=\s*False", floor_div_code, language="python") is not None
    star_args_code = "*args, wait=False\n"
    assert match_anti_pattern_on_code(r"wait\s*=\s*False", star_args_code, language="python") is not None


def test_deterministic_rule_match_skips_vector_fetch_and_upgrades_cooldown(tmp_path):
    db = CatalogDb(tmp_path / "mg_rule.db")
    store = CodeAnalysisStore(db.session)
    pb = PlaybookService(embed_fn=lambda texts: [_unit(1.0, 0.0, 0.0, 0.0) for _ in texts], session_factory=db.session)
    pb.record(
        PlaybookRecordRequest(
            project_slug=PROJECT,
            content="All Qdrant upserts must use wait=True",
            section="failure_mode",
            anti_pattern=r"wait\s*=\s*False",
            applies_to="core/storage/*.py",
        ),
        owner_user_id=OWNER,
    )

    code_vs = _FakeStore(
        [
            _FakePoint(1, {"path": "core/storage/q.py", "language": "python", "start_line": 10, "end_line": 14,
                           "label": "up", "project": PROJECT,
                           "code": "def up(pts):\n    client.upsert(pts, wait=False)\n"},
                       {"dense": _unit(0.0, 1.0, 0.0, 0.0)}),
            _FakePoint(2, {"path": "app/other.py", "language": "python", "start_line": 1, "end_line": 3,
                           "label": "o", "project": PROJECT,
                           "code": "wait=False\n"},
                       {"dense": _unit(0.0, 1.0, 0.0, 0.0)}),
        ],
        collection="code_chunks",
    )

    # First run: rule-only bullet must skip fetching code vectors (`with_vectors is False`)!
    res = detect_mistake_memories(
        vector_store=code_vs, store=store, owner_user_id=OWNER, project=PROJECT,
        aliases=[PROJECT], changed_paths=["core/storage/q.py", "app/other.py"],
        removed_paths=[], session_factory=db.session,
        journal_vector_store_getter=lambda: None,
        reranker_getter=lambda: pytest.fail("reranker should not run on rule-only bullet"),
        now=NOW,
    )
    assert code_vs.scroll_calls[0]["with_vectors"] is False
    assert len(res.findings) == 1
    assert res.findings[0].match_kind == "rule_match"
    assert res.findings[0].rel_path == "core/storage/q.py"
    assert res.findings[0].start_line == 11
    notice = claim_scope_notice(OWNER, PROJECT, store=store)
    assert notice is not None and "[Mistake guard — rule match]" in notice

    # Second run within 24h -> suppressed by cooldown!
    res2 = detect_mistake_memories(
        vector_store=code_vs, store=store, owner_user_id=OWNER, project=PROJECT,
        aliases=[PROJECT], changed_paths=["core/storage/q.py"], removed_paths=[],
        session_factory=db.session, journal_vector_store_getter=lambda: None,
        reranker_getter=lambda: pytest.fail("reranker should not run on cooldown"),
        now=NOW + timedelta(hours=1),
    )
    assert res2.findings == [] and res2.suppressed_cooldown == 1

    # Verify deterministic rule upgrades an earlier semantic cooldown entry (< 0.999).
    store.record_mistake_alerts(
        OWNER, PROJECT, [("core/storage/q.py", res.findings[0].source_ref, 0.92)], now=NOW
    )
    res3 = detect_mistake_memories(
        vector_store=code_vs, store=store, owner_user_id=OWNER, project=PROJECT,
        aliases=[PROJECT], changed_paths=["core/storage/q.py"], removed_paths=[],
        session_factory=db.session, journal_vector_store_getter=lambda: None,
        reranker_getter=lambda: pytest.fail("reranker should not run on rule-only bullet"),
        now=NOW + timedelta(hours=1),
    )
    assert len(res3.findings) == 1 and res3.findings[0].match_kind == "rule_match"


def test_semantic_incident_reminder_with_reranker_and_no_cold_start(tmp_path):
    db = CatalogDb(tmp_path / "mg_sem.db")
    store = CodeAnalysisStore(db.session)
    with db.session() as sess:
        journal_fts.ensure_fts(sess)
        proj = JournalProject(slug=PROJECT, owner_user_id=OWNER)
        sess.add(proj)
        sess.flush()
        entry = JournalEntry(
            entry_id="je_inc_1",
            project_id=proj.project_id,
            client="mcp",
            source_kind="memory",
            title="Qdrant batch timeout",
            summary="Never pass limit to _dense_search_params inside query_batch_points",
            body="Passing limit inflates MIN_RESCORE_POOL 36x into gRPC DEADLINE_EXCEEDED.",
            tags_json=["incident", "qdrant"],
            content_hash="abc",
            indexed_at=NOW,
            updated_at=NOW,
        )
        sess.add(entry)
        sess.flush()
        journal_fts.index_entry(
            sess,
            rowid=entry.id,
            entry_id=entry.entry_id,
            owner_user_id=OWNER,
            project_slug=PROJECT,
            source_kind="memory",
            title=entry.title,
            summary=entry.summary,
            body=entry.body,
            tags=entry.tags_json,
        )
        sess.commit()

    v = _unit(1.0, 0.0, 0.0, 0.0)
    code_vs = _FakeStore(
        [_FakePoint(1, {"path": "app/scan.py", "start_line": 1, "end_line": 5,
                        "label": "scan", "project": PROJECT,
                        "code": "params = store._dense_search_params(limit=5)\n"},
                    v)],
        collection="code_chunks",
        supports_sparse=False,
    )
    journal_vs = _FakeStore(
        [_FakePoint(99, {"entry_id": "je_inc_1", "level": 2, "heading": "Root Cause",
                         "content": "Never pass limit to _dense_search_params inside batch queries"},
                    v)],
        collection="journal_chunks",
        supports_sparse=False,
    )

    seen_calls: list[tuple[str, list[str], bool]] = []

    class _FakeReranker:
        def score_pairs(self, query, texts, *, allow_local_start=True):
            seen_calls.append((query, list(texts), allow_local_start))
            return [0.91 for _ in texts]

    res = detect_mistake_memories(
        vector_store=code_vs, store=store, owner_user_id=OWNER, project=PROJECT,
        aliases=[PROJECT], changed_paths=["app/scan.py"], removed_paths=[],
        session_factory=db.session,
        journal_vector_store_getter=lambda: journal_vs,
        reranker_getter=lambda: _FakeReranker(),
        now=NOW,
    )
    assert len(res.findings) == 1
    assert res.findings[0].match_kind == "lesson_reminder"
    assert res.findings[0].source_ref == "journal:je_inc_1"
    assert seen_calls and seen_calls[0][2] is False  # allow_local_start=False!
    # Verify query=lesson_text (not code) and texts=code_chunks!
    assert "Never pass limit" in seen_calls[0][0]
    assert "app/scan.py" in seen_calls[0][1][0]


def test_vllm_reranker_allow_local_start_false_never_starts_stopped_service():
    started = []
    launcher = LocalServiceLauncher(
        start_cmd=["false"], stop_cmd=["false"], probe_url="http://127.0.0.1:9/v1/models",
        start_wait_s=5.0, idle_stop_s=0.0,
    )
    launcher.ensure_up = lambda: started.append(True)  # type: ignore[method-assign]

    class _ConnFailClient:
        def post(self, *args, **kwargs):
            raise httpx.ConnectError("refused")

    reranker = VllmReranker(
        base_url="http://127.0.0.1:9",
        client=_ConnFailClient(),  # type: ignore[arg-type]
        online=None,
        launcher=launcher,
    )
    with pytest.raises(LocalRerankerStoppedError):
        reranker.score_pairs("lesson", ["code"], allow_local_start=False)
    assert started == []


def test_mistake_guard_preserves_line_numbers_across_merge_and_in_place_prune(tmp_path):
    from app.services.code_kb.analysis_store import KIND_MISTAKE_GUARD

    db = CatalogDb(tmp_path / "mg_lines.db")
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

    def _run(pts, changed):
        return detect_mistake_memories(
            vector_store=_FakeStore(pts, collection="code_chunks"),
            store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
            changed_paths=changed, removed_paths=[], session_factory=db.session,
            journal_vector_store_getter=lambda: None, reranker_getter=lambda: None,
            now=NOW,
        )

    p1 = _FakePoint(1, {"path": "a.py", "language": "python", "start_line": 10, "end_line": 14,
                        "label": "f1", "project": PROJECT,
                        "code": "def f1():\n    client.upsert(x, wait=False)\n"},
                    {"dense": _unit(0.0, 1.0, 0.0, 0.0)})
    p2 = _FakePoint(2, {"path": "b.py", "language": "python", "start_line": 30, "end_line": 34,
                        "label": "f2", "project": PROJECT,
                        "code": "def f2():\n    client.upsert(y, wait=False)\n"},
                    {"dense": _unit(0.0, 1.0, 0.0, 0.0)})

    # 1) First file triggers rule match at line 11.
    _run([p1], ["a.py"])
    # 2) Second file triggers rule match at line 31 BEFORE delivery -> merge preserves a.py:11!
    _run([p2], ["b.py"])
    st = store.get_state(OWNER, PROJECT, kind=KIND_MISTAKE_GUARD)
    assert st is not None and st.summary["count"] == 2
    assert "a.py:11" in (st.summary.get("text") or "")
    assert "b.py:31" in (st.summary.get("text") or "")
    assert ":0-0" not in (st.summary.get("text") or "") and ":0 " not in (st.summary.get("text") or "")
    ver_before = st.version

    # 3) Fix a.py cleanly -> prunes a.py in-place WITHOUT bumping version, keeps b.py:31!
    p1_clean = _FakePoint(1, {"path": "a.py", "language": "python", "start_line": 10, "end_line": 14,
                              "label": "f1", "project": PROJECT,
                              "code": "def f1():\n    client.upsert(x, wait=True)\n"},
                          {"dense": _unit(0.0, 1.0, 0.0, 0.0)})
    _run([p1_clean], ["a.py"])
    st2 = store.get_state(OWNER, PROJECT, kind=KIND_MISTAKE_GUARD)
    assert st2 is not None and st2.version == ver_before
    assert st2.summary["count"] == 1
    assert "a.py" not in (st2.summary.get("text") or "")
    assert "b.py:31" in (st2.summary.get("text") or "")
    assert ":0" not in (st2.summary.get("text") or "")


def test_mistake_guard_agrees_with_matcher_on_non_lf_line_separators(tmp_path):
    """Guard and matcher share `has_oversized_scan_line` so bare \\r / \\x0c / \\x1c / \\u2028
    cannot skip matching while falsely retiring a pending rule_match notice."""
    from app.services.code_kb.analysis_store import KIND_MISTAKE_GUARD

    db = CatalogDb(tmp_path / "mg_sep.db")
    store = CodeAnalysisStore(db.session)
    PlaybookService(
        embed_fn=lambda texts: [_unit(1.0, 0.0, 0.0, 0.0) for _ in texts],
        session_factory=db.session,
    ).record(
        PlaybookRecordRequest(
            project_slug=PROJECT, content="All upserts must use wait=True",
            section="failure_mode", anti_pattern=r"wait\s*=\s*False",
        ),
        owner_user_id=OWNER,
    )

    def _run(code: str):
        pts = [_FakePoint(1, {"path": "a.py", "language": "python", "start_line": 1, "end_line": 5,
                              "label": "f", "project": PROJECT, "code": code},
                          {"dense": _unit(0.0, 1.0, 0.0, 0.0)})]
        return detect_mistake_memories(
            vector_store=_FakeStore(pts, collection="code_chunks"),
            store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
            changed_paths=["a.py"], removed_paths=[], session_factory=db.session,
            journal_vector_store_getter=lambda: None, reranker_getter=lambda: None,
            now=NOW,
        )

    _run("def f():\n    client.upsert(x, wait=False)\n")
    st1 = store.get_state(OWNER, PROJECT, kind=KIND_MISTAKE_GUARD)
    assert st1 is not None and st1.version > st1.delivered_version

    # Line >500 chars broken ONLY by \x0c (no \n): matcher skips it -> guard MUST keep notice!
    _run("x = 1" + "\x0c" + "a" * 300 + "\x0c" + "client.upsert(x, wait=False)" + "b" * 250)
    st2 = store.get_state(OWNER, PROJECT, kind=KIND_MISTAKE_GUARD)
    assert st2 is not None and st2.version > st2.delivered_version
    assert not (st2.summary or {}).get("invalidated")
