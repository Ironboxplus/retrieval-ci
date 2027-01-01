"""Tests for Module 3: Doc–Code Staleness Radar (incremental + on-demand)."""
from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

from app.services.code_kb.analysis_store import (
    KIND_DOC_STALENESS,
    CodeAnalysisStore,
    claim_scope_notice,
)
from app.services.code_kb.doc_staleness import (
    detect_doc_staleness,
    has_non_conversation_docs,
    scan_doc_staleness,
)
from app.services.journal import fts as journal_fts
from core.db.models import JournalChunk, JournalEntry, JournalProject
from tests.catalog_sqlite import CatalogDb

OWNER = "internal-admin"
PROJECT = "/repo"
NOW = datetime(2027, 1, 1, 12, 0, 0)


class _FakePoint:
    def __init__(self, pid: int, payload: dict):
        self.id = pid
        self.payload = payload
        self.vector = None


class _FakeCodeStore:
    def __init__(self, points: list[_FakePoint]):
        self.collection_name = "code_chunks"
        self.points = points
        self.store = SimpleNamespace(
            supports_sparse=True,
            client=self,
            _build_filter=lambda d: d,
        )

    def scroll(self, collection_name, *, scroll_filter, limit, offset, with_payload, with_vectors):
        paths = set(scroll_filter.get("path") or ())
        matched = [p for p in self.points if not paths or p.payload.get("path") in paths]
        return matched, None


def _add_doc(db: CatalogDb, title: str, body: str, *, heading: str = "Architecture", entry_id: str | None = None):
    eid = entry_id or f"je_{abs(hash((title, body))) % 10**9}"
    with db.session() as sess:
        journal_fts.ensure_fts(sess)
        proj = sess.query(JournalProject).filter_by(slug=PROJECT, owner_user_id=OWNER).one_or_none()
        if proj is None:
            proj = JournalProject(slug=PROJECT, owner_user_id=OWNER)
            sess.add(proj)
            sess.flush()
        entry = JournalEntry(
            entry_id=eid,
            project_id=proj.project_id,
            client="mcp",
            source_kind="doc",
            title=title,
            summary=title,
            body=body,
            tags_json=[],
            content_hash=f"h_{eid}",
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
            source_kind="doc",
            title=title,
            summary=title,
            body=body,
            tags=[],
        )
        sess.add(JournalChunk(
            chunk_id=f"{eid}_c0", entry_id=eid, project_id=proj.project_id,
            chunk_index=0, level=1, heading=title, content=title,
        ))
        sess.add(JournalChunk(
            chunk_id=f"{eid}_c1", entry_id=eid, project_id=proj.project_id,
            chunk_index=1, level=2, heading=heading, content=body,
        ))
        sess.commit()
    return eid


def test_no_docs_guard_ignores_conversations_and_journal_archive(tmp_path):
    db = CatalogDb(tmp_path / "ds_nodocs.db")
    _add_doc(db, ".conversations/claude/2027-01-01/1.md", "mentions `old_func`")
    _add_doc(db, "journal.md", "historical mention of `old_func`")
    assert has_non_conversation_docs(db.session, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT]) is False

    _add_doc(db, "overview.md", "Current architecture uses `compute_fusion_score`.")
    assert has_non_conversation_docs(db.session, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT]) is True


def test_incremental_doc_staleness_catches_removed_symbol_and_suppresses_same_commit_move(tmp_path):
    db = CatalogDb(tmp_path / "ds_inc.db")
    store = CodeAnalysisStore(db.session)
    _add_doc(
        db, "overview.md",
        "Scoring is handled by `compute_fusion_score` and `moved_helper_fn`.",
        heading="Scoring",
    )
    _add_doc(
        db, "journal.md",
        "2026-10-01: old `compute_fusion_score` was added.",
        heading="History",
    )

    # Seed initial catalog + baseline snapshot (t0)
    t0 = NOW
    db.add_files(PROJECT, ["app/scoring.py", "app/helpers.py"], owner=OWNER, changed_at=t0)
    vs = _FakeCodeStore([
        _FakePoint(1, {"path": "app/scoring.py", "language": "python", "start_line": 1, "end_line": 6,
                       "label": "compute_fusion_score", "project": PROJECT,
                       "code": "def compute_fusion_score(x):\n    return x\n\ndef moved_helper_fn(y):\n    return y\n"}),
        _FakePoint(2, {"path": "app/helpers.py", "language": "python", "start_line": 1, "end_line": 3,
                       "label": "noop", "project": PROJECT,
                       "code": "def noop_fn():\n    return 0\n"}),
    ])
    res0 = detect_doc_staleness(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        session_factory=db.session, now=t0,
    )
    assert res0.findings == []  # baseline pass emits 0 alerts

    # t1: remove `compute_fusion_score` AND move `moved_helper_fn` to app/helpers.py
    t1 = NOW + timedelta(minutes=5)
    db.add_files(PROJECT, ["app/scoring.py", "app/helpers.py"], owner=OWNER, changed_at=t1)
    vs.points = [
        _FakePoint(1, {"path": "app/scoring.py", "language": "python", "start_line": 1, "end_line": 3,
                       "label": "new_rank", "project": PROJECT,
                       "code": "def new_rank_score(x):\n    return x\n"}),
        _FakePoint(2, {"path": "app/helpers.py", "language": "python", "start_line": 1, "end_line": 5,
                       "label": "moved_helper_fn", "project": PROJECT,
                       "code": "def moved_helper_fn(y):\n    return y\n"}),
    ]
    res1 = detect_doc_staleness(
        vector_store=vs, store=store, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
        session_factory=db.session, now=t1,
    )
    assert len(res1.findings) == 1
    f = res1.findings[0]
    assert f.doc_title == "overview.md"
    assert f.missing_refs == ("compute_fusion_score",)  # moved_helper_fn suppressed, journal.md excluded!
    notice = claim_scope_notice(OWNER, PROJECT, store=store)
    assert notice is not None and "[Doc staleness]" in notice and "compute_fusion_score" in notice


def test_on_demand_scan_doc_staleness_checks_catalog_paths_and_ignores_fences_and_live_docs(tmp_path):
    db = CatalogDb(tmp_path / "ds_ondemand.db")
    db.add_files(PROJECT, ["app/live.py", "app/gone.py"], owner=OWNER, changed_at=NOW)
    db.mark_deleted(PROJECT, ["app/gone.py"], owner=OWNER, deleted_at=NOW + timedelta(minutes=1))

    _add_doc(
        db,
        "overview.md",
        (
            "See `app/live.py`, `overview.md`, `app/gone.py:12-20`, and `app/never_existed.py`.\n"
            "Ignore external `/etc/hosts`, `../sibling.py`, and fenced examples:\n"
            "```python\n"
            "# `app/fenced_fake.py`\n"
            "```\n"
        ),
    )

    res = scan_doc_staleness(
        owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT], session_factory=db.session,
    )
    by_conf = {f.confidence: f.missing_refs for f in res.findings}
    assert by_conf["confirmed_deleted"] == ("app/gone.py",)
    assert by_conf["missing_from_index"] == ("app/never_existed.py",)
    # Live code, live docs, external paths, and fenced code blocks MUST NOT be flagged.
    all_flagged = {r for f in res.findings for r in f.missing_refs}
    assert "app/live.py" not in all_flagged
    assert "app/fenced_fake.py" not in all_flagged
    assert "overview.md" not in all_flagged
