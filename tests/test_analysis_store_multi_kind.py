"""Tests for multi-kind CodeScopeAnalysis delivery, overflow packing, invalidation,
and additive SQLite migrations."""
from __future__ import annotations

import threading
from datetime import datetime

from sqlalchemy import create_engine, event, text

import core.db.database as database
from core.db import models  # noqa: F401
from app.services.code_kb.analysis_store import (
    KIND_ARXIV_RADAR,
    KIND_CLONE_DRIFT,
    KIND_DOC_STALENESS,
    KIND_DUPLICATES,
    KIND_MISTAKE_GUARD,
    CodeAnalysisStore,
    claim_scope_notice,
)
from tests.catalog_sqlite import CatalogDb

OWNER = "internal-admin"
NOW = datetime(2027, 1, 1, 12, 0, 0)


def test_migration_upgrades_legacy_db_missing_new_tables_and_playbook_columns(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'legacy.db'}", connect_args={"check_same_thread": False}
    )
    database.Base.metadata.create_all(engine)
    with engine.begin() as conn:
        for table in (
            "code_file_snapshots",
            "code_clone_drift_history",
            "code_mistake_alert_history",
            "research_radar_watches",
            "research_radar_runs",
            "research_radar_hits",
            "playbook_bullets",
        ):
            conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
    monkeypatch.setattr(database, "engine", engine)
    try:
        database._apply_idempotent_migrations()
        database._apply_idempotent_migrations()  # idempotent
        with engine.connect() as conn:
            tables = {
                r[0]
                for r in conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table'")
                ).fetchall()
            }
            pb_cols = {
                r[1] for r in conn.execute(text("PRAGMA table_info(playbook_bullets)")).fetchall()
            }
        assert {
            "code_file_snapshots",
            "code_clone_drift_history",
            "code_mistake_alert_history",
            "research_radar_watches",
            "research_radar_runs",
            "research_radar_hits",
            "playbook_bullets",
        } <= tables
        assert {"anti_pattern", "applies_to"} <= pb_cols

        # Also verify ALTER TABLE path on a pre-existing playbook_bullets table missing those columns.
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE playbook_bullets DROP COLUMN anti_pattern"))
            conn.execute(text("ALTER TABLE playbook_bullets DROP COLUMN applies_to"))
        database._apply_idempotent_migrations()
        with engine.connect() as conn:
            pb_cols_after = {
                r[1] for r in conn.execute(text("PRAGMA table_info(playbook_bullets)")).fetchall()
            }
        assert {"anti_pattern", "applies_to"} <= pb_cols_after
    finally:
        engine.dispose()


def test_multi_kind_packing_preserves_overflow_for_next_claim_and_keeps_1_select_fast_path(tmp_path):
    db = CatalogDb(tmp_path / "notice.db")
    store = CodeAnalysisStore(db.session)

    # Publish 3 kinds whose combined length exceeds budget=120 chars.
    store.publish_kind_summaries(
        OWNER,
        "/repo",
        {
            KIND_DUPLICATES: {"text": "D" * 70},
            KIND_MISTAKE_GUARD: {"text": "M" * 60},
            KIND_CLONE_DRIFT: {"text": "C" * 50},
        },
        now=NOW,
    )

    # Priority order: mistake_guard (60) + "\n\n" (2) + clone_drift (50) = 112 <= 120.
    # duplicates (70) overflows and MUST remain undelivered!
    first = store.claim_all_undelivered(OWNER, "/repo", max_chars=120)
    assert first == ("M" * 60) + "\n\n" + ("C" * 50)

    # Next claim receives the overflow kind verbatim!
    second = store.claim_all_undelivered(OWNER, "/repo", max_chars=120)
    assert second == "D" * 70

    # Once all delivered, fast path costs EXACTLY 1 indexed SELECT and 0 writes.
    statements: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(db.engine, "before_cursor_execute", record)
    try:
        assert claim_scope_notice(OWNER, "/repo", store=store) is None
    finally:
        event.remove(db.engine, "before_cursor_execute", record)
    assert len(statements) == 1
    assert statements[0].lstrip().upper().startswith("SELECT")


def test_oversized_single_item_still_delivers_and_does_not_starve_queue(tmp_path):
    db = CatalogDb(tmp_path / "oversized.db")
    store = CodeAnalysisStore(db.session)
    store.publish_kind_summaries(
        OWNER,
        "/repo",
        {
            KIND_MISTAKE_GUARD: {"text": "X" * 500},
            KIND_DOC_STALENESS: {"text": "doc stale"},
        },
        now=NOW,
    )
    first = store.claim_all_undelivered(OWNER, "/repo", max_chars=100)
    assert first is not None and len(first) <= 100 and first.endswith("...")
    second = store.claim_all_undelivered(OWNER, "/repo", max_chars=100)
    assert second == "doc stale"
    assert store.claim_all_undelivered(OWNER, "/repo", max_chars=100) is None


def test_concurrent_claims_with_overflow_deliver_each_kind_exactly_once(tmp_path):
    db = CatalogDb(tmp_path / "concurrent.db")
    store = CodeAnalysisStore(db.session)
    store.publish_kind_summaries(
        OWNER,
        "/repo",
        {
            KIND_MISTAKE_GUARD: {"text": "M" * 60},
            KIND_ARXIV_RADAR: {"text": "R" * 60},
        },
        now=NOW,
    )
    workers = 12
    barrier = threading.Barrier(workers)
    got: list[str] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        msg = store.claim_all_undelivered(OWNER, "/repo", max_chars=80)
        if msg is not None:
            with lock:
                got.append(msg)

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)

    assert sorted(got) == sorted(["M" * 60, "R" * 60])


def test_invalidate_undelivered_and_clear_wipes_all_scope_tables(tmp_path):
    db = CatalogDb(tmp_path / "clear.db")
    store = CodeAnalysisStore(db.session)
    store.publish_kind_summaries(
        OWNER, "/repo", {KIND_CLONE_DRIFT: {"text": "drift", "pairs": []}}, now=NOW
    )
    store.record_clone_drift_alerts(OWNER, "/repo", [("a.py", "b.py", "h1")], now=NOW)
    assert store.invalidate_undelivered(OWNER, "/repo", KIND_CLONE_DRIFT, reason="sibling_updated") is True
    assert claim_scope_notice(OWNER, "/repo", store=store) is None
    alerts = store.list_alerts(OWNER, "/repo")
    assert len(alerts) == 1 and alerts[0]["invalidated"] is True and alerts[0]["pending"] is False

    store.clear(OWNER, "/repo")
    assert store.list_alerts(OWNER, "/repo") == []
    assert store.clone_drift_cooldowns(OWNER, "/repo", [("a.py", "b.py")]) == {}


def test_windows_case_variant_dedup_under_autoflush_false_and_legacy_duplicates(tmp_path):
    from contextlib import contextmanager
    from sqlalchemy.orm import sessionmaker
    from core.db.models import CodeCloneDriftHistory, CodeFileSnapshot, CodeMistakeAlertHistory

    db = CatalogDb(tmp_path / "dedup_autoflush.db")
    SessionNoFlush = sessionmaker(bind=db.engine, autoflush=False, expire_on_commit=False)

    @contextmanager
    def _no_autoflush_session():
        s = SessionNoFlush()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    store = CodeAnalysisStore(_no_autoflush_session)
    # 1) Same-batch case variants under autoflush=False must insert only 1 row.
    store.record_clone_drift_alerts(
        OWNER, "E:/repo",
        [("src/A.py", "src/B.py", "h1"), ("src/a.py", "src/b.py", "h2")],
        now=NOW, case_sensitive=False,
    )
    with _no_autoflush_session() as s:
        assert s.query(CodeCloneDriftHistory).count() == 1

    # 2) Pre-existing legacy duplicate rows must deduplicate WITHOUT SQLAlchemy UNIQUE collision!
    with _no_autoflush_session() as s:
        s.add(CodeCloneDriftHistory(
            owner_user_id=OWNER, project="E:/repo",
            edited_path="SRC/A.py", sibling_path="SRC/B.py",
            sibling_hash="old", last_alerted_at=NOW,
        ))
        s.add_all([
            CodeMistakeAlertHistory(
                owner_user_id=OWNER, project="E:/repo",
                rel_path="Src/X.py", source_ref="playbook:1",
                last_score=1.0, last_alerted_at=NOW,
            ),
            CodeMistakeAlertHistory(
                owner_user_id=OWNER, project="E:/repo",
                rel_path="src/x.py", source_ref="playbook:1",
                last_score=1.0, last_alerted_at=NOW,
            ),
            CodeFileSnapshot(
                owner_user_id=OWNER, project="E:/repo",
                rel_path="Src/S.py", symbols_json=["foo"], updated_at=NOW,
            ),
            CodeFileSnapshot(
                owner_user_id=OWNER, project="E:/repo",
                rel_path="src/s.py", symbols_json=["bar"], updated_at=NOW,
            ),
        ])

    store.record_clone_drift_alerts(
        OWNER, "E:/repo", [("src/a.py", "src/b.py", "h3")],
        now=NOW, case_sensitive=False,
    )
    store.record_mistake_alerts(
        OWNER, "E:/repo", [("src/x.py", "playbook:1", 1.0)],
        now=NOW, case_sensitive=False,
    )
    store.apply_doc_staleness_run(
        OWNER, "E:/repo", updated_snapshots={"src/s.py": ["baz"]},
        removed_paths=(), watermark=NOW, summary=None, now=NOW, case_sensitive=False,
    )
    with _no_autoflush_session() as s:
        assert s.query(CodeCloneDriftHistory).count() == 1
        assert s.query(CodeMistakeAlertHistory).count() == 1
        assert s.query(CodeFileSnapshot).count() == 1

    # 3) Same-batch Windows case-variant remove + update under autoflush=False must keep the new snapshot!
    store.apply_doc_staleness_run(
        OWNER, "E:/repo",
        updated_snapshots={"src/S.py": ["new_sym"]},
        removed_paths=("src/s.py",),
        watermark=NOW, summary=None, now=NOW, case_sensitive=False,
    )
    with _no_autoflush_session() as s:
        snaps = [(r.rel_path, list(r.symbols_json or [])) for r in s.query(CodeFileSnapshot).all()]
        assert snaps == [("src/S.py", ["new_sym"])]
