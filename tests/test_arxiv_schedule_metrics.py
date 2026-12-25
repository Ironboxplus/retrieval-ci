"""Regression tests for arXiv schedule metrics performance, caching, and volume watermark sync.

Covers the two production bugs found on 2026-12-23:
1. `arxiv_delta_metrics()` ran `WHERE paper_id LIKE 'arxiv-%' AND withdrawn = 1` with no
   index on `papers.withdrawn` (20.8 s full table scan of the 52 GB SQLite DB) and bypassed
   the shared `StaleWhileRevalidateCache`.
2. Volume-receiving hosts imported bundles into `arxiv_cs.sqlite3` and recorded
   `volume_heartbeats`, leaving `harvest_state.oai_from` stuck at the pre-migration date
   (2026-11-02) while imported papers and heartbeats had reached 2026-12-22.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, text

from app.services.pipeline import arxiv_schedule, arxiv_stages
from app.services.pipeline.store import TaskStore
from core.cache import TOTAL_COUNT_TTL_SECONDS, stats_cache
from core.db import database
from core.db.models import Document as DBDocument, Paper as DBPaper, SourceType
from pipeline.paper_crawler.arxiv_batches import VOLUME_SCHEMA, record_heartbeat_consumed
from pipeline.paper_crawler.arxiv_corpus import DELTA_KEY, paper_id_for
from pipeline.paper_crawler.arxiv_html import ArxivRawRecord, HarvestStore
from tests.sqlite_task_db import make_session_factory


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _settle_cache_refresh() -> None:
    for thread in threading.enumerate():
        if thread.name == "stats-cache-refresh":
            thread.join(10)


def _raw(arxiv_id: str, *, datestamp: str = "2026-04-03", date: str = "2026-04-02T00:00:00+00:00") -> ArxivRawRecord:
    return ArxivRawRecord(
        arxiv_id=arxiv_id,
        datestamp=datestamp,
        categories="cs.LG",
        title=f"title {arxiv_id}",
        authors="A B",
        abstract="abstract",
        comments=None,
        license=None,
        latest_version="v1",
        latest_version_date=date,
        first_version_date="2026-04-01T00:00:00+00:00",
        latest_size="10kb",
        content_version="v1",
        content_version_date=date,
        withdrawn=False,
    )


def _seed_paper(db, paper_id: str, *, withdrawn: bool = False) -> None:
    doc = DBDocument(title=paper_id, source="s", source_type=SourceType.paper)
    db.add(doc)
    db.flush()
    db.add(DBPaper(paper_id=paper_id, doc_id=doc.id, title=f"sql {paper_id}", withdrawn=withdrawn))


def test_metrics_queries_use_covering_indexes_and_count_2027_and_withdrawn(tmp_path, monkeypatch):
    import core.db

    db_file = tmp_path / "app.db"
    factory = make_session_factory(db_file)
    with factory() as db:
        _seed_paper(db, paper_id_for("2601.00001"), withdrawn=False)
        _seed_paper(db, paper_id_for("2701.00001"), withdrawn=True)
        _seed_paper(db, paper_id_for("2512.00001"), withdrawn=True)
        _seed_paper(db, paper_id_for("cs/0101001"), withdrawn=True)
        _seed_paper(db, "iclr-2025-1", withdrawn=True)
        _seed_paper(db, "arxiv.not-prefix", withdrawn=True)

    captured: list[tuple[str, object]] = []
    engine = factory.kw["bind"] if hasattr(factory, "kw") else None
    if engine is None:
        with factory() as db:
            engine = db.get_bind()

    def _on_execute(conn, cursor, statement, parameters, context, executemany):
        if "papers" in statement and not statement.lstrip().upper().startswith("EXPLAIN"):
            captured.append((statement, parameters))

    event.listen(engine, "before_cursor_execute", _on_execute)
    try:
        monkeypatch.setenv("ARXIV_HARVEST_ROOT", str(tmp_path / "empty-harvest"))
        monkeypatch.setattr(core.db, "get_db_session", factory)
        metrics = {m.name: m for m in arxiv_schedule.arxiv_delta_metrics()}
    finally:
        event.remove(engine, "before_cursor_execute", _on_execute)

    raw_conn = sqlite3.connect(db_file)
    try:
        plans = []
        for stmt, params in captured:
            rows = raw_conn.execute(f"EXPLAIN QUERY PLAN {stmt}", params or ()).fetchall()
            details = [r[3] for r in rows]
            plans.append((stmt, details))
            assert all("USING COVERING INDEX" in d for d in details), f"non-covering plan: {stmt} -> {details}"
            assert all(not d.startswith("SCAN papers") for d in details), f"full scan plan: {stmt} -> {details}"
        assert any("ix_papers_withdrawn_paper_id" in d for _, details in plans for d in details), plans
    finally:
        raw_conn.close()

    assert metrics["语料"].value == 2
    assert metrics["撤稿"].value == 3
    assert len(captured) == 2


def test_idempotent_migration_adds_withdrawn_partial_index_to_existing_db(tmp_path, monkeypatch):
    db_file = tmp_path / "legacy.db"
    factory = make_session_factory(db_file)
    with factory() as db:
        eng = db.get_bind()
    with eng.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_papers_withdrawn_paper_id"))

    migrated_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    try:
        monkeypatch.setattr(database, "engine", migrated_engine)
        database._apply_idempotent_migrations()
        database._apply_idempotent_migrations()  # idempotent on repeat run
        with migrated_engine.connect() as conn:
            row = conn.execute(text(
                "SELECT sql FROM sqlite_master WHERE type='index' AND name='ix_papers_withdrawn_paper_id'"
            )).fetchone()
        assert row is not None and "WHERE withdrawn = 1" in row[0]
    finally:
        migrated_engine.dispose()


def test_arxiv_delta_metrics_uses_stale_while_revalidate_cache(tmp_path, monkeypatch):
    import core.db

    clock = _Clock()
    monkeypatch.setattr(stats_cache, "_clock", clock)
    factory = make_session_factory(tmp_path / "cache.db")
    with factory() as db:
        _seed_paper(db, paper_id_for("2601.00001"))

    monkeypatch.setenv("ARXIV_HARVEST_ROOT", str(tmp_path / "harvest"))
    monkeypatch.setattr(core.db, "get_db_session", factory)

    first = {m.name: m.value for m in arxiv_schedule.arxiv_delta_metrics()}
    assert first["语料"] == 1

    with factory() as db:
        _seed_paper(db, paper_id_for("2601.00002"))

    # Inside TTL: cached value returned without re-querying SQLite.
    inside_ttl = {m.name: m.value for m in arxiv_schedule.arxiv_delta_metrics()}
    assert inside_ttl["语料"] == 1

    # Past TTL: stale value answered immediately, background refresh updates cache.
    clock.advance(TOTAL_COUNT_TTL_SECONDS + 1)
    stale = {m.name: m.value for m in arxiv_schedule.arxiv_delta_metrics()}
    assert stale["语料"] == 1
    _settle_cache_refresh()
    refreshed = {m.name: m.value for m in arxiv_schedule.arxiv_delta_metrics()}
    assert refreshed["语料"] == 2


def test_watermark_uses_imported_volume_rows_when_local_oai_from_is_stale(tmp_path, monkeypatch):
    import core.db

    factory = make_session_factory(tmp_path / "vol.db")
    harvest_dir = tmp_path / "harvest"
    store = HarvestStore(harvest_dir / "arxiv_cs.sqlite3")
    store.db.executescript(VOLUME_SCHEMA)
    store.set_state("oai_from", "2026-11-02")  # stale pre-cfscan local watermark
    store.upsert([_raw("2612.00001", datestamp="2026-12-22", date="2026-12-21T18:59:59+00:00")])
    store.mark("2612.00001", "ok", html_version="v1")
    record_heartbeat_consumed(store.db, "local-20261222T170022", "2026-12-22T17:14:38+00:00")
    store.close()

    monkeypatch.setenv("ARXIV_HARVEST_ROOT", str(harvest_dir))
    monkeypatch.setattr(core.db, "get_db_session", factory)

    metrics = {m.name: m.value for m in arxiv_schedule.arxiv_delta_metrics()}
    assert metrics["OAI 水位"] == "2026-12-22"
    assert metrics["待下载"] == 0

    # A newer harvest_state.oai_from (e.g. quiet weekend heartbeat with no new papers) still wins.
    store = HarvestStore(harvest_dir / "arxiv_cs.sqlite3")
    store.set_state("oai_from", "2026-12-24")
    store.close()
    stats_cache.clear()
    metrics2 = {m.name: m.value for m in arxiv_schedule.arxiv_delta_metrics()}
    assert metrics2["OAI 水位"] == "2026-12-24"


def test_volume_download_stage_advances_harvest_oai_from_from_heartbeat(tmp_path):
    factory = make_session_factory(tmp_path / "stage.db")
    task_store = TaskStore(factory)
    harvest_dir = tmp_path / "harvest"
    store = HarvestStore(harvest_dir / "arxiv_cs.sqlite3")
    store.set_state("oai_from", "2026-11-02")
    store.close()

    heartbeat = {
        "run_id": "local-20261223T170010",
        "started_at": "2026-12-23T17:00:10+00:00",
        "finished_at": "2026-12-23T17:12:00+00:00",
        "bundles": [],
        "oai_from": "2026-12-23",
    }

    class _LocalVolumeReader:
        def read_bytes(self, path: str, *, limit: int = 0) -> bytes:
            assert path.endswith("/heartbeat.json")
            return json.dumps(heartbeat).encode("utf-8")

        def list_files(self, path: str) -> dict[str, int]:
            return {}

    ctx = arxiv_stages.ArxivStageContext(
        venue="arXiv",
        year=DELTA_KEY,
        store=task_store,
        task_id=task_store.create_task(task_type="ingest_pipeline"),
        project_root=Path(__file__).resolve().parents[1],
        corpus_root=tmp_path / "corpus",
        harvest_root=harvest_dir,
        options={"source": "volume", "volume": "/cfs-arxiv", "receive_deadline_hours": 0.001},
    )
    spec = arxiv_stages.make_arxiv_delta_download_stage(
        ctx, session_factory=factory, reader=_LocalVolumeReader()
    )
    spec.run(ctx, lambda msg, level="info": None)

    check = HarvestStore(harvest_dir / "arxiv_cs.sqlite3")
    try:
        assert check.get_state("oai_from") == "2026-12-23"
        assert check.get_state("oai_done") == "2026-12-23T17:12:00+00:00"
    finally:
        check.close()
