"""TDD for the seven 2027-01-01 latency optimizations (no Qdrant needed in this module).

Everything here runs against real infrastructure: real SQLite files with the production
schema and ``core.db.database._apply_idempotent_migrations``, real ``EXPLAIN QUERY PLAN``,
real cross-connection writes, real ``ThreadingHTTPServer`` / uvicorn backends reached over
real httpx. The Qdrant-backed parts (radar exact scoring, in-paper routing on a real
engine, ``min_rescore_pool`` reaching Qdrant) are in
``tests/test_latency_optimizations_real_qdrant.py``.

SQLite facts these tests encode were measured on this host (SQLite 3.50.4, 2027-01-01):

* FK ``ON DELETE CASCADE`` fires the child table's ``AFTER DELETE`` trigger even with
  ``recursive_triggers=OFF``; ``ON CONFLICT DO UPDATE`` and ``INSERT OR IGNORE`` fire no
  insert trigger for the conflicting row.
* ``INSERT OR REPLACE`` over an existing key deletes the old row WITHOUT firing delete
  triggers unless ``PRAGMA recursive_triggers=ON`` on that connection: an
  insert/delete trigger counter drifts +1 per replaced row (papers and documents both).
* ``PRAGMA data_version`` is a per-connection counter: a connection opened after a commit
  reports the same value another connection reported before it, so it cannot key a
  cache shared across pooled connections, and it never moves for the connection's own
  commits.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

from core.db import database
from core.db.models import Chunk, Document, Paper, SourceType
from tests.sqlite_task_db import make_session_factory

COUNTED_TABLES = ("chunks", "papers", "documents")


# =============================================================================================
# Opt #1 - table_row_counts maintained by triggers; /api/stats and dashboard overview read it
# =============================================================================================

def _add_paper(factory, paper_id: str, n_chunks: int = 3) -> int:
    with factory() as db:
        doc = Document(title=paper_id, source="s", source_type=SourceType.paper)
        db.add(doc)
        db.flush()
        db.add(Paper(paper_id=paper_id, doc_id=doc.id, title=paper_id, venue="ICLR", year=2025))
        for index in range(n_chunks):
            db.add(Chunk(doc_id=doc.id, content=f"{paper_id} chunk {index}", level=2,
                         chunk_index=index))
        return doc.id


def _real_counts(path) -> dict[str, int]:
    con = sqlite3.connect(path)
    try:
        return {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in COUNTED_TABLES}
    finally:
        con.close()


def _maintained_counts(path) -> dict[str, int]:
    con = sqlite3.connect(path)
    try:
        exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='table_row_counts'").fetchone()
        assert exists, "the migration did not create table_row_counts"
        rows = con.execute(
            "SELECT table_name, row_count FROM table_row_counts WHERE table_name IN (?, ?, ?)",
            COUNTED_TABLES).fetchall()
        return dict(rows)
    finally:
        con.close()


def _count_triggers(path) -> dict[str, int]:
    con = sqlite3.connect(path)
    try:
        return {t: con.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND tbl_name=?", (t,),
        ).fetchone()[0] for t in COUNTED_TABLES}
    finally:
        con.close()


def _drop_count_triggers(path) -> None:
    con = sqlite3.connect(path, isolation_level=None)
    try:
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name IN (?, ?, ?)",
            COUNTED_TABLES)]
        for name in names:
            con.execute(f'DROP TRIGGER "{name}"')
    finally:
        con.close()


def _raw_writer(path) -> sqlite3.Connection:
    """A second writer on the same file, configured like a plain script would be
    (foreign keys on, nothing else): what another process on the host would do."""
    con = sqlite3.connect(path, isolation_level=None, timeout=30)
    con.execute("PRAGMA foreign_keys=ON")
    return con


@pytest.fixture()
def counted_db(tmp_path, monkeypatch):
    """A real SQLite file with rows written BEFORE the migration ran (the production case:
    31.5M chunks already present), then migrated."""
    path = tmp_path / "counts.db"
    factory = make_session_factory(path)
    _add_paper(factory, "iclr-2025-1", n_chunks=4)
    _add_paper(factory, "arxiv-2612.00001", n_chunks=2)
    monkeypatch.setattr(database, "engine", factory.engine)
    database._apply_idempotent_migrations()
    return path, factory


def test_migration_creates_and_seeds_row_counts_from_existing_rows(counted_db):
    path, _factory = counted_db

    assert _maintained_counts(path) == _real_counts(path) == {
        "chunks": 6, "papers": 2, "documents": 2}
    assert all(n >= 2 for n in _count_triggers(path).values()), _count_triggers(path)

    database._apply_idempotent_migrations()  # a second start re-seeds nothing and drifts nothing
    assert _maintained_counts(path) == _real_counts(path)


def test_row_counts_stay_exact_through_every_write_path(counted_db):
    path, factory = counted_db

    def check(step: str) -> None:
        assert _maintained_counts(path) == _real_counts(path), step

    # ORM inserts (the ingest path).
    doc_id = _add_paper(factory, "iclr-2025-2", n_chunks=5)
    check("orm insert")

    # ORM delete through the relationship cascade (SQLAlchemy deletes the chunks itself;
    # Document.paper has no delete cascade, so the paper row goes first).
    with factory() as db:
        doc = db.get(Document, doc_id)
        db.delete(db.query(Paper).filter_by(doc_id=doc_id).one())
        db.flush()
        db.delete(doc)
    check("orm relationship cascade delete")

    # FK ON DELETE CASCADE inside SQLite (raw delete of the parent document).
    victim = _add_paper(factory, "iclr-2025-3", n_chunks=3)
    writer = _raw_writer(path)
    try:
        writer.execute("DELETE FROM documents WHERE id = ?", (victim,))
        check("fk cascade delete")

        # Raw per-row writes like core/indexing/paper_chunk_reconcile.apply_document_plan.
        writer.executemany(
            "INSERT INTO chunks (doc_id, content, level, chunk_index) VALUES (?, ?, 2, ?)",
            [(1, f"raw {i}", i) for i in range(7)])
        check("raw executemany insert")
        writer.execute("DELETE FROM chunks WHERE doc_id = 1 AND content LIKE 'raw %'")
        check("raw delete where")

        # Conflict resolutions that must NOT move the counts.
        writer.execute(
            "INSERT INTO papers (paper_id, doc_id, title, withdrawn) VALUES ('iclr-2025-1', 1, 'x', 0) "
            "ON CONFLICT(paper_id) DO UPDATE SET title = excluded.title")
        check("upsert do update")
        writer.execute(
            "INSERT OR IGNORE INTO papers (paper_id, doc_id, title, withdrawn) "
            "VALUES ('iclr-2025-1', 1, 'y', 0)")
        check("insert or ignore")

        # DELETE without WHERE (triggers disable SQLite's truncate shortcut; still exact).
        writer.execute("DELETE FROM chunks")
        check("delete all")
    finally:
        writer.close()


def test_insert_or_replace_through_the_production_connection_keeps_counts_exact(tmp_path, monkeypatch):
    """REPLACE deletes the old row without firing delete triggers unless the connection has
    ``recursive_triggers=ON`` (measured, see module doc). Nothing in the repo REPLACEs into
    these tables today, but the counts are only trustworthy if the production connection
    (``core.db.database._set_sqlite_pragma``) makes REPLACE count-safe too."""
    path = tmp_path / "replace.db"
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
    event.listen(engine, "connect", database._set_sqlite_pragma)
    database.Base.metadata.create_all(engine)
    session_local = sessionmaker(bind=engine, expire_on_commit=False)
    with session_local() as db:
        doc = Document(title="d", source="s", source_type=SourceType.paper)
        db.add(doc)
        db.flush()
        db.add(Paper(paper_id="iclr-2025-1", doc_id=doc.id, title="t", venue="ICLR", year=2025))
        db.add_all([Chunk(doc_id=doc.id, content=f"c{i}", level=2, chunk_index=i) for i in range(3)])
        db.commit()
        doc_id = doc.id
    monkeypatch.setattr(database, "engine", engine)
    database._apply_idempotent_migrations()

    with engine.begin() as conn:
        conn.exec_driver_sql(
            "INSERT OR REPLACE INTO papers (paper_id, doc_id, title, withdrawn) "
            "VALUES ('iclr-2025-1', ?, 'replaced', 0)", (doc_id,))
    assert _maintained_counts(path) == _real_counts(path), "REPLACE on papers"

    with engine.begin() as conn:
        first_chunk = conn.exec_driver_sql("SELECT MIN(id) FROM chunks").scalar()
        conn.exec_driver_sql(
            "INSERT OR REPLACE INTO chunks (id, doc_id, content, level, chunk_index) "
            "VALUES (?, ?, 'replaced', 2, 0)", (first_chunk, doc_id))
    assert _maintained_counts(path) == _real_counts(path), "REPLACE on chunks"

    with engine.begin() as conn:
        # Replacing a parent row also cascades its children away (FK actions do run).
        conn.exec_driver_sql(
            "INSERT OR REPLACE INTO documents (id, title, source) VALUES (?, 'replaced', 's')",
            (doc_id,))
    assert _maintained_counts(path) == _real_counts(path), "REPLACE on documents"
    engine.dispose()


def test_seeding_is_atomic_against_concurrent_writers(tmp_path, monkeypatch):
    """A writer that commits while the migration is between its statements (creating the
    table, the triggers, seeding) must never be lost or double counted.

    Every statement the migration sends that mentions ``table_row_counts`` or creates a
    trigger releases one concurrent ``BEGIN IMMEDIATE`` chunk insert from another
    connection and gives it 0.3 s to land. An implementation that holds one write
    transaction for the whole install makes those writers wait and count them through
    the triggers afterwards; one that seeds before its triggers exist (or installs an
    upsert-style trigger before an ``INSERT OR IGNORE`` seed) loses or double counts them.
    The hook is a sqlite3 trace callback on the migration's own connections, so it sees
    statements sent through SQLAlchemy and through the raw DBAPI connection alike."""
    path = tmp_path / "race.db"
    factory = make_session_factory(path)
    _add_paper(factory, "iclr-2025-1", n_chunks=20)
    engine = factory.engine
    engine.dispose()
    writers: list[threading.Thread] = []
    errors: list[BaseException] = []

    def write_one() -> None:
        for attempt in range(20):
            con = sqlite3.connect(path, isolation_level=None, timeout=30)
            try:
                con.execute("PRAGMA foreign_keys=ON")
                con.execute("BEGIN IMMEDIATE")
                con.execute("INSERT INTO chunks (doc_id, content, level, chunk_index) "
                            "VALUES (1, 'concurrent', 2, 0)")
                con.execute("COMMIT")
                return
            except sqlite3.OperationalError as exc:  # pragma: no cover - retried
                if attempt == 19:
                    errors.append(exc)
                time.sleep(0.05)
            finally:
                con.close()

    def trace(statement: str) -> None:
        low = statement.lower()
        if low.lstrip().startswith("--"):
            return  # a trigger body reported by the trace hook, not a migration statement
        if "table_row_counts" in low or "create trigger" in low:
            thread = threading.Thread(target=write_one, daemon=True)
            thread.start()
            writers.append(thread)
            thread.join(0.3)

    @event.listens_for(engine, "connect")
    def _install_trace(dbapi_connection, _record):
        dbapi_connection.set_trace_callback(trace)

    monkeypatch.setattr(database, "engine", engine)
    database._apply_idempotent_migrations()
    for thread in writers:
        thread.join(60)

    assert writers, "the migration never touched table_row_counts"
    assert not errors, errors
    assert _real_counts(path)["chunks"] == 20 + len(writers)
    assert _maintained_counts(path) == _real_counts(path)


def test_migration_reinstalls_and_reseeds_when_count_triggers_went_missing(counted_db):
    """A table rebuild (e.g. scripts/migrate_papers_pk.py: DROP TABLE papers + RENAME)
    drops that table's triggers while its table_row_counts row survives and goes stale.
    The next start must notice the missing triggers and recount."""
    path, factory = counted_db
    _drop_count_triggers(path)
    _add_paper(factory, "iclr-2025-9", n_chunks=9)
    assert _maintained_counts(path) != _real_counts(path)  # stale while the triggers are gone

    database._apply_idempotent_migrations()

    assert all(n >= 2 for n in _count_triggers(path).values())
    assert _maintained_counts(path) == _real_counts(path)
    _add_paper(factory, "iclr-2025-10", n_chunks=1)
    assert _maintained_counts(path) == _real_counts(path)


def _set_sentinels(path) -> dict[str, int]:
    sentinels = {"chunks": 31_510_000, "papers": 328_539, "documents": 330_001}
    con = sqlite3.connect(path, isolation_level=None)
    try:
        for table, value in sentinels.items():
            con.execute("UPDATE table_row_counts SET row_count = ? WHERE table_name = ?", (value, table))
    finally:
        con.close()
    return sentinels


@pytest.fixture()
def no_qdrant_for_stats(monkeypatch):
    """_compute_stats tolerates a failing vector count (returns 0); fail it on purpose so
    the stats call never builds a QdrantStore (which would create `papers` on a local Qdrant)."""
    import core.storage.corpus_store as corpus_store

    def refuse(*_a, **_k):
        raise RuntimeError("vector count is not under test here")

    monkeypatch.setattr(corpus_store, "paper_store", refuse)


def test_api_stats_reads_the_maintained_counts_instead_of_scanning(counted_db, monkeypatch, no_qdrant_for_stats):
    """Sentinel values only the counter table holds prove the 19.6 s COUNT(*) was not run."""
    import main

    path, factory = counted_db
    sentinels = _set_sentinels(path)
    monkeypatch.setattr(database, "get_db_session", factory)

    stats = main._compute_stats()

    assert (stats["total_chunks"], stats["total_papers"], stats["total_documents"]) == (
        sentinels["chunks"], sentinels["papers"], sentinels["documents"])
    assert stats["vector_index_size"] == 0


def test_dashboard_sql_totals_read_the_maintained_counts_instead_of_scanning(counted_db, monkeypatch):
    from app.api.routes import dashboard

    path, _factory = counted_db
    sentinels = _set_sentinels(path)
    monkeypatch.setattr(dashboard, "DB_PATH", str(path))

    assert dashboard._sql_totals() == sentinels


def test_stats_fall_back_to_count_on_a_database_without_the_counts(tmp_path, monkeypatch, no_qdrant_for_stats):
    """Test DBs built by create_all() alone (make_session_factory, CatalogDb) never ran the
    migration: readers must answer the true COUNT(*), even if create_all() made an empty
    table_row_counts table from a model declaration."""
    import main
    from app.api.routes import dashboard

    path = tmp_path / "plain.db"
    factory = make_session_factory(path)
    _add_paper(factory, "iclr-2025-1", n_chunks=3)
    monkeypatch.setattr(database, "get_db_session", factory)
    monkeypatch.setattr(dashboard, "DB_PATH", str(path))

    stats = main._compute_stats()
    assert (stats["total_chunks"], stats["total_papers"], stats["total_documents"]) == (3, 1, 1)
    assert dashboard._sql_totals() == {"papers": 1, "documents": 1, "chunks": 3}


def test_stats_do_not_trust_counts_whose_triggers_are_gone(counted_db, monkeypatch, no_qdrant_for_stats):
    """A counter row without its triggers is a stale number, not a count: readers must fall
    back to COUNT(*) rather than serve it (the rebuild case of the reseed test above,
    between the rebuild and the next start)."""
    import main
    from app.api.routes import dashboard

    path, factory = counted_db
    _set_sentinels(path)
    _drop_count_triggers(path)
    monkeypatch.setattr(database, "get_db_session", factory)
    monkeypatch.setattr(dashboard, "DB_PATH", str(path))

    real = _real_counts(path)
    stats = main._compute_stats()
    assert (stats["total_chunks"], stats["total_papers"], stats["total_documents"]) == (
        real["chunks"], real["papers"], real["documents"])
    assert dashboard._sql_totals() == real


# =============================================================================================
# Opt #3 / #4 - optional per-call min_rescore_pool (default None = today's behaviour)
# =============================================================================================

@pytest.fixture()
def production_rescore_env(monkeypatch):
    """The .88 dense rescoring settings (qdrant_store.py module comment: oversampling 4.0,
    min_rescore_pool 400; the arxiv overrides unset, so arxiv inherits them)."""
    from core.storage import qdrant_store

    monkeypatch.setattr(qdrant_store, "QDRANT_PAPERS_DENSE_OVERSAMPLING", 4.0)
    monkeypatch.setattr(qdrant_store, "QDRANT_PAPERS_DENSE_MIN_RESCORE_POOL", 400)
    monkeypatch.setattr(qdrant_store, "QDRANT_ARXIV_DENSE_OVERSAMPLING", None)
    monkeypatch.setattr(qdrant_store, "QDRANT_ARXIV_DENSE_MIN_RESCORE_POOL", None)
    return qdrant_store


def _bare_store(collection: str):
    """A QdrantStore without a client: _dense_search_params is pure configuration."""
    from core.storage.qdrant_store import QdrantStore

    store = QdrantStore.__new__(QdrantStore)
    store.collection_name = collection
    return store


def _oversampling(params) -> float:
    return params.quantization.oversampling


def test_default_rescore_pool_is_unchanged(production_rescore_env):
    papers = _bare_store("papers")
    assert _oversampling(papers._dense_search_params(limit=20)) == 20.0   # 400 / 20
    assert _oversampling(papers._dense_search_params(limit=10)) == 40.0   # 400 / 10
    assert _oversampling(papers._dense_search_params(limit=200)) == 4.0   # the floor


@pytest.mark.parametrize("collection", ["papers", "arxiv", "public_code_chunks"])
def test_explicit_min_rescore_pool_overrides_the_deployment_pool(production_rescore_env, collection):
    store = _bare_store(collection)
    assert _oversampling(store._dense_search_params(limit=20, min_rescore_pool=160)) == 8.0
    assert _oversampling(store._dense_search_params(limit=10, min_rescore_pool=100)) == 10.0
    # The deployment's oversampling stays a floor; 0 turns the pool lift off (not "use env").
    assert _oversampling(store._dense_search_params(limit=20, min_rescore_pool=40)) == 4.0
    assert _oversampling(store._dense_search_params(limit=20, min_rescore_pool=0)) == 4.0
    assert _oversampling(store._dense_search_params(limit=20, min_rescore_pool=None)) == 20.0


def test_min_rescore_pool_does_not_reenable_disabled_quantization_params(production_rescore_env, monkeypatch):
    monkeypatch.setattr(production_rescore_env, "QDRANT_PAPERS_DENSE_OVERSAMPLING", 0.0)
    assert _bare_store("papers")._dense_search_params(limit=20, min_rescore_pool=160) is None


@pytest.mark.parametrize("owner, method", [
    ("core.storage.qdrant_store.QdrantStore", "search"),
    ("core.storage.corpus_store.CorpusStore", "search"),
    ("app.services.public_code.vector_store.PublicCodeVectorStore", "search"),
])
def test_search_entry_points_accept_min_rescore_pool_defaulting_to_none(owner, method):
    import importlib

    module_name, cls_name = owner.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), cls_name)
    parameter = inspect.signature(getattr(cls, method)).parameters.get("min_rescore_pool")
    assert parameter is not None, f"{owner}.{method} has no min_rescore_pool"
    assert parameter.default is None
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY or parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD


# =============================================================================================
# Opt #4 - lockfiles are not code: DEFAULT_EXCLUDE_GLOBS
# =============================================================================================

@pytest.mark.parametrize("path", [
    "package-lock.json",
    "frontend/package-lock.json",
    "apps/web/pnpm-lock.yaml",
    "pnpm-lock.yaml",
])
def test_default_exclusions_cover_npm_and_pnpm_lockfiles(path):
    from core.code_kb.duplicate_rollup import DEFAULT_EXCLUDE_GLOBS, is_excluded

    assert is_excluded(path, DEFAULT_EXCLUDE_GLOBS)
    assert is_excluded(path.upper(), DEFAULT_EXCLUDE_GLOBS, case_sensitive=False)


@pytest.mark.parametrize("path", [
    "package.json", "frontend/package.json", "pnpm-workspace.yaml", "src/lock.py",
    "docs/package-lock.json.md",
])
def test_default_exclusions_keep_manifests_and_code(path):
    from core.code_kb.duplicate_rollup import DEFAULT_EXCLUDE_GLOBS, is_excluded

    assert not is_excluded(path, DEFAULT_EXCLUDE_GLOBS)


def test_existing_default_exclusions_are_kept():
    from core.code_kb.duplicate_rollup import DEFAULT_EXCLUDE_GLOBS

    for glob in ("/storage/", ".git/", "node_modules/", "archive/", "__pycache__/", ".venv/",
                 "site-packages/", "dist/", "*.min.js", "*.lock"):
        assert glob in DEFAULT_EXCLUDE_GLOBS


# =============================================================================================
# Opt #5 - CorpusStore.route: an id-scoped request goes to the one collection that can hold it
# =============================================================================================

def _in_paper_filters(paper_ids, **request_kwargs) -> dict:
    """The filter dict search_within_paper's /api/search request produces (production
    builders: build_qdrant_filters -> retrieve_filters)."""
    from app.models.schemas import SearchRequest as HttpSearchRequest
    from app.services.search_grouping import build_qdrant_filters
    from core.retrieval.pipeline import SearchRequest, retrieve_filters

    http = HttpSearchRequest(query="q", paper_ids=list(paper_ids))
    return retrieve_filters(SearchRequest(query="q", filters=build_qdrant_filters(http),
                                          dedup_by_paper=False, **request_kwargs))


LEGACY = pytest.mark.parametrize("legacy", [True, False], ids=["legacy_mixed", "clean"])


@LEGACY
@pytest.mark.parametrize("paper_ids", [
    ["arxiv-2609.08019"],
    ["arxiv-2609.08019", "arxiv-2401.00001"],
    ["ARXIV-2609.08019"],                       # prefix test is case-insensitive
    ["arxiv-hep-th-9901001"],                   # old-style id (paper_id_for replaces "/")
])
def test_arxiv_only_paper_ids_route_to_arxiv_alone(legacy, paper_ids):
    """Every arXiv paper_id is ``"arxiv-" + id`` with venue_tier=preprint
    (pipeline/paper_crawler/arxiv_corpus.py::paper_id_for), and preprint points live in
    `arxiv`; under papers_legacy_mixed the copies left in `papers` are excluded there
    anyway, so `papers` can only answer empty."""
    from core.storage.corpus_store import route

    assert list(route(_in_paper_filters(paper_ids), papers_legacy_mixed=legacy)) == ["arxiv"]


@LEGACY
@pytest.mark.parametrize("paper_ids", [["iclr-2025-1"], ["iclr-2025-1", "neurips-2024-77"]])
def test_formal_only_paper_ids_never_reach_arxiv(legacy, paper_ids):
    from core.storage.corpus_store import route

    assert list(route(_in_paper_filters(paper_ids), papers_legacy_mixed=legacy)) == ["papers"]


def test_scalar_paper_id_filters_are_routed_too():
    from core.storage.corpus_store import route

    exclude = {"source_type": ["review"]}
    assert list(route({"paper_id": "arxiv-2609.08019", "__exclude__": dict(exclude)},
                      papers_legacy_mixed=False)) == ["arxiv"]
    assert list(route({"paper_id": "iclr-2025-1", "__exclude__": dict(exclude)},
                      papers_legacy_mixed=False)) == ["papers"]


@LEGACY
def test_mixed_paper_id_lists_still_read_both_collections(legacy):
    from core.storage.corpus_store import route

    plan = route(_in_paper_filters(["arxiv-2609.08019", "iclr-2025-1"]), papers_legacy_mixed=legacy)
    assert list(plan) == ["papers", "arxiv"]


@pytest.mark.parametrize("value", [123, ["arxiv-2609.08019", 7], "", ["", "arxiv-1"], None])
def test_non_string_or_empty_paper_ids_are_not_used_to_prune(value):
    """Only a list of non-empty strings says where a paper lives; anything else keeps
    today's plan rather than guessing (the request then matches what it matched before)."""
    from core.storage.corpus_store import route

    filters = {"paper_id": value, "__exclude__": {"source_type": ["review"]}}
    assert list(route(filters, papers_legacy_mixed=False)) == ["papers", "arxiv"]


def test_reviews_of_formal_papers_are_kept_when_reviews_are_requested():
    """Review chunks carry the reviewed paper's corpus paper_id
    (scripts/reviews/preindex_reviews.py), so a formal id with include_reviews must still
    reach `reviews`; only `arxiv` can be dropped."""
    from core.storage.corpus_store import route

    plan = route(_in_paper_filters(["iclr-2025-1"], include_reviews=True), papers_legacy_mixed=False)
    assert list(plan) == ["papers", "reviews"]

    review_only = route(_in_paper_filters(["iclr-2025-1"], source_type="review"),
                        papers_legacy_mixed=False)
    assert list(review_only) == ["reviews"]


def test_arxiv_ids_with_include_reviews_never_reach_papers():
    from core.storage.corpus_store import route

    plan = route(_in_paper_filters(["arxiv-2609.08019"], include_reviews=True), papers_legacy_mixed=True)
    assert "papers" not in plan and "arxiv" in plan


def test_caller_paper_id_exclusions_do_not_prune():
    """match_doc excludes the query paper with ``__exclude__: {paper_id: [...]}``; that is
    not a scope and must not decide the collections."""
    from core.storage.corpus_store import route

    filters = {"__exclude__": {"source_type": ["review"], "paper_id": ["arxiv-2609.08019"]}}
    assert list(route(filters, papers_legacy_mixed=False)) == ["papers", "arxiv"]
    filters = {"__exclude__": {"source_type": ["review"], "paper_id": ["iclr-2025-1"]},
               "venue_tier": ["CCF-A", "preprint"]}
    assert list(route(filters, papers_legacy_mixed=False)) == ["papers", "arxiv"]


def test_residual_filters_keep_the_paper_id_condition():
    from core.storage.corpus_store import route

    plan = route(_in_paper_filters(["arxiv-2609.08019"]), papers_legacy_mixed=False)
    assert plan["arxiv"]["paper_id"] in (["arxiv-2609.08019"], "arxiv-2609.08019")
    plan = route(_in_paper_filters(["iclr-2025-1"]), papers_legacy_mixed=True)
    assert plan["papers"]["paper_id"] in (["iclr-2025-1"], "iclr-2025-1")
    # the legacy preprint/review copies stay excluded from `papers`
    assert plan["papers"]["__exclude__"]["venue_tier"] == ["preprint"]


# =============================================================================================
# Opt #4 - find_oss_reference(sources="all") runs its public and private legs concurrently
# =============================================================================================
#
# The backend is a real ThreadingHTTPServer. Each leg's handler waits on a shared barrier
# until the OTHER leg has arrived: a client that awaits the public leg before sending the
# private one leaves the public request parked until the barrier times out (HTTP 504), so
# the sequential code fails these tests and a concurrent one passes them. Tool names,
# signatures and docstrings must not change (the pinned surface digest is checked by
# tests/test_mcp_protocol.py::test_plugin_and_repository_server_publish_the_same_full_tool_schema).

LEG_BARRIER_S = 5.0
OSS_PATH = "/api/code/oss-reference"
PRIVATE_PATH = "/api/code/cross-project-reuse"
OSS_BODY = {
    "input_mode": "project", "query_chunks_used": 2, "rerank_applied": False,
    "scope_snapshot_state": "completed", "vendored_or_fork_copies": [],
    "reference_implementations": [{
        "source_id": "qdrant", "revision": "abcdef1234", "domain": "databases",
        "path": "lib/segment.rs", "matched_chunks": 1, "max_score": 0.88, "mean_score": 0.88,
        "pairs": [{"local_location": "a.py:1-5", "oss_lines": "1-5", "oss_label": "seg", "score": 0.88}],
    }],
}
PRIVATE_BODY = {
    "scope_snapshot_state": "completed", "scanned_chunks": 5, "exact_copies": [],
    "similar_implementations": [{
        "local_path": "a.py", "other_project": "/work/other", "other_path": "b.py",
        "shared_chunks": 2, "max_score": 0.93,
    }],
    "excluded_clone_scopes": [],
}
PUBLIC_MARK, PRIVATE_MARK = "Public Code OSS reference (", "Cross-private reuse ("
PRIVATE_SLOW_S = 4.0


class LegBackend(ThreadingHTTPServer):
    """modes: "barrier" (both legs must be in flight together), "unknown_public"
    (public leg answers the 422 the real route raises for an unknown source id, after a
    delay; the private leg answers at once) and "private_fails" (private 500 at once,
    public answers after a delay)."""

    daemon_threads = True

    def __init__(self, mode: str = "barrier"):
        super().__init__(("127.0.0.1", 0), _LegHandler)
        self.mode = mode
        self.barrier = threading.Barrier(2, timeout=LEG_BARRIER_S)
        self.arrivals: list[tuple[str, float]] = []
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.shutdown()
        self.server_close()


class _LegHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/api/public-code/sources"):
            return self._send(200, [
                {"source_id": "qdrant", "domain": "databases", "active_revision": "abcdef1234"},
                {"source_id": "vllm", "domain": "llm", "active_revision": "0123abcd"},
            ])
        return self._send(404, {"detail": f"unexpected GET {self.path}"})

    def do_POST(self):  # noqa: N802
        server: LegBackend = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length") or 0)
        json.loads(self.rfile.read(length) or b"{}")
        path = self.path.split("?", 1)[0]
        if path not in (OSS_PATH, PRIVATE_PATH):
            return self._send(404, {"detail": f"unexpected POST {path}"})
        with server.lock:
            server.arrivals.append((path, time.monotonic()))
        if server.mode == "barrier":
            try:
                server.barrier.wait()
            except threading.BrokenBarrierError:
                return self._send(504, {"detail": "legs were sent one after the other"})
            return self._send(200, OSS_BODY if path == OSS_PATH else PRIVATE_BODY)
        if server.mode == "unknown_public":
            if path == OSS_PATH:
                time.sleep(0.3)
                return self._send(422, {"detail": "Unknown public-code source IDs: nope"})
            return self._send(200, PRIVATE_BODY)
        if server.mode == "private_fails":
            if path == PRIVATE_PATH:
                return self._send(500, {"detail": "private leg exploded"})
            time.sleep(0.3)
            return self._send(200, OSS_BODY)
        if server.mode == "both_fail":
            if path == PRIVATE_PATH:
                return self._send(500, {"detail": "private leg exploded"})
            time.sleep(0.3)
            return self._send(422, {"detail": "Unknown public-code source IDs: nope"})
        if server.mode == "public_403_private_slow":
            # Review 2027-01-01: a non-admin `sources="all"` caller. The public route rejects
            # at once (resolve_admin -> 403); the private leg is a multi-second scan.
            if path == OSS_PATH:
                return self._send(403, {"detail": "public code search requires an admin"})
            time.sleep(PRIVATE_SLOW_S)
            try:
                return self._send(200, PRIVATE_BODY)
            except OSError:   # the client cancelled the leg and closed the connection
                return None
        return self._send(500, {"detail": "unknown test mode"})


@pytest.fixture()
def repository_server_on(monkeypatch):
    """mcp_server.server with its backend client pointed at a LegBackend (real httpx)."""
    from mcp_server import server as repository_server
    from mcp_server.backend import RetrievalClient

    def attach(backend: LegBackend):
        client = RetrievalClient(base_url=backend.url, compress_requests=False)
        monkeypatch.setattr(repository_server, "_client", client)
        return repository_server, client

    return attach


@pytest.fixture()
def plugin_on(monkeypatch):
    """mcp_plugin.retrieval_mcp with its shared httpx client pointed at a LegBackend."""
    import httpx
    from mcp_plugin import retrieval_mcp as plugin

    def attach(backend: LegBackend):
        client = httpx.AsyncClient(base_url=backend.url, timeout=30.0, trust_env=False)
        monkeypatch.setattr(plugin, "_CLIENT", client)
        monkeypatch.setattr(plugin, "_SERVER_ACCEPTS_ZSTD", False)
        return plugin, client

    return attach


def _ordered(text_out: str) -> None:
    assert PUBLIC_MARK in text_out and PRIVATE_MARK in text_out, text_out
    assert text_out.index(PUBLIC_MARK) < text_out.index(PRIVATE_MARK), "public leg must print first"


def test_repository_server_runs_both_legs_concurrently_and_keeps_public_first(repository_server_on, tmp_path):
    with LegBackend("barrier") as backend:
        server, client = repository_server_on(backend)

        async def run():
            try:
                return await server.find_oss_reference(repo_root=str(tmp_path), sources="all")
            finally:
                await client.aclose()

        out = asyncio.run(run())
    _ordered(out)
    assert sorted(p for p, _t in backend.arrivals) == [PRIVATE_PATH, OSS_PATH]


def test_plugin_runs_both_legs_concurrently_and_keeps_public_first(plugin_on, tmp_path):
    with LegBackend("barrier") as backend:
        plugin, client = plugin_on(backend)

        async def run():
            try:
                return await plugin.find_oss_reference(repo_root=str(tmp_path), sources="all")
            finally:
                await client.aclose()

        out = asyncio.run(run())
    _ordered(out)


@pytest.mark.parametrize("which", ["repository", "plugin"])
def test_unknown_public_source_is_still_explained_when_legs_run_together(
        which, repository_server_on, plugin_on, tmp_path):
    """The 422 of the public leg is turned into the list of valid source ids, and wins
    over the private leg's success (public is the leg the caller filtered)."""
    with LegBackend("unknown_public") as backend:
        module, client = (repository_server_on if which == "repository" else plugin_on)(backend)

        async def run():
            try:
                return await module.find_oss_reference(
                    repo_root=str(tmp_path), sources="all", source_ids=["nope"])
            finally:
                await client.aclose()

        with pytest.raises(ValueError, match=r"Valid source_ids: qdrant, vllm"):
            asyncio.run(run())


@pytest.mark.parametrize("which", ["repository", "plugin"])
def test_when_both_legs_fail_the_public_error_wins_as_before(
        which, repository_server_on, plugin_on, tmp_path):
    """Sequential code raised the public leg's (explained) error and never sent the private
    leg. A concurrent version must keep that precedence even though the private 500 comes
    back first: a bare ``asyncio.gather`` would surface the private error instead."""
    with LegBackend("both_fail") as backend:
        module, client = (repository_server_on if which == "repository" else plugin_on)(backend)

        async def run():
            try:
                return await module.find_oss_reference(
                    repo_root=str(tmp_path), sources="all", source_ids=["nope"])
            finally:
                await client.aclose()

        with pytest.raises(ValueError, match=r"Valid source_ids: qdrant, vllm"):
            asyncio.run(run())


@pytest.mark.parametrize("which", ["repository", "plugin"])
def test_a_failing_private_leg_still_fails_the_call(which, repository_server_on, plugin_on, tmp_path):
    import httpx

    with LegBackend("private_fails") as backend:
        module, client = (repository_server_on if which == "repository" else plugin_on)(backend)

        async def run():
            try:
                return await module.find_oss_reference(repo_root=str(tmp_path), sources="all")
            finally:
                await client.aclose()

        with pytest.raises(httpx.HTTPStatusError) as info:
            asyncio.run(run())
    assert info.value.response.status_code == 500


@pytest.mark.parametrize("which", ["repository", "plugin"])
def test_public_only_and_private_only_calls_send_one_leg(which, repository_server_on, plugin_on, tmp_path):
    with LegBackend("unknown_public") as backend:
        module, client = (repository_server_on if which == "repository" else plugin_on)(backend)

        async def run():
            try:
                return await module.find_oss_reference(repo_root=str(tmp_path), sources="private")
            finally:
                await client.aclose()

        out = asyncio.run(run())
    assert PRIVATE_MARK in out and PUBLIC_MARK not in out
    assert [p for p, _t in backend.arrivals] == [PRIVATE_PATH]


@pytest.fixture()
def _loopback_without_proxy(monkeypatch):
    import os

    parts = {p.strip() for p in os.environ.get("NO_PROXY", "").split(",") if p.strip()}
    parts.update(("127.0.0.1", "localhost", "::1"))
    monkeypatch.setenv("NO_PROXY", ",".join(sorted(parts)))
    monkeypatch.setenv("no_proxy", ",".join(sorted(parts)))


def test_remote_mcp_tool_runs_both_legs_concurrently(_loopback_without_proxy):
    """app/mcp/tools.py over real uvicorn + the real streamable-HTTP MCP client; the legs
    reach the stub routes in-process (ASGITransport), where a middleware holds each leg
    until the other one has arrived."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    from starlette.responses import JSONResponse

    from app.api.identity import INTERNAL_API_PORT
    from tests.test_streamable_mcp_real import (
        _LanScopeOverrideASGI,
        _build_stub_backend_app,
        _start_uvicorn_server,
        _stop_uvicorn_server,
    )

    state: dict[str, Any] = {"calls": []}
    app = _build_stub_backend_app(state)
    legs: dict[str, Any] = {"arrived": set(), "event": None}

    @app.middleware("http")
    async def hold_until_both_legs(request, call_next):
        if request.url.path not in (OSS_PATH, PRIVATE_PATH):
            return await call_next(request)
        if legs["event"] is None:
            legs["event"] = asyncio.Event()
        legs["arrived"].add(request.url.path)
        if len(legs["arrived"]) == 2:
            legs["event"].set()
        try:
            await asyncio.wait_for(legs["event"].wait(), LEG_BARRIER_S)
        except asyncio.TimeoutError:
            return JSONResponse({"detail": "legs were sent one after the other"}, status_code=504)
        return await call_next(request)

    wrapped = _LanScopeOverrideASGI(app, client=("10.100.100.99", 54321), server_port=INTERNAL_API_PORT)
    server, thread, port = _start_uvicorn_server(wrapped)

    async def run():
        async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool(
                    "find_oss_reference", {"repo_root": "/srv/project", "sources": "all"})

    try:
        result = asyncio.run(run())
    finally:
        _stop_uvicorn_server(server, thread)

    assert not result.isError, result.content[0].text
    _ordered(result.content[0].text)


# =============================================================================================
# Opt #6a - journal_recent: partial composite index for list_entries' live-entry ordering
# =============================================================================================

JOURNAL_LIVE_INDEX = "ix_journal_entries_project_live_created"
JOURNAL_OWNER = "internal-admin"


def _seed_journal(engine, *, projects: int = 20, per_project: int = 150) -> None:
    from datetime import datetime, timedelta

    from sqlalchemy import insert

    from core.db.models import JournalEntry, JournalProject

    base = datetime(2026, 12, 1)
    with engine.begin() as conn:
        conn.execute(insert(JournalProject), [
            dict(project_id=p + 1, slug=f"C:/work/p{p}", display_name=f"p{p}", owner_user_id=JOURNAL_OWNER)
            for p in range(projects)])
        conn.execute(insert(JournalEntry), [
            dict(entry_id=f"e{p}-{i}", project_id=p + 1, client="mcp",
                 source_kind="memory" if i % 3 else "doc", title=f"t{p}-{i}", body="x",
                 content_hash=f"{p}-{i}", created_at=base + timedelta(minutes=i),
                 deleted_at=(base if i % 10 == 0 else None))
            for p in range(projects) for i in range(per_project)])


def _journal_list_plans(engine, repository, slugs) -> tuple[list, int, list[str]]:
    statements: list[tuple[str, tuple]] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if "FROM journal_entries JOIN journal_projects" in statement and "count(" not in statement:
            statements.append((statement, tuple(parameters)))

    event.listen(engine, "before_cursor_execute", record)
    try:
        rows, total = repository.list_entries(project_slug=slugs, owner_user_id=JOURNAL_OWNER,
                                              limit=10, load_chunks=False, load_body=False)
    finally:
        event.remove(engine, "before_cursor_execute", record)
    with engine.connect() as conn:
        raw = conn.connection.driver_connection
        assert not raw.execute("SELECT 1 FROM sqlite_master WHERE name='sqlite_stat1'").fetchall()
        plan = [row[3] for statement, parameters in statements
                for row in raw.execute("EXPLAIN QUERY PLAN " + statement, parameters)]
    return rows, total, plan


def _index_shape(engine, name) -> tuple[list[str], str]:
    with engine.connect() as conn:
        cols = [r[2] for r in conn.exec_driver_sql(f"PRAGMA index_info({name})").fetchall()]
        sql = conn.exec_driver_sql(
            "SELECT sql FROM sqlite_master WHERE type='index' AND name=?", (name,)).scalar() or ""
    return cols, sql


def test_fresh_database_declares_the_live_entry_index():
    from tests.catalog_sqlite import CatalogDb

    db = CatalogDb()
    cols, sql = _index_shape(db.engine, JOURNAL_LIVE_INDEX)
    assert cols == ["project_id", "created_at", "id"], (cols, sql)
    assert "deleted_at IS NULL" in " ".join(sql.split()), sql


def test_existing_database_gets_the_live_entry_index_from_the_migration(tmp_path, monkeypatch):
    from tests.catalog_sqlite import CatalogDb

    db = CatalogDb(path=tmp_path / "journal_old.db")
    with db.engine.begin() as conn:
        conn.execute(text(f"DROP INDEX IF EXISTS {JOURNAL_LIVE_INDEX}"))
    monkeypatch.setattr(database, "engine", db.engine)
    database._apply_idempotent_migrations()
    database._apply_idempotent_migrations()  # re-runnable
    cols, sql = _index_shape(db.engine, JOURNAL_LIVE_INDEX)
    assert cols == ["project_id", "created_at", "id"], (cols, sql)


def test_single_scope_recent_entries_read_the_index_in_order_without_a_sort():
    from app.services.journal.repository import JournalRepository
    from tests.catalog_sqlite import CatalogDb

    db = CatalogDb()
    _seed_journal(db.engine)
    rows, total, plan = _journal_list_plans(db.engine, JournalRepository(session_factory=db.session),
                                            ["C:/work/p7"])

    assert total == 135 and len(rows) == 10          # 150 entries, every 10th soft-deleted
    assert [r.entry_id for r in rows][:3] == ["e7-149", "e7-148", "e7-147"]
    entry_lines = [line for line in plan if "journal_entries" in line]
    assert any(JOURNAL_LIVE_INDEX in line for line in entry_lines), plan
    assert not any("TEMP B-TREE" in line for line in plan), plan


def test_multi_spelling_scopes_still_never_scan_journal_entries():
    """A Windows scope with case-variant spellings passes an IN list of slugs; SQLite then
    cannot merge the per-project index ranges in order and sorts, which is acceptable as
    long as it reads only those projects' rows (no SCAN of journal_entries)."""
    from app.services.journal.repository import JournalRepository
    from tests.catalog_sqlite import CatalogDb

    db = CatalogDb()
    _seed_journal(db.engine)
    rows, total, plan = _journal_list_plans(db.engine, JournalRepository(session_factory=db.session),
                                            ["C:/work/p7", "C:/work/p8"])
    assert total == 270 and len(rows) == 10
    assert not any(line.startswith("SCAN journal_entries") for line in plan), plan


# =============================================================================================
# Opt #6b - index_inventory(detail=False): aggregate_inventory cached with zero staleness
# =============================================================================================
#
# Behavioural contract only (any mechanism): an identical repeated call must not re-run the
# GROUP BY over index_catalog, and ANY committed write -- through the repository's own engine,
# through another pooled/new connection, or from another process -- must be visible on the
# very next call. Two traps the tests below are shaped to catch (see module doc):
#   * PRAGMA data_version is per connection: after engine.dispose() the next call runs on a
#     connection opened after the write, whose data_version equals the value the cache was
#     filled under on the old connection.
#   * data_version never moves for a connection's own commits: CatalogDb.add_files writes
#     through the same engine/pool without going through the repository.

def _inventory_db(path, monkeypatch, *, migrate: bool = True):
    from tests.catalog_sqlite import CatalogDb

    db = CatalogDb(path=path) if path is not None else CatalogDb()
    db.add_files("/work/a", ["a1.py", "a2.py"], owner="o", chunk_count=2)
    db.add_files("/work/b", ["b1.py"], owner="o", chunk_count=5)
    db.add_files("/work/c", ["c1.py"], owner="other", chunk_count=1)
    if migrate:
        monkeypatch.setattr(database, "engine", db.engine)
        database._apply_idempotent_migrations()
    return db


def _files(rows) -> dict[str, int]:
    return {r["project"]: r["file_count"] for r in rows}


def _aggregate_scans(engine):
    seen: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        flat = " ".join(statement.split()).upper()
        if "INDEX_CATALOG" in flat and "GROUP BY" in flat:
            seen.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    return seen, lambda: event.remove(engine, "before_cursor_execute", record)


def test_repeated_identical_inventory_summary_is_served_without_rescanning(tmp_path, monkeypatch):
    db = _inventory_db(tmp_path / "inv.db", monkeypatch)
    repo = db.repository
    first = repo.aggregate_inventory(owner_user_id="o")
    assert _files(first) == {"/work/a": 2, "/work/b": 1}

    scans, stop = _aggregate_scans(db.engine)
    try:
        again = repo.aggregate_inventory(owner_user_id="o")
    finally:
        stop()
    assert again == first
    assert scans == [], "the second identical call re-ran the GROUP BY"


def test_a_write_from_another_process_is_visible_on_the_next_call(tmp_path, monkeypatch):
    path = tmp_path / "inv.db"
    db = _inventory_db(path, monkeypatch)
    repo = db.repository
    assert _files(repo.aggregate_inventory(owner_user_id="o"))["/work/a"] == 2

    other = sqlite3.connect(path, isolation_level=None)
    try:
        other.execute(
            "INSERT INTO index_catalog (owner_user_id, host, project, root_dir, rel_path, kind, chunk_count) "
            "VALUES ('o', 'host', '/work/a', '/work/a', 'a3.py', 'code', 3)")
    finally:
        other.close()
    db.engine.dispose()  # the next call runs on a connection opened after the write

    assert _files(repo.aggregate_inventory(owner_user_id="o"))["/work/a"] == 3


def test_updates_and_deletes_from_another_process_are_visible(tmp_path, monkeypatch):
    path = tmp_path / "inv.db"
    db = _inventory_db(path, monkeypatch)
    repo = db.repository
    rows = {r["project"]: r for r in repo.aggregate_inventory(owner_user_id="o")}
    assert rows["/work/b"]["chunk_count"] == 5

    other = sqlite3.connect(path, isolation_level=None)
    try:
        other.execute("UPDATE index_catalog SET chunk_count = 50 WHERE rel_path = 'b1.py'")
    finally:
        other.close()
    rows = {r["project"]: r for r in repo.aggregate_inventory(owner_user_id="o")}
    assert rows["/work/b"]["chunk_count"] == 50

    other = sqlite3.connect(path, isolation_level=None)
    try:
        other.execute("UPDATE index_catalog SET deleted_at = '2027-01-01 00:00:00' WHERE rel_path = 'b1.py'")
    finally:
        other.close()
    assert "/work/b" not in _files(repo.aggregate_inventory(owner_user_id="o"))

    other = sqlite3.connect(path, isolation_level=None)
    try:
        other.execute("DELETE FROM index_catalog WHERE rel_path = 'a2.py'")
    finally:
        other.close()
    assert _files(repo.aggregate_inventory(owner_user_id="o"))["/work/a"] == 1


@pytest.mark.parametrize("in_memory", [False, True], ids=["file", "memory_static_pool"])
def test_a_write_through_the_same_engine_outside_the_repository_is_visible(tmp_path, monkeypatch, in_memory):
    db = _inventory_db(None if in_memory else tmp_path / "inv.db", monkeypatch)
    repo = db.repository
    assert _files(repo.aggregate_inventory(owner_user_id="o"))["/work/a"] == 2

    db.add_files("/work/a", ["a9.py"], owner="o", chunk_count=1)        # ORM session, same pool
    assert _files(repo.aggregate_inventory(owner_user_id="o"))["/work/a"] == 3

    db.mark_deleted("/work/a", ["a9.py"], owner="o")
    assert _files(repo.aggregate_inventory(owner_user_id="o"))["/work/a"] == 2


def test_cached_rows_cannot_be_corrupted_by_a_caller(tmp_path, monkeypatch):
    db = _inventory_db(tmp_path / "inv.db", monkeypatch)
    repo = db.repository
    first = repo.aggregate_inventory(owner_user_id="o")
    snapshot = json.loads(json.dumps(first, default=str))
    first[0]["file_count"] = -1
    first.append({"project": "injected"})
    assert json.loads(json.dumps(repo.aggregate_inventory(owner_user_id="o"), default=str)) == snapshot


def test_cache_is_per_database_and_per_arguments(tmp_path, monkeypatch):
    one = _inventory_db(tmp_path / "one.db", monkeypatch)
    two = _inventory_db(tmp_path / "two.db", monkeypatch)
    two.add_files("/work/z", ["z.py"], owner="o")

    assert set(_files(one.repository.aggregate_inventory(owner_user_id="o"))) == {"/work/a", "/work/b"}
    assert set(_files(two.repository.aggregate_inventory(owner_user_id="o"))) == {"/work/a", "/work/b", "/work/z"}
    assert set(_files(one.repository.aggregate_inventory(owner_user_id="other"))) == {"/work/c"}
    assert set(_files(one.repository.aggregate_inventory(owner_user_id="o", project="/work/b"))) == {"/work/b"}
    # Same arguments, separate in-memory databases (identical URL "sqlite://").
    mem_one, mem_two = _inventory_db(None, monkeypatch), _inventory_db(None, monkeypatch)
    mem_two.add_files("/work/y", ["y.py"], owner="o")
    assert "/work/y" not in _files(mem_one.repository.aggregate_inventory(owner_user_id="o"))
    assert "/work/y" in _files(mem_two.repository.aggregate_inventory(owner_user_id="o"))


def test_database_without_the_migration_still_answers_fresh(monkeypatch):
    """A create_all()-only catalog (every existing CatalogDb test) keeps exact results."""
    db = _inventory_db(None, monkeypatch, migrate=False)
    repo = db.repository
    assert _files(repo.aggregate_inventory(owner_user_id="o"))["/work/a"] == 2
    db.add_files("/work/a", ["a9.py"], owner="o")
    assert _files(repo.aggregate_inventory(owner_user_id="o"))["/work/a"] == 3


# =============================================================================================
# Opt #7 - hosted reranker 401/403: open the circuit at once, for a long cooldown
# =============================================================================================

RERANK_KEY = "test-key-not-real"
ONLINE_SCORE, LOCAL_SCORE = 0.50, 0.10


class RerankServer(ThreadingHTTPServer):
    """A real /rerank endpoint: ``mode`` ok | 401 | 403 | 429 | 500, ``script`` per-request
    modes consumed first."""

    daemon_threads = True

    def __init__(self, base_score: float):
        super().__init__(("127.0.0.1", 0), _RerankHandler)
        self.base_score = base_score
        self.mode = "ok"
        self.script: list[str] = []
        self.count = 0
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.shutdown()
        self.server_close()


class _RerankHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        server: RerankServer = self.server  # type: ignore[assignment]
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with server.lock:
            server.count += 1
            mode = server.script.pop(0) if server.script else server.mode
        if mode in ("401", "403", "429", "500"):
            return self._send(int(mode), {"message": f"status {mode}"})
        docs = body["documents"]
        return self._send(200, {"results": [
            {"index": i, "relevance_score": server.base_score + i / 1000} for i in range(len(docs))]})


@pytest.fixture()
def rerank_servers():
    with RerankServer(ONLINE_SCORE) as online, RerankServer(LOCAL_SCORE) as local:
        yield online, local


def _online_config(online: RerankServer, **overrides):
    from core.retrieval.reranker import OnlineRerankConfig

    values = dict(base_url=online.url + "/v1", model="BAAI/bge-reranker-v2-m3", api_key=RERANK_KEY,
                  rpm=1000, tpm=80_000, max_wait_s=0.3, connect_timeout_s=0.5, timeout_s=0.5,
                  failures_to_open=3, cooldown_s=30.0)
    values.update(overrides)
    return OnlineRerankConfig(**values)


def _vllm_reranker(local: RerankServer, config):
    from core.retrieval.reranker import VllmReranker

    return VllmReranker(base_url=local.url, online=config, batch_size=32, in_flight=1)


TEXTS = ["alpha passage", "beta passage", "gamma passage"]


@pytest.mark.parametrize("status", ["401", "403"])
def test_a_rejected_key_opens_the_circuit_on_the_first_failure(rerank_servers, status):
    online, local = rerank_servers
    online.mode = status
    reranker = _vllm_reranker(local, _online_config(online))   # failures_to_open=3

    first = reranker.score_pairs("q", TEXTS)
    assert first == [pytest.approx(LOCAL_SCORE + i / 1000) for i in range(3)]
    assert online.count == 1

    for _ in range(3):                      # a bad key is not retried on every search
        reranker.score_pairs("q", TEXTS)
    assert online.count == 1 and local.count == 4


def test_auth_cooldown_is_separate_from_the_transient_cooldown(rerank_servers):
    online, local = rerank_servers
    online.mode = "401"
    reranker = _vllm_reranker(local, _online_config(online, cooldown_s=30.0, auth_cooldown_s=0.6))

    reranker.score_pairs("q", TEXTS)
    assert online.count == 1
    time.sleep(0.8)                          # past the 0.6 s auth cooldown, far from 30 s
    online.mode = "ok"
    scores = reranker.score_pairs("q", TEXTS)       # the half-open trial goes online and closes it
    assert scores == [pytest.approx(ONLINE_SCORE + i / 1000) for i in range(3)]
    assert online.count == 2 and reranker.online_failures == 0


def test_a_trial_rejected_again_reopens_for_the_auth_cooldown(rerank_servers):
    online, local = rerank_servers
    online.mode = "401"
    reranker = _vllm_reranker(local, _online_config(online, cooldown_s=30.0, auth_cooldown_s=0.6))

    reranker.score_pairs("q", TEXTS)
    time.sleep(0.8)
    reranker.score_pairs("q", TEXTS)         # trial, rejected again
    assert online.count == 2
    reranker.score_pairs("q", TEXTS)         # open again
    assert online.count == 2
    time.sleep(0.8)
    reranker.score_pairs("q", TEXTS)         # re-opened for 0.6 s (auth), not 30 s (transient)
    assert online.count == 3


@pytest.mark.parametrize("status", ["429", "500"])
def test_transient_failures_keep_the_three_strikes_rule(rerank_servers, status):
    online, local = rerank_servers
    online.script = [status, status, "ok"]
    reranker = _vllm_reranker(local, _online_config(online))

    reranker.score_pairs("q", TEXTS)
    reranker.score_pairs("q", TEXTS)
    assert online.count == 2 and reranker.online_failures == 2
    scores = reranker.score_pairs("q", TEXTS)       # still closed: third request goes online
    assert scores == [pytest.approx(ONLINE_SCORE + i / 1000) for i in range(3)]
    assert online.count == 3 and reranker.online_failures == 0


def test_a_rejected_key_after_transient_failures_opens_at_once(rerank_servers):
    online, local = rerank_servers
    online.script = ["500", "401"]
    reranker = _vllm_reranker(local, _online_config(online))
    reranker.score_pairs("q", TEXTS)
    reranker.score_pairs("q", TEXTS)
    assert online.count == 2
    reranker.score_pairs("q", TEXTS)
    assert online.count == 2


def test_auth_cooldown_setting_defaults_to_an_hour_and_reaches_the_online_config(monkeypatch):
    from pydantic import SecretStr

    from config import RerankerSettings, settings
    from core.retrieval.reranker import OnlineRerankConfig

    assert RerankerSettings().online_auth_cooldown_s == 3600.0
    assert RerankerSettings(online_auth_cooldown_s=120).online_auth_cooldown_s == 120.0
    with pytest.raises(ValueError):
        RerankerSettings(online_auth_cooldown_s=-1)

    monkeypatch.setattr(settings.reranker, "online_api_key", SecretStr(RERANK_KEY))
    monkeypatch.setattr(settings.reranker, "online_auth_cooldown_s", 900.0, raising=False)
    config = OnlineRerankConfig.from_settings()
    assert config is not None and config.auth_cooldown_s == 900.0
    assert config.cooldown_s == settings.reranker.online_cooldown_s


def test_online_rerank_config_keeps_its_positional_shape_with_a_default_auth_cooldown(rerank_servers):
    """Existing callers (tests/test_reranker_online_first.py::_config) build the config
    without the new field: it must default, not become required."""
    online, _local = rerank_servers
    config = _online_config(online)
    assert config.auth_cooldown_s == 3600.0


# =============================================================================================
# Post-implementation adversarial review (2027-01-01)
# =============================================================================================

# ---- Opt #1: dashboard._table_row_counts() ------------------------------------------------

def test_dashboard_table_row_counts_read_the_maintained_counts_for_the_big_tables(counted_db, monkeypatch):
    """The per-table list reads the counter for papers/documents/chunks (sentinels prove no
    scan) and keeps the true COUNT(*) for every other table; without the triggers the three
    big tables fall back to COUNT(*) too."""
    from app.api.routes import dashboard

    path, _factory = counted_db
    sentinels = _set_sentinels(path)
    monkeypatch.setattr(dashboard, "DB_PATH", str(path))

    rows = {r["name"]: r["rows"] for r in dashboard._table_row_counts()}
    assert {t: rows[t] for t in COUNTED_TABLES} == sentinels
    con = sqlite3.connect(path)
    try:
        others = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        for table in others:
            if table not in sentinels:
                assert rows[table] == con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0], table
    finally:
        con.close()
    assert set(rows) == set(others)

    _drop_count_triggers(path)
    rows = {r["name"]: r["rows"] for r in dashboard._table_row_counts()}
    assert {t: rows[t] for t in COUNTED_TABLES} == _real_counts(path)


# ---- Opt #6b: table_versions triggers dropped / counter reset ------------------------------

def _version_triggers(path) -> set[str]:
    con = sqlite3.connect(path)
    try:
        return {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='index_catalog'")}
    finally:
        con.close()


def _drop_version_triggers(path) -> None:
    con = sqlite3.connect(path, isolation_level=None)
    try:
        for name in _version_triggers(path):
            con.execute(f'DROP TRIGGER "{name}"')
    finally:
        con.close()


def _raw_exec(path, sql: str, params: tuple = ()) -> None:
    con = sqlite3.connect(path, isolation_level=None, timeout=30)
    try:
        con.execute(sql, params)
    finally:
        con.close()


def test_dropped_version_triggers_disable_the_cache_until_the_next_migration(tmp_path, monkeypatch):
    path = tmp_path / "inv.db"
    db = _inventory_db(path, monkeypatch)
    repo = db.repository
    assert len(_version_triggers(path)) == 3
    assert _files(repo.aggregate_inventory(owner_user_id="o"))["/work/a"] == 2      # now cached

    _drop_version_triggers(path)                     # e.g. a table rebuild by an offline script
    _raw_exec(path, "UPDATE index_catalog SET deleted_at = '2027-01-01 00:00:00' WHERE rel_path = 'a2.py'")
    assert _files(repo.aggregate_inventory(owner_user_id="o"))["/work/a"] == 1, "stale cache served"
    scans, stop = _aggregate_scans(db.engine)
    try:
        repo.aggregate_inventory(owner_user_id="o")
    finally:
        stop()
    assert scans, "an untracked table must never be answered from the cache"

    database._apply_idempotent_migrations()          # next start: reinstall + bump the version
    assert len(_version_triggers(path)) == 3
    first = repo.aggregate_inventory(owner_user_id="o")
    scans, stop = _aggregate_scans(db.engine)
    try:
        again = repo.aggregate_inventory(owner_user_id="o")
    finally:
        stop()
    assert again == first and scans == [], "the cache did not come back after the reinstall"
    _raw_exec(path, "UPDATE index_catalog SET deleted_at = NULL WHERE rel_path = 'a2.py'")
    assert _files(repo.aggregate_inventory(owner_user_id="o"))["/work/a"] == 2


def test_a_reset_version_counter_never_serves_a_summary_cached_before_the_reset(tmp_path, monkeypatch):
    path = tmp_path / "inv.db"
    db = _inventory_db(path, monkeypatch)
    repo = db.repository
    for i in range(5):
        db.add_files("/work/a", [f"pad{i}.py"], owner="o")
    assert "/work/new" not in _files(repo.aggregate_inventory(owner_user_id="o"))   # cached here
    with db.engine.connect() as conn:
        cached_at = database.read_table_version(conn, "index_catalog")

    # The counter row is lost (DB restored from a backup / manual cleanup); the next start
    # (same long-lived process keeps its in-memory cache) re-seeds it with a strictly newer
    # monotonic seed so ordinary writes can never collide with `cached_at`.
    _raw_exec(path, "DELETE FROM table_versions WHERE table_name = 'index_catalog'")
    database._apply_idempotent_migrations()
    _raw_exec(path, "INSERT INTO index_catalog (owner_user_id, host, project, root_dir, rel_path, kind, "
                    "chunk_count) VALUES ('o', 'host', '/work/new', '/work/new', 'n.py', 'code', 1)")
    with db.engine.connect() as conn:
        now = database.read_table_version(conn, "index_catalog")
    assert now is not None and now > cached_at
    assert "/work/new" in _files(repo.aggregate_inventory(owner_user_id="o"))


# ---- Opt #7: concurrent 401 + 500 / 401 + 200 with in_flight=4 ----------------------------

class _PlannedRerankHandler(_RerankHandler):
    def do_POST(self):  # noqa: N802
        server = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with server.lock:
            server.count += 1
            mode, delay = server.plan.pop(0) if server.plan else (server.mode, 0.0)
            barrier = server.barrier if server.barrier_remaining > 0 else None
            if barrier is not None:
                server.barrier_remaining -= 1
        if barrier is not None:
            barrier.wait()
        time.sleep(delay)
        if mode in ("401", "403", "429", "500"):
            return self._send(int(mode), {"message": f"status {mode}"})
        docs = body["documents"]
        return self._send(200, {"results": [
            {"index": i, "relevance_score": server.base_score + i / 1000} for i in range(len(docs))]})


class PlannedRerankServer(RerankServer):
    """Each request takes the next (mode, delay) of ``plan`` in ARRIVAL order, so with four
    concurrent batches exactly one gets the first entry, whichever thread wins. Passing
    ``sync_first=4`` holds the first four requests at a barrier until all four are in flight
    together, preventing a fast 0-delay 401 from opening the breaker before thread #4 calls
    ``_circuit.allow()`` on a busy runner."""

    def __init__(self, base_score: float, *, sync_first: int = 0):
        ThreadingHTTPServer.__init__(self, ("127.0.0.1", 0), _PlannedRerankHandler)
        self.base_score = base_score
        self.mode = "ok"
        self.script: list[str] = []
        self.plan: list[tuple[str, float]] = []
        self.count = 0
        self.barrier = threading.Barrier(sync_first, timeout=5.0) if sync_first > 1 else None
        self.barrier_remaining = sync_first if sync_first > 1 else 0
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)


FOUR = ["a passage", "b passage", "c passage", "d passage"]


def _concurrent_reranker(local, online, **config):
    from core.retrieval.reranker import VllmReranker

    return VllmReranker(base_url=local.url, online=_online_config(online, **config), batch_size=1, in_flight=4)


@pytest.mark.parametrize("plan", [
    [("401", 0.0), ("500", 0.4), ("500", 0.4), ("500", 0.4)],   # 500s land after the 401
    [("500", 0.0), ("500", 0.0), ("500", 0.0), ("401", 0.4)],   # short open first, then 401
], ids=["401_then_500s", "500s_then_401"])
def test_concurrent_auth_and_transient_failures_keep_the_long_auth_cooldown(plan):
    with PlannedRerankServer(ONLINE_SCORE, sync_first=4) as online, RerankServer(LOCAL_SCORE) as local:
        online.plan = list(plan)
        reranker = _concurrent_reranker(local, online, cooldown_s=0.2, auth_cooldown_s=30.0, timeout_s=2.0)
        scores = reranker.score_pairs("q", FOUR)
        assert scores == [pytest.approx(LOCAL_SCORE)] * 4      # every batch fell back to local
        assert online.count == 4
        time.sleep(0.6)                                        # far past the 0.2 s transient cooldown
        online.mode = "ok"
        reranker.score_pairs("q", FOUR)
        assert online.count == 4, "a transient failure shortened the 401 cooldown"


def test_a_success_in_flight_during_a_401_costs_at_most_one_more_round_of_rejections():
    """Documented race (review P2 nit): a 200 that was already in flight when another batch got
    401 calls success() and closes the breaker the 401 just opened. The damage is bounded: the
    next search sends at most ``in_flight`` more (fast) rejected requests, then the long
    cooldown holds."""
    with PlannedRerankServer(ONLINE_SCORE, sync_first=4) as online, RerankServer(LOCAL_SCORE) as local:
        online.plan = [("401", 0.0), ("ok", 0.4), ("ok", 0.4), ("ok", 0.4)]
        reranker = _concurrent_reranker(local, online, cooldown_s=0.2, auth_cooldown_s=30.0, timeout_s=2.0)
        reranker.score_pairs("q", FOUR)
        assert online.count == 4
        online.mode = "401"
        reranker.score_pairs("q", FOUR)
        after_second = online.count
        assert 5 <= after_second <= 8
        reranker.score_pairs("q", FOUR)
        reranker.score_pairs("q", FOUR)
        assert online.count == after_second, "the breaker never settled open after the second 401"


# ---- Opt #4: sources="all" fails fast when the public leg is rejected ----------------------

@pytest.mark.parametrize("which", ["repository", "plugin"])
def test_a_rejected_public_leg_fails_the_call_without_waiting_for_the_private_leg(
        which, repository_server_on, plugin_on, tmp_path):
    import httpx

    with LegBackend("public_403_private_slow") as backend:
        module, client = (repository_server_on if which == "repository" else plugin_on)(backend)

        async def run():
            try:
                return await module.find_oss_reference(repo_root=str(tmp_path), sources="all")
            finally:
                await client.aclose()

        started = time.monotonic()
        with pytest.raises(httpx.HTTPStatusError) as info:
            asyncio.run(run())
        elapsed = time.monotonic() - started
    assert info.value.response.status_code == 403
    assert elapsed < PRIVATE_SLOW_S / 2, f"waited {elapsed:.2f}s for the private leg"
    # The private leg is usually already on the wire when the 403 lands; cancelling it only
    # frees the client (the backend's asyncio.to_thread scan keeps running - review finding).
    assert OSS_PATH in [p for p, _t in backend.arrivals]


def test_remote_mcp_tool_fails_fast_when_the_public_leg_is_rejected(_loopback_without_proxy):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    from starlette.responses import JSONResponse

    from app.api.identity import INTERNAL_API_PORT
    from tests.test_streamable_mcp_real import (
        _LanScopeOverrideASGI,
        _build_stub_backend_app,
        _start_uvicorn_server,
        _stop_uvicorn_server,
    )

    app = _build_stub_backend_app({"calls": []})

    @app.middleware("http")
    async def reject_public_slow_private(request, call_next):
        if request.url.path == OSS_PATH:
            return JSONResponse({"detail": "public code search requires an admin"}, status_code=403)
        if request.url.path == PRIVATE_PATH:
            await asyncio.sleep(PRIVATE_SLOW_S)
        return await call_next(request)

    wrapped = _LanScopeOverrideASGI(app, client=("10.100.100.99", 54321), server_port=INTERNAL_API_PORT)
    server, thread, port = _start_uvicorn_server(wrapped)

    async def run():
        async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                started = time.monotonic()
                result = await session.call_tool(
                    "find_oss_reference", {"repo_root": "/srv/project", "sources": "all"})
                return result, time.monotonic() - started

    try:
        result, elapsed = asyncio.run(run())
    finally:
        _stop_uvicorn_server(server, thread)

    assert result.isError, result.content[0].text
    assert elapsed < PRIVATE_SLOW_S / 2, f"waited {elapsed:.2f}s for the private leg"
