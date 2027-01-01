"""
数据库连接管理
"""
from sqlalchemy import create_engine, event, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from contextlib import contextmanager
from pathlib import Path
import threading
import time

from config import settings

DB_PATH = Path(settings.data_dir) / "db" / "retrieval.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False, "timeout": 30},
    echo=False
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, connection_record):
    """Ensure SQLite enforces foreign keys and recursive triggers for every connection.

    ``recursive_triggers=ON`` ensures ``INSERT OR REPLACE`` over an existing key fires
    ``AFTER DELETE`` triggers before ``AFTER INSERT``, keeping ``table_row_counts`` exact.
    """
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA recursive_triggers=ON")
    finally:
        cursor.close()

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False,
)
Base = declarative_base()


def get_db():
    """获取数据库会话（用于FastAPI依赖注入）"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_session():
    """获取数据库会话（用于非FastAPI场景）"""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db():
    """初始化数据库表"""
    from core.db import models
    Base.metadata.create_all(bind=engine)
    _apply_idempotent_migrations()
    cleanup_orphan_runtime_rows()


# Indexes of read paths (search-time path selection, scope spellings, the inventory summary)
# that create_all() cannot add to an existing table; installed by _apply_idempotent_migrations.
_CATALOG_READ_INDEXES = frozenset({
    "ix_index_catalog_code_scope_path",
    "ix_index_catalog_code_path_lookup",
    "ix_index_catalog_code_scope_lower_path",
    "ix_index_catalog_code_odd_path",
    "ix_index_catalog_code_odd_path_any_scope",
    "ix_index_catalog_live_project_fold",
    "ix_index_catalog_live_odd_project",
    "ix_index_catalog_live_summary",
})


def _apply_idempotent_migrations() -> None:
    """Schema patches that create_all() can't apply to pre-existing tables.

    SQLite has no native IF NOT EXISTS for ADD COLUMN, so we probe via
    PRAGMA table_info and add what's missing. Each migration is its own
    (table, column, ddl) triple — safe to re-run.
    """
    migrations = [
        ("crawl_records", "status_code", "INTEGER"),
        ("crawl_records", "retry_count", "INTEGER"),
        ("crawl_records", "crawl_time", "REAL"),
        ("crawl_records", "proxy_used", "VARCHAR(500)"),
        ("public_code_sources", "default_ref", "VARCHAR(255) NOT NULL DEFAULT 'HEAD'"),
        ("public_code_sources", "proxy_profile", "VARCHAR(100)"),
        ("public_code_sources", "credential_profile", "VARCHAR(100)"),
        ("public_code_sources", "language_overrides", "JSON NOT NULL DEFAULT '{}'"),
        ("public_code_sources", "source_origin", "VARCHAR(32) NOT NULL DEFAULT 'bootstrap'"),
        ("public_code_sources", "created_by_user_id", "VARCHAR(255)"),
        ("public_code_revisions", "cleanup_pending", "BOOLEAN NOT NULL DEFAULT 0"),
        ("tasks", "owner_user_id", "VARCHAR(255)"),
        ("papers", "source_version", "VARCHAR(32)"),
        ("papers", "withdrawn", "BOOLEAN NOT NULL DEFAULT 0"),
        ("papers", "withdrawn_at", "VARCHAR(40)"),
        ("papers", "full_text_source", "VARCHAR(16)"),
        # NULL default, no backfill: an existing file is "not known to have changed".
        ("index_catalog", "content_changed_at", "DATETIME"),
        ("playbook_bullets", "anti_pattern", "VARCHAR(500)"),
        ("playbook_bullets", "applies_to", "VARCHAR(500)"),
    ]
    with engine.begin() as conn:
        # Ensure additive tables exist BEFORE the ALTER TABLE pass so a legacy DB
        # missing a newer table (e.g. playbook_bullets) never fails ALTER TABLE.
        from core.db.models import (
            CodeCloneDriftHistory,
            CodeDuplicatePair,
            CodeFileSnapshot,
            CodeMistakeAlertHistory,
            CodeScopeAnalysis,
            PlaybookBullet,
            ResearchRadarHit,
            ResearchRadarRun,
            ResearchRadarWatch,
        )
        for model in (
            CodeScopeAnalysis,
            CodeDuplicatePair,
            CodeFileSnapshot,
            CodeCloneDriftHistory,
            CodeMistakeAlertHistory,
            PlaybookBullet,
            ResearchRadarWatch,
            ResearchRadarRun,
            ResearchRadarHit,
        ):
            model.__table__.create(conn, checkfirst=True)
        for table, column, ddl in migrations:
            cols = {row[1] for row in conn.execute(
                text(f"PRAGMA table_info({table})")
            ).fetchall()}
            if cols and column not in cols:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS "
            "ix_public_code_revisions_cleanup_pending "
            "ON public_code_revisions(cleanup_pending)"
        ))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_tasks_owner_user_id "
            "ON tasks(owner_user_id)"
        ))
        # index_catalog read paths that must not scan every file row of an owner/scope
        # (core/db/models.py::IndexCatalog); create_all() never adds indexes to an
        # existing table, so a deployed DB gets them here, before the code that uses them.
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_index_catalog_owner_projects "
            "ON index_catalog(owner_user_id, host, project, root_dir, kind, deleted_at)"
        ))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_index_catalog_scope_lower_path "
            "ON index_catalog(owner_user_id, host, project, lower(rel_path))"
        ))
        # Search-time path ranges (IndexCatalogRepository.matching_code_paths) and scope
        # spellings (IndexCatalogRepository.project_spellings). Built from the model's own
        # Index objects so a partial index's WHERE is spelled once and queries can repeat
        # it verbatim; installed before the code that depends on them.
        from sqlalchemy.schema import CreateIndex
        from core.db.models import IndexCatalog
        for index in IndexCatalog.__table__.indexes:
            if index.name in _CATALOG_READ_INDEXES:
                conn.execute(CreateIndex(index, if_not_exists=True))
        tables = {row[0] for row in conn.execute(
            text("SELECT name FROM sqlite_master WHERE type='table'")
        ).fetchall()}
        if "index_scope_policies" in tables:
            # Automatic indexing runs at most once per 5 minutes per scope (2026-11-15);
            # policies stored with the old default of 10 are raised to that floor.
            conn.execute(text(
                "UPDATE index_scope_policies SET min_check_interval_s = 300 "
                "WHERE min_check_interval_s < 300"
            ))
        if "journal_entries" in tables:
            from core.db.models import JournalEntry
            for index in JournalEntry.__table__.indexes:
                if index.name in {
                    "ix_journal_entries_project_kind",
                    "ix_journal_entries_project_live_created",
                }:
                    conn.execute(CreateIndex(index, if_not_exists=True))
        if "papers" in tables:
            from core.db.models import Paper
            for index in Paper.__table__.indexes:
                if index.name == "ix_papers_withdrawn_paper_id":
                    conn.execute(CreateIndex(index, if_not_exists=True))
        if "journal_projects" in tables:
            conn.execute(text("DROP INDEX IF EXISTS ix_journal_projects_slug"))
            conn.execute(text(
                "CREATE UNIQUE INDEX IF NOT EXISTS "
                "ux_journal_projects_owner_slug "
                "ON journal_projects(owner_user_id, slug)"
            ))
    _ensure_maintained_counts_and_versions()


_COUNTED_TABLES: tuple[str, ...] = ("chunks", "papers", "documents")
_VERSIONED_TABLES: tuple[str, ...] = ("index_catalog",)
_VERSION_SEED_LOCK = threading.Lock()
_LAST_VERSION_SEED: int = 0


def _next_version_seed() -> int:
    """Strictly increasing 64-bit seed immune to Windows coarse clock ticks."""
    global _LAST_VERSION_SEED
    with _VERSION_SEED_LOCK:
        candidate = max(int(time.time_ns()), _LAST_VERSION_SEED + 10_000_000)
        _LAST_VERSION_SEED = candidate
        return candidate


def _row_count_trigger_names(table: str) -> tuple[str, str]:
    return (f"trg_row_counts_{table}_ai", f"trg_row_counts_{table}_ad")


def _version_trigger_names(table: str) -> tuple[str, str, str]:
    return (
        f"trg_table_versions_{table}_ai",
        f"trg_table_versions_{table}_au",
        f"trg_table_versions_{table}_ad",
    )


def _exec_driver(conn, sql: str, params: tuple = ()):
    """Execute raw SQL with positional ``?`` params on sqlite3, SQLAlchemy Connection, or Session."""
    if hasattr(conn, "exec_driver_sql"):
        return conn.exec_driver_sql(sql, params)
    if hasattr(conn, "connection") and callable(conn.connection):
        return conn.connection().exec_driver_sql(sql, params)
    return conn.execute(sql, params)


def _ensure_maintained_counts_and_versions() -> None:
    """Install ACID trigger-maintained ``table_row_counts`` and ``table_versions`` atomically.

    Fast read-only path (<1 ms, zero write lock) when all tables, rows, and triggers are
    already installed. On first install or after a table rebuild that dropped triggers,
    runs inside one explicit ``BEGIN IMMEDIATE`` raw transaction so concurrent writers
    cannot sneak in between trigger creation and ``COUNT(*)`` seeding.
    """
    with engine.connect() as conn:
        present_tables = {
            row[0] for row in conn.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        existing_triggers = {
            (row[0], row[1]) for row in conn.exec_driver_sql(
                "SELECT tbl_name, name FROM sqlite_master WHERE type='trigger'"
            ).fetchall()
        }
        counted_present = [t for t in _COUNTED_TABLES if t in present_tables]
        versioned_present = [t for t in _VERSIONED_TABLES if t in present_tables]
        if not counted_present and not versioned_present:
            return

        existing_count_rows: set[str] = set()
        if "table_row_counts" in present_tables:
            existing_count_rows = {
                row[0] for row in conn.exec_driver_sql(
                    "SELECT table_name FROM table_row_counts"
                ).fetchall()
            }
        existing_version_rows: set[str] = set()
        if "table_versions" in present_tables:
            existing_version_rows = {
                row[0] for row in conn.exec_driver_sql(
                    "SELECT table_name FROM table_versions"
                ).fetchall()
            }

    counted_todo = [
        t for t in counted_present
        if (
            "table_row_counts" not in present_tables
            or t not in existing_count_rows
            or not {(t, name) for name in _row_count_trigger_names(t)}.issubset(existing_triggers)
        )
    ]
    versioned_todo = [
        t for t in versioned_present
        if (
            "table_versions" not in present_tables
            or t not in existing_version_rows
            or not {(t, name) for name in _version_trigger_names(t)}.issubset(existing_triggers)
        )
    ]
    if not counted_todo and not versioned_todo:
        return

    raw = engine.raw_connection()
    dbapi = raw.driver_connection if hasattr(raw, "driver_connection") else raw.connection
    old_iso = getattr(dbapi, "isolation_level", None)
    in_tx = False
    try:
        if getattr(dbapi, "in_transaction", False):
            dbapi.rollback()
        dbapi.isolation_level = None
        cur = dbapi.cursor()
        try:
            cur.execute("BEGIN IMMEDIATE")
            in_tx = True

            if counted_todo:
                cur.execute(
                    "CREATE TABLE IF NOT EXISTS table_row_counts ("
                    "table_name TEXT PRIMARY KEY, "
                    "row_count INTEGER NOT NULL)"
                )
                for table in counted_todo:
                    t_ai, t_ad = _row_count_trigger_names(table)
                    # DROP first so a trigger stranded on a renamed backup table is repaired.
                    cur.execute(f"DROP TRIGGER IF EXISTS {t_ai}")
                    cur.execute(
                        f"CREATE TRIGGER {t_ai} "
                        f"AFTER INSERT ON {table} BEGIN "
                        f"UPDATE table_row_counts SET row_count = row_count + 1 "
                        f"WHERE table_name = '{table}'; END"
                    )
                    cur.execute(f"DROP TRIGGER IF EXISTS {t_ad}")
                    cur.execute(
                        f"CREATE TRIGGER {t_ad} "
                        f"AFTER DELETE ON {table} BEGIN "
                        f"UPDATE table_row_counts SET row_count = row_count - 1 "
                        f"WHERE table_name = '{table}'; END"
                    )
                    cur.execute(
                        "INSERT OR REPLACE INTO table_row_counts (table_name, row_count) "
                        f"SELECT ?, COUNT(*) FROM {table}",
                        (table,),
                    )

            if versioned_todo:
                cur.execute(
                    "CREATE TABLE IF NOT EXISTS table_versions ("
                    "table_name TEXT PRIMARY KEY, "
                    "version INTEGER NOT NULL)"
                )
                for table in versioned_todo:
                    t_ai, t_au, t_ad = _version_trigger_names(table)
                    cur.execute(f"DROP TRIGGER IF EXISTS {t_ai}")
                    cur.execute(
                        f"CREATE TRIGGER {t_ai} "
                        f"AFTER INSERT ON {table} BEGIN "
                        f"UPDATE table_versions SET version = version + 1 "
                        f"WHERE table_name = '{table}'; END"
                    )
                    cur.execute(f"DROP TRIGGER IF EXISTS {t_au}")
                    cur.execute(
                        f"CREATE TRIGGER {t_au} "
                        f"AFTER UPDATE ON {table} BEGIN "
                        f"UPDATE table_versions SET version = version + 1 "
                        f"WHERE table_name = '{table}'; END"
                    )
                    cur.execute(f"DROP TRIGGER IF EXISTS {t_ad}")
                    cur.execute(
                        f"CREATE TRIGGER {t_ad} "
                        f"AFTER DELETE ON {table} BEGIN "
                        f"UPDATE table_versions SET version = version + 1 "
                        f"WHERE table_name = '{table}'; END"
                    )
                    # Seed with a strictly increasing nanosecond epoch (never 1/2) so a
                    # deleted/re-created table_versions row cannot repeat an earlier version.
                    seed_ver = _next_version_seed()
                    cur.execute(
                        "INSERT OR IGNORE INTO table_versions (table_name, version) VALUES (?, ?)",
                        (table, seed_ver),
                    )
                    cur.execute(
                        "UPDATE table_versions SET version = MAX(version + 1, ?) "
                        "WHERE table_name = ?",
                        (seed_ver + 1, table),
                    )

            cur.execute("COMMIT")
            in_tx = False
        except BaseException:
            if in_tx:
                try:
                    cur.execute("ROLLBACK")
                except Exception:
                    pass
            raise
        finally:
            cur.close()
    finally:
        try:
            dbapi.isolation_level = old_iso
        except Exception:
            pass
        raw.close()


def read_maintained_row_counts(
    conn,
    tables: tuple[str, ...] = _COUNTED_TABLES,
) -> dict[str, int]:
    """Return exact row counts for ``tables`` via ``table_row_counts`` when trusted.

    A maintained count is trusted for table ``t`` ONLY when ``table_row_counts`` exists,
    holds a row for ``t``, AND both ``AFTER INSERT`` and ``AFTER DELETE`` triggers are
    currently attached to ``t`` in ``sqlite_master``. Any table failing that check falls
    back cleanly to ``SELECT COUNT(*) FROM t`` (e.g., unmigrated test DBs or a table
    rebuilt by an offline migration script before restart).
    """
    requested = tuple(tables)
    if not requested:
        return {}
    maintained: dict[str, int] = {}
    has_table = _exec_driver(
        conn,
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'table_row_counts'",
    ).fetchone()
    if has_table is not None:
        trig_needed: dict[str, set[str]] = {
            t: set(_row_count_trigger_names(t)) for t in requested
        }
        all_trigs = tuple(name for names in trig_needed.values() for name in names)
        ph_tbl = ",".join("?" * len(requested))
        ph_trg = ",".join("?" * len(all_trigs))
        present_trigs: dict[str, set[str]] = {}
        for tbl_name, trg_name in _exec_driver(
            conn,
            f"SELECT tbl_name, name FROM sqlite_master "
            f"WHERE type = 'trigger' AND tbl_name IN ({ph_tbl}) AND name IN ({ph_trg})",
            requested + all_trigs,
        ).fetchall():
            present_trigs.setdefault(tbl_name, set()).add(trg_name)

        trusted = [t for t in requested if trig_needed[t].issubset(present_trigs.get(t, set()))]
        if trusted:
            ph_ok = ",".join("?" * len(trusted))
            for tbl_name, cnt in _exec_driver(
                conn,
                f"SELECT table_name, row_count FROM table_row_counts WHERE table_name IN ({ph_ok})",
                tuple(trusted),
            ).fetchall():
                maintained[tbl_name] = int(cnt)

    result: dict[str, int] = {}
    for table in requested:
        if table in maintained:
            result[table] = maintained[table]
        else:
            quoted = table.replace('"', '""')
            row = _exec_driver(conn, f'SELECT COUNT(*) FROM "{quoted}"').fetchone()
            result[table] = int(row[0] or 0) if row is not None else 0
    return result


def read_table_version(conn, table_name: str) -> int | None:
    """Return the ACID trigger-maintained version of ``table_name``, or None if untracked.

    Uses bound parameters exclusively so query-plan capture hooks filtering on literal
    table names do not misclassify this probe.
    """
    has_table = _exec_driver(
        conn,
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        ("table_versions",),
    ).fetchone()
    if has_table is None:
        return None
    trigs = _version_trigger_names(table_name)
    cnt_row = _exec_driver(
        conn,
        "SELECT COUNT(*) FROM sqlite_master "
        "WHERE type = 'trigger' AND tbl_name = ? AND name IN (?, ?, ?)",
        (table_name, *trigs),
    ).fetchone()
    if cnt_row is None or int(cnt_row[0] or 0) < len(trigs):
        return None
    row = _exec_driver(
        conn,
        "SELECT version FROM table_versions WHERE table_name = ?",
        (table_name,),
    ).fetchone()
    return int(row[0]) if row is not None else None


def cleanup_orphan_runtime_rows() -> None:
    """Remove dangling task runtime rows left behind by earlier non-cascading deletes."""
    statements = [
        "DELETE FROM task_events WHERE task_id NOT IN (SELECT id FROM tasks)",
        "DELETE FROM task_resource_samples WHERE task_id NOT IN (SELECT id FROM tasks)",
        "DELETE FROM task_workflow_edges WHERE task_id NOT IN (SELECT id FROM tasks)",
        "DELETE FROM task_subtasks WHERE task_id NOT IN (SELECT id FROM tasks)",
        "DELETE FROM crawl_records WHERE task_id IS NOT NULL AND task_id NOT IN (SELECT id FROM tasks)",
        "DELETE FROM task_events WHERE subtask_id IS NOT NULL AND subtask_id NOT IN (SELECT id FROM task_subtasks)",
        "DELETE FROM task_resource_samples WHERE subtask_id IS NOT NULL AND subtask_id NOT IN (SELECT id FROM task_subtasks)",
    ]

    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))
