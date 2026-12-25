"""The `arxiv_delta` schedule kind: the daily arXiv update.

A trigger starts one ingest_pipeline task for DELTA_KEY (arxiv_stages: enumerate,
download, convert, preindex, embed, ingest, cleanup). The task is the work; this
module only decides when to start one and what the schedule card shows. A run
still going when the next trigger fires (the first one catches up a backlog of
days) makes the new trigger a `skipped` tick naming it, via the same
per-(venue, year) guard every pipeline start goes through.

This host never downloads: the downloading host (cfscan) does, and the download stage imports the
packages it leaves in the 115 volume (``source``, "volume", is the only one).
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, Field

from app.services.pipeline.arxiv_stages import (
    DEFAULT_VOLUME,
    DOWNLOAD_MAX_ATTEMPTS,
    VOLUME_DEADLINE_HOURS,
    _DELTA_SQL_HIGH,
    _DELTA_SQL_LOW,
)
from app.services.scheduler.kinds import (
    FireResult,
    JobKind,
    Metric,
    RetryPolicy,
    ScheduleSeed,
    register_kind,
)
from core.cache import TOTAL_COUNT_TTL_SECONDS, stats_cache
from pipeline.paper_crawler.arxiv_corpus import DELTA_KEY, harvest_root, slice_sql
from pipeline.paper_crawler.arxiv_html import (
    CONTENT_VERSION_DATE_SQL,
    NO_HTML_RETRY_DAYS,
)

# Case-sensitive B-tree range for all `arxiv-*` paper_ids (ASCII '.' immediately follows '-').
_ARXIV_PREFIX_LOW = "arxiv-"
_ARXIV_PREFIX_HIGH = "arxiv."

KIND = "arxiv_delta"
SEED_KEY = "arxiv_delta_daily"


class ArxivDeltaParams(BaseModel):
    """What one run may be told; the form of the schedule's parameters in the UI."""

    html_concurrency: int = Field(3, ge=1, le=6, description="Parallel HTML downloads")
    no_html_retry_days: int = Field(
        NO_HTML_RETRY_DAYS, ge=0, le=14,
        description="Retry papers without HTML while their newest content is this many days old")
    limit: int = Field(0, ge=0, description="Download at most this many papers; 0 = all queued")
    source: Literal["volume"] = Field(
        "volume",
        description="volume: import the packages the downloading host (cfscan) left in the 115 volume "
                    "(this host never downloads)")
    receive_deadline_hours: float = Field(
        VOLUME_DEADLINE_HOURS, gt=0, le=48,
        description="volume: wait this long for a new package, then fail")
    volume: str = Field(DEFAULT_VOLUME, description="volume: the Cfs volume on this host's OpenList node")


def fire_arxiv_delta(params: ArxivDeltaParams, origin: dict) -> FireResult:
    from app.services.pipeline.service import get_pipeline_runner

    result = get_pipeline_runner().start_arxiv_delta(options=params.model_dump(), origin=origin)
    task_id = result.get("task_id")
    if result.get("status") == "started":
        return FireResult("enqueued", task_id)
    if result.get("status") == "conflict":
        return FireResult("skipped", task_id, f"already running #{task_id}")
    raise RuntimeError(f"arxiv delta did not start: {result}")


def _compute_arxiv_delta_metrics() -> list[Metric]:
    """Uncached gauge calculation; read-only against SQLite and the local harvest DB."""
    import core.db
    from core.db.models import Paper as DBPaper
    from sqlalchemy import func, text

    with core.db.get_db_session() as db:
        # Range bounds use the paper_id PK B-tree and cover 2026+ (including 2027+).
        corpus = db.query(func.count(DBPaper.paper_id)).filter(
            DBPaper.paper_id >= _DELTA_SQL_LOW,
            DBPaper.paper_id < _DELTA_SQL_HIGH,
        ).scalar()
        # Literal `withdrawn = 1` (not a bound parameter) lets SQLite match the partial
        # covering index `ix_papers_withdrawn_paper_id` instead of scanning the full table.
        withdrawn = db.query(func.count(DBPaper.paper_id)).filter(
            text("papers.withdrawn = 1"),
            DBPaper.paper_id >= _ARXIV_PREFIX_LOW,
            DBPaper.paper_id < _ARXIV_PREFIX_HIGH,
        ).scalar()
    watermark = queued = retryable = None
    db_file = harvest_root() / "arxiv_cs.sqlite3"
    if db_file.exists():
        where, params = slice_sql(DELTA_KEY)
        harvest = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
        try:
            row = harvest.execute("SELECT value FROM harvest_state WHERE key='oai_from'").fetchone()
            watermark = row[0] if row else None
            # Volume-receiving hosts before heartbeat->oai_from sync kept an older local
            # harvest_state.oai_from while volume_imports/volume_heartbeats advanced daily.
            has_volume_hb = harvest.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='volume_heartbeats'"
            ).fetchone()
            if has_volume_hb is not None:
                hb = harvest.execute(
                    "SELECT 1 FROM volume_heartbeats LIMIT 1"
                ).fetchone()
                if hb is not None:
                    max_ds = harvest.execute(
                        f"SELECT MAX(datestamp) FROM papers WHERE {where}", params
                    ).fetchone()[0]
                    candidates = [v for v in (watermark, max_ds) if isinstance(v, str) and v]
                    if candidates:
                        watermark = max(candidates)
            queued = harvest.execute(
                f"SELECT COUNT(*) FROM papers WHERE {where} AND (status='pending' OR (status='error' AND attempts < ?))",
                [*params, DOWNLOAD_MAX_ATTEMPTS]).fetchone()[0]
            since = (datetime.now(timezone.utc) - timedelta(days=NO_HTML_RETRY_DAYS)).isoformat()
            retryable = harvest.execute(
                f"SELECT COUNT(*) FROM papers WHERE {where} AND status='no_html' AND {CONTENT_VERSION_DATE_SQL} >= ?",
                [*params, since]).fetchone()[0]
        finally:
            harvest.close()
    return [
        Metric("OAI 水位", watermark, ""),
        Metric("待下载", queued, "篇"),
        Metric("HTML 待重试", retryable, "篇"),
        Metric("语料", corpus, "篇"),
        Metric("撤稿", withdrawn, "篇"),
    ]


def arxiv_delta_metrics() -> list[Metric]:
    """Gauges of the card, served from the shared stale-while-revalidate cache."""
    import core.db

    key = ("schedules.arxiv_delta_metrics", id(core.db.get_db_session), str(harvest_root()))
    return stats_cache.get(key, _compute_arxiv_delta_metrics, ttl=TOTAL_COUNT_TTL_SECONDS)


register_kind(JobKind(
    name=KIND,
    title="arXiv daily update",
    params_model=ArxivDeltaParams,
    fire=fire_arxiv_delta,
    # 05:00 missed by a stopped backend is still worth running within the day.
    default_misfire_grace_s=24 * 3600,
    retry=RetryPolicy(max_retries=2, base_delay_s=1800),
    status=arxiv_delta_metrics,
    defaults=(ScheduleSeed(
        key=SEED_KEY,
        title="arXiv daily update",
        trigger={"type": "daily", "time": "05:00", "timezone": "Asia/Shanghai"},
        params=ArxivDeltaParams().model_dump(),
    ),),
))
