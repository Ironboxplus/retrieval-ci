"""arXiv PDF-fallback month-slice pipeline (options.pdf_fallback=True).

Real SQLite (both the application DB and HarvestStore), real files/hardlinks on disk,
and real preindex execution. Covers the full flow for 2026 no_html / convert_rejected
papers: manifest freeze + local PDF seeding -> cfscan fetch (with slice-key year) ->
volume receive -> PVL extract path sync -> SQL preindex (4-digit year, preprint tier).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app.services.pipeline import arxiv_stages, stages
from app.services.pipeline.arxiv_stages import ArxivStageContext, build_arxiv_pipeline
from app.services.pipeline.store import TaskStore
from core.db.models import Document as DBDocument, Paper as DBPaper, SourceType
from pipeline.openlist_reader import VolumeNotFound
from pipeline.paper_crawler.arxiv_corpus import DELTA_KEY, LEGACY_SLICE, paper_id_for
from pipeline.paper_crawler.arxiv_html import ArxivRawRecord, HarvestStore, pdf_path
from tests.sqlite_task_db import make_session_factory

REPO = Path(__file__).resolve().parents[1]
VALID_PDF = b"%PDF-1.4\n" + b"% valid arXiv pdf body line\n" * 60 + b"%%EOF\n"


def _raw(
    arxiv_id: str,
    *,
    first_date: str = "2026-01-02T00:00:00+00:00",
    latest_date: str = "2026-01-05T00:00:00+00:00",
    version: str = "v1",
    withdrawn: bool = False,
) -> ArxivRawRecord:
    return ArxivRawRecord(
        arxiv_id=arxiv_id,
        datestamp="2026-01-06",
        categories="cs.LG",
        title=f"Title for {arxiv_id}",
        authors="Alice Smith and Bob Jones",
        abstract="An abstract describing the paper.",
        comments=None,
        license=None,
        latest_version=version,
        latest_version_date=latest_date,
        first_version_date=first_date,
        latest_size="0kb" if withdrawn else "120kb",
        content_version=version,
        content_version_date=latest_date,
        withdrawn=withdrawn,
    )


def _seed_sql_paper(db, arxiv_id: str) -> None:
    doc = DBDocument(title=f"Title {arxiv_id}", source="s", source_type=SourceType.paper)
    db.add(doc)
    db.flush()
    db.add(DBPaper(
        paper_id=paper_id_for(arxiv_id),
        doc_id=doc.id,
        title=f"Title {arxiv_id}",
        venue="arXiv",
        year=2026,
        venue_tier="preprint",
        arxiv_id=arxiv_id,
    ))


def _make_ctx(tmp_path: Path, store: TaskStore, *, year: int = 202601, task_id: int = 11, **options) -> ArxivStageContext:
    return ArxivStageContext(
        venue="arXiv",
        year=year,
        store=store,
        task_id=task_id,
        project_root=REPO,
        corpus_root=tmp_path / "corpus",
        harvest_root=tmp_path / "harvest",
        options={"pdf_fallback": True, **options},
    )


def _seed_harvest(harvest_root: Path, factory) -> None:
    store = HarvestStore(harvest_root / "arxiv_cs.sqlite3")
    try:
        store.upsert([
            _raw("2601.00001", first_date="2025-12-31T23:00:00+00:00"),
            _raw("2601.00002", first_date="2026-01-02T10:00:00+00:00"),
            _raw("2601.00003", first_date="2026-01-03T10:00:00+00:00"),
            _raw("2601.00004", withdrawn=True),
            _raw("2601.00005"),
            _raw("2601.00006"),
        ])
        store.mark("2601.00001", "no_html", error="HTTP 404")
        store.mark("2601.00002", "no_html", error="HTTP 404")
        store.mark("2601.00003", "ok", html_version="v1")
        store.mark_convert([("2601.00003", "rejected", "v1", "no body paragraphs")])
        store.mark("2601.00004", "no_html", error="HTTP 404")
        store.mark("2601.00005", "no_html", error="HTTP 404")
        store.mark("2601.00006", "ok", html_version="v1")
        store.mark_convert([("2601.00006", "ok", "v1", None)])
    finally:
        store.close()
    # 2601.00001 already has a valid PDF on .88 from the earlier harvest archive.
    p1 = pdf_path(harvest_root, "2601.00001")
    p1.parent.mkdir(parents=True, exist_ok=True)
    p1.write_bytes(VALID_PDF)
    # 2601.00005 is already indexed in retrieval.db.
    with factory() as db:
        _seed_sql_paper(db, "2601.00005")


def test_pdf_fallback_option_validation_paths_and_pipeline_stages(tmp_path):
    store = TaskStore(make_session_factory(tmp_path / "app.db"))

    # Refused on delta and batch keys, or negative limit.
    with pytest.raises(ValueError, match="pdf_fallback"):
        _make_ctx(tmp_path, store, year=DELTA_KEY)
    with pytest.raises(ValueError, match="pdf_fallback"):
        _make_ctx(tmp_path, store, year=20260100)
    with pytest.raises(ValueError, match="limit"):
        _make_ctx(tmp_path, store, year=202601, limit=-1)

    # Accepted on month slice and legacy slice.
    assert _make_ctx(tmp_path, store, year=LEGACY_SLICE).is_pdf_fallback is True
    ctx = _make_ctx(tmp_path, store, year=202601)
    assert ctx.is_pdf_fallback is True
    assert ctx.manifest_path == tmp_path / "corpus" / "manifests" / "arxiv_pdf_202601.json"
    assert ctx.pdf_dir == tmp_path / "corpus" / "pdf" / "arxiv" / "202601"
    assert ctx.local_md_dir == tmp_path / "corpus" / "markdown" / "arxiv_pdf" / "202601"

    specs = build_arxiv_pipeline(ctx)
    assert [s.key for s in specs] == ["fetch", "download", "extract", "preindex", "embed", "ingest", "cleanup"]
    extract_spec = next(s for s in specs if s.key == "extract")
    assert extract_spec.resource_key == "gpu-local"

    # Canary limit isolates working dirs so a 1-paper smoke never processes a full month dir.
    canary = _make_ctx(tmp_path, store, year=202601, task_id=99, limit=1)
    assert canary.manifest_path == tmp_path / "corpus" / "manifests" / "arxiv_pdf_202601_canary_99.json"
    assert canary.pdf_dir == tmp_path / "corpus" / "pdf" / "arxiv" / "202601_canary_99"
    assert canary.local_md_dir == tmp_path / "corpus" / "markdown" / "arxiv_pdf" / "202601_canary_99"


def test_prepare_pdf_fallback_slice_selects_missing_papers_and_seeds_local_pdfs(tmp_path):
    factory = make_session_factory(tmp_path / "app.db")
    store = TaskStore(factory)
    _seed_harvest(tmp_path / "harvest", factory)

    ctx = _make_ctx(tmp_path, store, year=202601)
    lines: list[str] = []
    summary = arxiv_stages.prepare_pdf_fallback_slice(ctx, lines.append, session_factory=factory)

    records = ctx.manifest_slice()
    assert [r["paper_id"] for r in records] == ["arxiv-2601.00001", "arxiv-2601.00002", "arxiv-2601.00003"]
    by_id = {r["paper_id"]: r for r in records}
    assert by_id["arxiv-2601.00001"]["year"] == 2025
    assert by_id["arxiv-2601.00002"]["year"] == 2026
    assert by_id["arxiv-2601.00001"]["conference"] == "arXiv"
    assert by_id["arxiv-2601.00001"]["venue_tier"] == "preprint"
    assert by_id["arxiv-2601.00001"]["track_type"] == "preprint"
    assert by_id["arxiv-2601.00001"]["source_name"] == "arxiv_pdf"
    assert by_id["arxiv-2601.00001"]["pdf_url"] == "https://export.arxiv.org/pdf/2601.00001"
    assert by_id["arxiv-2601.00001"].get("full_text_source") is None
    assert (ctx.pdf_dir / "arxiv-2601.00001.pdf").read_bytes() == VALID_PDF
    assert ctx.pdf_count() == 1
    assert summary["total"] == 3 and summary["seeded"] == 1

    # Idempotent on retry: manifest stays frozen even if 2601.00002 enters SQL later.
    with factory() as db:
        _seed_sql_paper(db, "2601.00002")
    arxiv_stages.prepare_pdf_fallback_slice(ctx, lines.append, session_factory=factory)
    assert [r["paper_id"] for r in ctx.manifest_slice()] == ["arxiv-2601.00001", "arxiv-2601.00002", "arxiv-2601.00003"]

    # Canary limit=1 selects only the first sorted missing paper.
    canary = _make_ctx(tmp_path, store, year=202601, task_id=77, limit=1)
    arxiv_stages.prepare_pdf_fallback_slice(canary, lines.append, session_factory=factory)
    assert [r["paper_id"] for r in canary.manifest_slice()] == ["arxiv-2601.00001"]
    assert canary.pdf_count() == 1


def test_plan_fetch_uses_slice_key_year_for_cfscan_and_skips_seeded_local_pdfs(tmp_path):
    factory = make_session_factory(tmp_path / "app.db")
    store = TaskStore(factory)
    _seed_harvest(tmp_path / "harvest", factory)

    ctx = _make_ctx(tmp_path, store, year=202601)
    arxiv_stages.prepare_pdf_fallback_slice(ctx, lambda m: None, session_factory=factory)

    class _EmptyVolume:
        def list_files(self, path: str) -> dict[str, int]:
            raise VolumeNotFound(path)

    plan = stages.plan_fetch(ctx, _EmptyVolume())
    assert plan.total == 3
    assert plan.on_host == 1  # arxiv-2601.00001 seeded locally
    assert [r["paper_id"] for r in plan.to_send] == ["arxiv-2601.00002", "arxiv-2601.00003"]
    # cfscan buckets by slice key (202601), while the manifest retains true 4-digit years.
    assert all(r["year"] == 202601 for r in plan.to_send)
    assert {r["paper_id"]: r["year"] for r in ctx.manifest_slice()}["arxiv-2601.00001"] == 2025


def test_sync_extracted_paths_preindex_and_paper_count_clause(tmp_path):
    db_file = tmp_path / "app.db"
    factory = make_session_factory(db_file)
    store = TaskStore(factory)
    _seed_harvest(tmp_path / "harvest", factory)

    ctx = _make_ctx(tmp_path, store, year=202601, limit=2, task_id=55)
    arxiv_stages.prepare_pdf_fallback_slice(ctx, lambda m: None, session_factory=factory)
    # Place the second PDF + both extracted Markdowns as PVL worker would.
    (ctx.pdf_dir / "arxiv-2601.00002.pdf").write_bytes(VALID_PDF)
    ctx.local_md_dir.mkdir(parents=True, exist_ok=True)
    for pid in ("arxiv-2601.00001", "arxiv-2601.00002"):
        (ctx.local_md_dir / f"{pid}.md").write_text(
            f"# {pid}\n\n## Introduction\n\n" + ("Substantial extracted paper body paragraph. " * 20),
            encoding="utf-8",
        )

    logs: list[str] = []
    stages._sync_manifest_md_paths_local(ctx, logs.append)
    synced = {r["paper_id"]: r for r in ctx.manifest_slice()}
    assert synced["arxiv-2601.00001"]["markdown_path"] == str(ctx.local_md_dir / "arxiv-2601.00001.md")
    assert synced["arxiv-2601.00001"]["pdf_path"] == str(ctx.pdf_dir / "arxiv-2601.00001.pdf")
    assert synced["arxiv-2601.00001"]["year"] == 2025
    assert synced["arxiv-2601.00002"]["year"] == 2026

    # Before preindex: must count 0/2 (NOT the already-indexed HTML paper arxiv-2601.00005!).
    before = stages.preindex_probe(ctx, session_factory=factory)
    assert (before.done, before.total) == (0, 2)
    assert not stages.preindex_gate(ctx, session_factory=factory).ok

    # Run the real preindex script against this isolated SQLite DB.
    env = dict(os.environ, RETRIEVAL_DATA_DIR=str(tmp_path))
    # Point database.DB_PATH by placing DB at tmp_path/db/retrieval.db via symlink/copy or DATA_DIR.
    data_db = tmp_path / "db" / "retrieval.db"
    data_db.parent.mkdir(parents=True, exist_ok=True)
    factory_prod_shape = make_session_factory(data_db)
    with factory_prod_shape() as db:
        _seed_sql_paper(db, "2601.00005")

    cmd = stages.build_preindex_cmd(ctx)
    proc = subprocess.run(cmd, cwd=str(REPO), env={**env, "DATA_DIR": str(tmp_path)},
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    after = stages.preindex_probe(ctx, session_factory=factory_prod_shape)
    assert (after.done, after.total) == (2, 2)
    assert stages.preindex_gate(ctx, session_factory=factory_prod_shape).ok
    with factory_prod_shape() as db:
        p1 = db.get(DBPaper, "arxiv-2601.00001")
        p2 = db.get(DBPaper, "arxiv-2601.00002")
        assert p1 is not None and p1.venue == "arXiv" and p1.year == 2025 and p1.venue_tier == "preprint"
        assert p1.paper_source == "arxiv_pdf" and p1.full_text_source is None
        assert p1.pdf_path == str(ctx.pdf_dir / "arxiv-2601.00001.pdf")
        assert p1.txt_path == str(ctx.local_md_dir / "arxiv-2601.00001.md")
        assert p2 is not None and p2.year == 2026


def test_canary_volume_download_only_copies_manifest_stems(tmp_path):
    factory = make_session_factory(tmp_path / "app.db")
    store = TaskStore(factory)
    _seed_harvest(tmp_path / "harvest", factory)

    # Limit=1 canary on 2601 after removing local seed so it fetches from volume.
    pdf_path(tmp_path / "harvest", "2601.00001").unlink()
    canary = _make_ctx(tmp_path, store, year=202601, task_id=88, limit=1)

    class _FakeVolume:
        def __init__(self) -> None:
            self.fetched: list[str] = []

        def list_files(self, path: str) -> dict[str, int]:
            if path == "/cfs-tier1/arxiv/202601":
                return {
                    "arxiv-2601.00001.pdf": len(VALID_PDF),
                    "arxiv-2601.00002.pdf": len(VALID_PDF),
                    "arxiv-2601.00003.pdf": len(VALID_PDF),
                }
            raise VolumeNotFound(path)

        def fetch(self, src: str, dest: Path, *, size: int = 0) -> int:
            self.fetched.append(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(VALID_PDF)
            return len(VALID_PDF)

    vol = _FakeVolume()
    spec = arxiv_stages.make_arxiv_pdf_download_stage(canary, session_factory=factory, reader=vol)
    spec.run(canary, lambda m, level="info": None)

    assert [Path(p).name for p in vol.fetched] == ["arxiv-2601.00001.pdf"]
    assert sorted(p.name for p in canary.pdf_dir.glob("*.pdf")) == ["arxiv-2601.00001.pdf"]
    assert spec.gate(canary).ok
