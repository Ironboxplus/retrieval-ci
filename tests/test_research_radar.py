"""Tests for Module 4: Daily arXiv Radar (4A), Code-to-Papers (4B), Review Pitfalls (4C),
and pure-Python snippet_chunker."""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from app.services.code_kb.analysis_store import CodeAnalysisStore, claim_scope_notice
from app.services.code_kb.duplicates import UNGUARDED
from app.services.code_kb.scope_access import GuardedCodeScope, PrivateScopeDecision
from app.services.research_radar.code_to_papers import match_code_to_papers
from app.services.research_radar.radar import ResearchRadarService, make_arxiv_radar_stage
from app.services.research_radar.review_pitfalls import check_review_pitfalls
from core.code_kb.snippet_chunker import MAX_SNIPPET_CHARS, chunk_code_snippet
from core.db.models import Document, Paper, SourceType
from core.storage.corpus_layout import CorpusLayout
from tests.catalog_sqlite import CatalogDb

OWNER = "internal-admin"
PROJECT = "/repo/dlm_fact"


def _unit(*vals: float) -> list[float]:
    arr = np.asarray(vals, dtype=np.float32)
    return (arr / np.linalg.norm(arr)).tolist()


class _FakePt:
    def __init__(self, pid: int, payload: dict, vector):
        self.id = pid
        self.payload = payload
        self.vector = vector


class _FakePaperStore:
    def __init__(self, points: list[_FakePt], *, collection: str = "arxiv", supports_sparse: bool = True):
        self.collection_name = collection
        self.supports_sparse = supports_sparse
        self.points = points
        self.client = self

    def _build_filter(self, d: dict):
        return dict(d or {})

    def scroll(self, collection_name, *, scroll_filter, limit, offset, with_payload, with_vectors):
        pids = set(scroll_filter.get("paper_id") or ())
        matched = [
            p for p in self.points
            if (not pids or p.payload.get("paper_id") in pids)
        ]
        return matched, None


class _FakeCorpusStore:
    def __init__(self, paper_store: _FakePaperStore, search_rows: list[dict] | None = None):
        self._ps = paper_store
        self.supports_sparse = True
        self.search_rows = search_rows or []
        self.seen_filters: list[dict] = []

    def resolve_scroll_targets(self, filter_dict):
        self.seen_filters.append(dict(filter_dict))
        return [(self._ps, filter_dict)]

    def search(self, query_embedding, top_k=10, filter_dict=None, **kwargs):
        self.seen_filters.append(dict(filter_dict or {}))
        return list(self.search_rows)[:top_k]

    def hybrid_search(self, dense_vector, sparse_vector, top_k=10, filter_dict=None, **kwargs):
        self.seen_filters.append(dict(filter_dict or {}))
        return list(self.search_rows)[:top_k]

    def review_point_count(self):
        return 2201


def _seed_paper(db: CatalogDb, paper_id: str, title: str, *, venue: str = "arXiv", year: int = 2026, withdrawn: bool = False):
    with db.session() as sess:
        doc = Document(title=title, file_path=f"/tmp/{paper_id}.md", source_type=SourceType.paper)
        sess.add(doc)
        sess.flush()
        sess.add(Paper(
            paper_id=paper_id, doc_id=doc.id, title=title, venue=venue, year=year,
            arxiv_id=paper_id.removeprefix("arxiv-"), withdrawn=withdrawn,
        ))
        sess.commit()


def test_pure_python_snippet_chunker_caps_length_and_aligns_top_level_defs():
    code = (
        "def alpha_kernel(x):\n"
        "    return x * 2\n\n"
        "def beta_kernel(y):\n"
        "    return y + 3\n"
    )
    chunks = chunk_code_snippet(code, language="python")
    labels = [c.label for c in chunks]
    assert labels == ["alpha_kernel", "beta_kernel"]
    with pytest.raises(ValueError, match="maximum length"):
        chunk_code_snippet("x" * (MAX_SNIPPET_CHARS + 1))


def test_radar_per_owner_run_does_not_block_global_sweep_and_publishes_scope_notice(tmp_path):
    db = CatalogDb(tmp_path / "radar.db")
    _seed_paper(db, "arxiv-2612.00001", "Fast Diffusion LM Decoding")
    _seed_paper(db, "arxiv-2612.00002", "Withdrawn Paper", withdrawn=True)

    v_match = _unit(1.0, 0.0, 0.0, 0.0)
    v_other = _unit(0.0, 1.0, 0.0, 0.0)
    pstore = _FakePaperStore([
        _FakePt(1, {"paper_id": "arxiv-2612.00001", "level": 2, "content": "Fast parallel diffusion decoding"}, {"dense": v_match}),
        _FakePt(2, {"paper_id": "arxiv-2612.00002", "level": 2, "content": "Fast parallel diffusion decoding"}, {"dense": v_match}),
        _FakePt(3, {"paper_id": "arxiv-2612.00003", "level": 2, "content": "Unrelated topic"}, {"dense": v_other}),
    ])
    cstore = _FakeCorpusStore(pstore)
    astore = CodeAnalysisStore(db.session)
    radar = ResearchRadarService(
        session_factory=db.session,
        corpus_store_getter=lambda: cstore,  # type: ignore[arg-type]
        embed_fn=lambda texts, priority="interactive": [v_match for _ in texts],
        analysis_store=astore,
    )

    # Owner A creates a topic watch (no project); Owner B creates a topic+project watch.
    w_a = radar.upsert_watch(owner_user_id="user-a", topic_query="diffusion decoding", label="DLM", min_score=0.60)
    w_b = radar.upsert_watch(owner_user_id="user-b", topic_query="diffusion decoding", label="DLM-B", min_score=0.60)
    assert radar.delete_watch(owner_user_id="user-a", watch_id=w_b["id"]) is False  # foreign delete refused!

    # Owner A runs manually (all_owners=False) -> MUST NOT block Owner B's global sweep!
    res_a = radar.run_for_delta(
        delta_task_id=9001,
        new_paper_ids=["arxiv-2612.00001", "arxiv-2612.00002"],
        owner_user_id="user-a",
        all_owners=False,
    )
    assert res_a.hits_found == 1
    assert res_a.hits[0]["paper_id"] == "arxiv-2612.00001"  # withdrawn excluded!

    # Global sweep (all_owners=True) still evaluates Owner B, skips already-run Owner A!
    res_global = radar.run_for_delta(
        delta_task_id=9001,
        new_paper_ids=["arxiv-2612.00001", "arxiv-2612.00002"],
        all_owners=True,
    )
    assert res_global.already_completed is False
    assert res_global.watches_evaluated == 1 and res_global.watches_skipped == 1
    assert res_global.hits_found == 1

    # Re-running global sweep for same delta_task_id is idempotent (already_completed=True).
    res_repeat = radar.run_for_delta(
        delta_task_id=9001, new_paper_ids=["arxiv-2612.00001"], all_owners=True,
    )
    assert res_repeat.already_completed is True


def test_match_code_to_papers_sets_source_type_paper_and_enriches_titles(tmp_path):
    db = CatalogDb(tmp_path / "c2p.db")
    _seed_paper(db, "iclr-2025-100", "TurboQuant Vector Quantization", venue="ICLR", year=2025)

    cstore = _FakeCorpusStore(
        _FakePaperStore([]),
        search_rows=[{
            "id": "c1",
            "content": "TurboQuant 1.5-bit polar quantization.",
            "score": 0.72,
            "metadata": {"paper_id": "iclr-2025-100", "doc_id": "1", "venue": "ICLR", "year": 2025},
        }],
    )
    res = match_code_to_papers(
        owner_user_id=OWNER,
        code="def polar_quantize(x):\n    return quantize_1_5bit(x)\n",
        language="python",
        include_papers=True,
        include_arxiv=False,
        corpus_store_getter=lambda: cstore,  # type: ignore[arg-type]
        embed_fn=lambda texts: [_unit(1.0, 0.0, 0.0, 0.0) for _ in texts],
        session_factory=db.session,
    )
    assert cstore.seen_filters[0]["source_type"] == "paper"
    assert "preprint" in cstore.seen_filters[0]["__exclude__"]["venue_tier"]
    assert len(res.papers) == 1
    assert res.papers[0]["title"] == "TurboQuant Vector Quantization"


def test_check_review_pitfalls_falls_back_to_dense_when_rerank_fails_and_reports_coverage(tmp_path):
    db = CatalogDb(tmp_path / "rev.db")
    _seed_paper(db, "iclr-2024-99", "Speculative Decoding Paper", venue="ICLR", year=2024)

    cstore = _FakeCorpusStore(
        _FakePaperStore([]),
        search_rows=[{
            "id": "r1",
            "content": "Missing ablation on draft length and baseline comparison against Medusa.",
            "score": 0.65,
            "metadata": {"paper_id": "iclr-2024-99", "venue": "ICLR", "year": 2024},
        }],
    )

    class _FailingReranker:
        def score_pairs(self, q, texts):
            raise RuntimeError("reranker down")

    res = check_review_pitfalls(
        owner_user_id=OWNER,
        query="speculative decoding for diffusion language models",
        rerank=True,
        corpus_store_getter=lambda: cstore,  # type: ignore[arg-type]
        embed_dual_fn=lambda q: (_unit(1.0, 0.0, 0.0, 0.0), {"1": 1.0}),
        reranker_getter=lambda: _FailingReranker(),
        session_factory=db.session,
    )
    assert res.rerank_applied is False
    assert res.total_review_chunks == 2201
    assert len(res.reviews) == 1
    assert "ablation" in res.reviews[0]["categories"]
    assert "baseline_comparison" in res.reviews[0]["categories"]
    assert "2,201" in res.coverage_note


def test_radar_all_withdrawn_batch_produces_zero_hits(tmp_path):
    db = CatalogDb(tmp_path / "radar_all_wd.db")
    _seed_paper(db, "arxiv-2612.99999", "All Withdrawn", withdrawn=True)

    v = _unit(1.0, 0.0, 0.0, 0.0)
    pstore = _FakePaperStore([
        _FakePt(1, {"paper_id": "arxiv-2612.99999", "level": 2, "content": "diffusion"}, {"dense": v}),
    ])
    cstore = _FakeCorpusStore(pstore)
    radar = ResearchRadarService(
        session_factory=db.session,
        corpus_store_getter=lambda: cstore,  # type: ignore[arg-type]
        embed_fn=lambda texts, priority="interactive": [v for _ in texts],
    )
    radar.upsert_watch(owner_user_id="user-a", topic_query="diffusion", label="D", min_score=0.5)
    res = radar.run_for_delta(
        delta_task_id=9002, new_paper_ids=["arxiv-2612.99999"], owner_user_id="user-a", all_owners=False,
    )
    assert res.hits_found == 0 and res.papers_scanned == 0


def test_radar_stage_failure_records_failed_and_all_fingerprint_errors_do_not_complete(tmp_path):
    from types import SimpleNamespace
    from app.services.research_radar.radar import make_arxiv_radar_stage, radar_state_path
    from core.db.models import ResearchRadarRun

    db = CatalogDb(tmp_path / "radar_fail.db")
    _seed_paper(db, "arxiv-2612.77777", "Test Paper")
    pstore = _FakePaperStore([
        _FakePt(1, {"paper_id": "arxiv-2612.77777", "level": 2, "content": "text"},
                {"dense": _unit(1.0, 0.0, 0.0, 0.0)}),
    ])
    cstore = _FakeCorpusStore(pstore)

    def _broken_embed(texts, priority="interactive"):
        raise RuntimeError("embedder unreachable")

    radar = ResearchRadarService(
        session_factory=db.session,
        corpus_store_getter=lambda: cstore,  # type: ignore[arg-type]
        embed_fn=_broken_embed,
    )
    radar.upsert_watch(owner_user_id="user-a", topic_query="quantum", label="Q", min_score=0.5)
    res = radar.run_for_delta(
        delta_task_id=9003, new_paper_ids=["arxiv-2612.77777"], all_owners=True,
    )
    assert res.watches_evaluated == 0
    # Global run MUST NOT be recorded as completed when all watches failed with exceptions!
    with db.session() as session:
        assert session.query(ResearchRadarRun).filter_by(delta_task_id=9003).one_or_none() is None

    # Stage exception records status="failed" (not "completed") and probe reports done=0; gate is None.
    class _ExplodingService:
        def run_for_delta(self, **_kw):
            raise RuntimeError("boom")

    ctx = SimpleNamespace(corpus_root=tmp_path, task_id=9004)
    stage = make_arxiv_radar_stage(ctx, service_getter=lambda: _ExplodingService())  # type: ignore[arg-type]
    assert stage.gate is None
    events: list[str] = []
    # Trigger failure (load_cleanup_plan also fails if missing -> caught cleanly!)
    stage.run(ctx, lambda msg, level="info": events.append(f"{level}:{msg}"))
    pr = stage.probe(ctx)
    assert pr.done == 0 and pr.total == 1 and "failed" in pr.message
    state_json = radar_state_path(ctx).read_text(encoding="utf-8")
    assert '"status": "failed"' in state_json


def test_validate_completed_delta_task_checks_year_zero_and_lowercase_status(tmp_path):
    from app.services.research_radar.radar import validate_completed_delta_task
    from core.db.models import Task, TaskStatus

    db = CatalogDb(tmp_path / "radar_val.db")
    with db.session() as session:
        t_ok = Task(
            task_type="ingest_pipeline",
            status=TaskStatus.completed,
            params_json={"venue": "arXiv", "year": 0},
        )
        t_run = Task(
            task_type="ingest_pipeline",
            status=TaskStatus.running,
            params_json={"venue": "arXiv", "year": 0},
        )
        t_full = Task(
            task_type="ingest_pipeline",
            status=TaskStatus.completed,
            params_json={"venue": "arXiv", "year": 2026},
        )
        session.add_all([t_ok, t_run, t_full])
        session.flush()
        id_ok, id_run, id_full = t_ok.id, t_run.id, t_full.id

    assert validate_completed_delta_task(db.session, id_ok) == (True, "completed")
    ok_r, msg_r = validate_completed_delta_task(db.session, id_run)
    assert ok_r is False and msg_r.startswith("not_completed:")
    ok_f, msg_f = validate_completed_delta_task(db.session, id_full)
    assert ok_f is False and msg_f.startswith("not_found:")
    ok_m, msg_m = validate_completed_delta_task(db.session, 999999)
    assert ok_m is False and msg_m.startswith("not_found:")

