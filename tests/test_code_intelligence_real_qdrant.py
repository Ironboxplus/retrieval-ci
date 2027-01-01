"""Real-Qdrant + real-SQLite integration tests for the Code & Research Intelligence Suite.

Verifies that real Qdrant filters (``owner_user_id``, ``project``, ``path``, ``level``,
and ``__exclude__={"withdrawn": True}``) execute cleanly on an isolated loopback Qdrant
instance using test-private scratch collection names with unconditional drop-then-create
(AGENTS.md §3 — never touches production collections).

Skipped cleanly unless Qdrant is reachable on ``http://127.0.0.1:6333``.
"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http import models as qmodels  # noqa: E402

from app.services.code_kb.analysis_store import CodeAnalysisStore, StoredPair  # noqa: E402
from app.services.code_kb.clone_drift import detect_clone_drift  # noqa: E402
from app.services.code_kb.duplicates import UNGUARDED  # noqa: E402
from app.services.code_kb.scope_access import GuardedCodeScope, PrivateScopeDecision  # noqa: E402
from app.services.code_kb.test_gaps import find_untested_code  # noqa: E402
from app.services.code_kb.vector_store import CodeVectorStore  # noqa: E402
from app.services.research_radar.radar import ResearchRadarService  # noqa: E402
from core.code_kb.vector_records import CodeChunkVectorRecord  # noqa: E402
from core.db.models import Paper  # noqa: E402
from core.storage.corpus_store import CorpusStore  # noqa: E402
from core.storage.qdrant_store import QdrantStore  # noqa: E402
from tests.catalog_sqlite import CatalogDb  # noqa: E402

LOCAL_URL = "http://127.0.0.1:6333"
CODE_COL = "code_chunks_intel_real_test"
PAPER_COL = "papers_intel_radar_real_test"
DIM = 8
OWNER = "intel-real-owner"
PROJECT = "/intel-real-repo"
NOW = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
E = [[1.0 if i == j else 0.0 for i in range(DIM)] for j in range(DIM)]


def _loopback_client() -> QdrantClient:
    cli = QdrantClient(url=LOCAL_URL, timeout=5.0)
    try:
        cli.get_collections()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"loopback Qdrant unavailable at {LOCAL_URL}: {exc}")
    return cli


def _drop_and_create(cli: QdrantClient, name: str) -> None:
    try:
        cli.delete_collection(name)
    except Exception:  # noqa: BLE001
        pass


def test_clone_drift_and_test_gaps_on_real_qdrant(tmp_path):
    cli = _loopback_client()
    _drop_and_create(cli, CODE_COL)
    try:
        qstore = QdrantStore(
            url=LOCAL_URL, collection_name=CODE_COL,
            embedding_dim=DIM, enable_sparse=False,
        )
        cvs = CodeVectorStore(store=qstore)
        db = CatalogDb(tmp_path / "intel_real_code.db")
        db.add_files(
            PROJECT,
            ["app/a.py", "app/b.py", "app/untested.py", "tests/test_a.py"],
            owner=OWNER, chunk_count=1, changed_at=NOW,
        )
        # Blend v_a slightly toward e1 so cosine(v_a, e0) ~ 0.995 (targeted 1-line fix!)
        v_a = [0.995, 0.099875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        records = [
            CodeChunkVectorRecord(
                id="p1",
                code="def retry_call(x):\n    if x is None:\n        raise ValueError('nil')\n    return x + 1\n",
                embedding=v_a,
                metadata={"owner_user_id": OWNER, "project": PROJECT, "path": "app/a.py",
                          "language": "python", "start_line": 1, "end_line": 5, "label": "retry_call"},
            ),
            CodeChunkVectorRecord(
                id="p2",
                code="def retry_call(x):\n    return x + 1\n",
                embedding=E[0],
                metadata={"owner_user_id": OWNER, "project": PROJECT, "path": "app/b.py",
                          "language": "python", "start_line": 1, "end_line": 4, "label": "retry_call"},
            ),
            CodeChunkVectorRecord(
                id="p3",
                code=("def lonely_compute(items):\n"
                      + "\n".join(f"    v{i} = {i}" for i in range(10))
                      + "\n    return sum(items)\n"),
                embedding=E[2],
                metadata={"owner_user_id": OWNER, "project": PROJECT, "path": "app/untested.py",
                          "language": "python", "start_line": 1, "end_line": 14, "label": "lonely_compute"},
            ),
            CodeChunkVectorRecord(
                id="p4",
                code="def test_retry_call():\n    assert retry_call(1) == 2\n",
                embedding=E[0],
                metadata={"owner_user_id": OWNER, "project": PROJECT, "path": "tests/test_a.py",
                          "language": "python", "start_line": 1, "end_line": 3, "label": "test_retry_call"},
            ),
            # Foreign owner chunk that MUST be filtered out by real Qdrant filter!
            CodeChunkVectorRecord(
                id="p5",
                code="def lonely_compute(): pass\n",
                embedding=E[2],
                metadata={"owner_user_id": "other-tenant", "project": PROJECT, "path": "tests/test_foreign.py",
                          "language": "python", "start_line": 1, "end_line": 2, "label": "test_f"},
            ),
        ]
        cvs.add_chunks(records)

        # 1) Clone drift on real Qdrant
        astore = CodeAnalysisStore(db.session)
        stored = {("app/a.py", "app/b.py"): StoredPair("app/a.py", "app/b.py", 1, 1.0, NOW, [])}
        drift = detect_clone_drift(
            vector_store=cvs, store=astore, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
            changed_paths=["app/a.py"], removed_paths=[], stored_pairs=stored, found_pairs={}, now=NOW,
        )
        assert len(drift.findings) == 1
        assert drift.findings[0].sibling_path == "app/b.py"

        # 2) Test gaps on real Qdrant (tenant isolation + lexical/semantic coverage)
        fake_service = SimpleNamespace(vector_store=cvs)

        def _opener(owner, proj, *, allow_ancestor=True):
            return GuardedCodeScope(
                owner_user_id=owner, requested_project=proj, project=proj, aliases=(proj,),
                path_prefix=None, resolved_ancestor=False, case_sensitive=True,
                decision=PrivateScopeDecision(allowed=True), guard=UNGUARDED, service=fake_service,
            )

        gaps = find_untested_code(
            owner_user_id=OWNER, project=PROJECT, min_lines=10,
            session_factory=db.session, scope_opener=_opener,
        )
        assert [g["path"] for g in gaps.gaps] == ["app/untested.py"]
        assert [s["name"] for s in gaps.gaps[0]["untested_symbols"]] == ["lonely_compute"]
    finally:
        _drop_and_create(cli, CODE_COL)


def test_research_radar_level_and_withdrawn_filters_on_real_qdrant(tmp_path):
    cli = _loopback_client()
    _drop_and_create(cli, PAPER_COL)
    try:
        pstore = QdrantStore(
            url=LOCAL_URL, collection_name=PAPER_COL,
            embedding_dim=DIM, enable_sparse=False,
        )
        pstore.create_payload_index("paper_id", qmodels.PayloadSchemaType.KEYWORD)
        pstore.create_payload_index("source_type", qmodels.PayloadSchemaType.KEYWORD)
        pstore.create_payload_index("venue_tier", qmodels.PayloadSchemaType.KEYWORD)
        pstore.create_payload_index("level", qmodels.PayloadSchemaType.INTEGER)
        pstore.create_payload_index("withdrawn", qmodels.PayloadSchemaType.BOOL)

        pts = [
            # Live arXiv level-2 match (SHOULD match!)
            qmodels.PointStruct(
                id=101, vector=E[0],
                payload={"doc_id": "101", "paper_id": "arxiv-2701.00001", "source_type": "paper",
                         "level": 2, "venue": "arXiv", "year": 2027, "venue_tier": "preprint",
                         "content": "Masked diffusion language model scaling analysis."},
            ),
            # Level-3 chunk ONLY (MUST be filtered out by Qdrant `level: [1, 2]`!)
            qmodels.PointStruct(
                id=102, vector=E[0],
                payload={"doc_id": "102", "paper_id": "arxiv-2701.00002", "source_type": "paper",
                         "level": 3, "venue": "arXiv", "year": 2027, "venue_tier": "preprint",
                         "content": "Deep level-3 table row."},
            ),
            # Withdrawn arXiv paper (MUST be excluded by Qdrant `__exclude__` AND SQLite!)
            qmodels.PointStruct(
                id=103, vector=E[0],
                payload={"doc_id": "103", "paper_id": "arxiv-2701.00003", "source_type": "paper",
                         "level": 2, "venue": "arXiv", "year": 2027, "venue_tier": "preprint",
                         "withdrawn": True, "content": "Withdrawn diffusion preprint."},
            ),
        ]
        pstore.client.upsert(collection_name=PAPER_COL, points=pts, wait=True)

        db = CatalogDb(tmp_path / "intel_real_radar.db")
        with db.session() as session:
            session.add_all([
                Paper(paper_id="arxiv-2701.00001", title="Live DLM", venue="arXiv", year=2027, withdrawn=False),
                Paper(paper_id="arxiv-2701.00002", title="Level3 Only", venue="arXiv", year=2027, withdrawn=False),
                Paper(paper_id="arxiv-2701.00003", title="Withdrawn DLM", venue="arXiv", year=2027, withdrawn=True),
            ])
            session.flush()

        cstore = CorpusStore(pstore)
        radar = ResearchRadarService(
            session_factory=db.session,
            corpus_store_getter=lambda: cstore,
            embed_fn=lambda texts, priority="interactive": [E[0] for _ in texts],
        )
        radar.upsert_watch(owner_user_id=OWNER, topic_query="diffusion llm", label="DLM", min_score=0.5)
        res = radar.run_for_delta(
            delta_task_id=77001,
            new_paper_ids=["arxiv-2701.00001", "arxiv-2701.00002", "arxiv-2701.00003"],
            owner_user_id=OWNER,
            all_owners=False,
        )
        assert res.papers_scanned == 1
        assert [h["paper_id"] for h in res.hits] == ["arxiv-2701.00001"]
        # Verify post-ranking `.retrieve()` fetched the excerpt even though scroll skipped `content`!
        assert "Masked diffusion" in res.hits[0]["matched"][0]["excerpt"]
    finally:
        _drop_and_create(cli, PAPER_COL)
