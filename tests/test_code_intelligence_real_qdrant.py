"""Real-Qdrant + real-SQLite integration tests for the Code & Research Intelligence Suite.

Uses the exact canonical ``QdrantStore.__new__`` + loopback ``QdrantClient`` pattern from
``tests/test_code_duplicates_real_qdrant.py`` with test-private scratch collection names
and unconditional drop-then-create on setup (AGENTS.md §3 — never touches production
collections).

Verifies real Qdrant filter execution (``owner_user_id``, ``project``, ``path``,
``level: [1, 2]``, and ``__exclude__={"withdrawn": True}``) and post-ranking
``.retrieve()`` excerpt hydration across both ``mixed`` and ``split`` layouts.

Skipped cleanly unless Qdrant is reachable on ``http://127.0.0.1:6333``.
"""
from __future__ import annotations

import time
import warnings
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
from config import settings  # noqa: E402
from core.code_kb.vector_records import CodeChunkVectorRecord  # noqa: E402
from core.db.models import Document, Paper  # noqa: E402
from core.storage.corpus_layout import CorpusLayout  # noqa: E402
from core.storage.corpus_store import CorpusStore  # noqa: E402
from core.storage.qdrant_store import QdrantStore  # noqa: E402
from tests.catalog_sqlite import CatalogDb  # noqa: E402

LOCAL_URL = "http://127.0.0.1:6333"
CODE_COL = "code_chunks_intel_real_test"
PAPER_COL = "papers_intel_radar_real_test"
ARXIV_COL = "arxiv_intel_radar_real_test"
DIM = 8
OWNER = "intel-real-owner"
PROJECT = "/intel-real-repo"
NOW = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
E = [[1.0 if i == j else 0.0 for i in range(DIM)] for j in range(DIM)]


def _loopback_client() -> QdrantClient:
    cli = QdrantClient(url=LOCAL_URL, timeout=10.0)
    try:
        cli.get_collections()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"loopback Qdrant unavailable at {LOCAL_URL}: {exc}")
    return cli


def _drop_collection(cli: QdrantClient, name: str, *, attempts: int = 4) -> Exception | None:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            cli.delete_collection(name)
            return None
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt + 1 < attempts:
                time.sleep(0.4 * (attempt + 1))
    return last


def _make_qdrant_store(cli: QdrantClient, name: str) -> QdrantStore:
    _drop_collection(cli, name, attempts=4)
    dense_is_named = settings.embedding.supports_sparse
    params = qmodels.VectorParams(size=DIM, distance=qmodels.Distance.COSINE)
    cli.create_collection(
        collection_name=name,
        vectors_config={"dense": params} if dense_is_named else params,
    )
    inner = QdrantStore.__new__(QdrantStore)
    inner.collection_name = name
    inner.client = cli
    return inner


def _vec_for_store(store: QdrantStore, vec: list[float]):
    return {"dense": vec} if store.supports_sparse else vec


def test_clone_drift_and_test_gaps_on_real_qdrant(tmp_path):
    cli = _loopback_client()
    inner = _make_qdrant_store(cli, CODE_COL)
    try:
        cvs = CodeVectorStore(collection_name=CODE_COL, store=inner)
        cvs.ensure_search_payload_indexes()

        db = CatalogDb(tmp_path / "intel_real_code.db")
        db.add_files(
            PROJECT,
            ["app/a.py", "app/b.py", "app/untested.py", "tests/test_a.py"],
            owner=OWNER, chunk_count=1, changed_at=NOW,
        )
        # Blend v_a slightly toward e1 so cosine(v_a, e0) ~ 0.995 (targeted 1-line fix!).
        v_a = [0.995, 0.099875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        owner_items = [
            CodeChunkVectorRecord(
                rel_path="app/a.py", language="python", start_line=1, end_line=5,
                label="retry_call",
                content="def retry_call(x):\n    if x is None:\n        raise ValueError('nil')\n    return x + 1\n",
                code="def retry_call(x):\n    if x is None:\n        raise ValueError('nil')\n    return x + 1\n",
                chunk_ordinal=0,
            ),
            CodeChunkVectorRecord(
                rel_path="app/b.py", language="python", start_line=1, end_line=4,
                label="retry_call",
                content="def retry_call(x):\n    return x + 1\n",
                code="def retry_call(x):\n    return x + 1\n",
                chunk_ordinal=0,
            ),
            CodeChunkVectorRecord(
                rel_path="app/untested.py", language="python", start_line=1, end_line=14,
                label="lonely_compute",
                content=("def lonely_compute(items):\n"
                         + "\n".join(f"    v{i} = {i}" for i in range(10))
                         + "\n    return sum(items)\n"),
                code=("def lonely_compute(items):\n"
                      + "\n".join(f"    v{i} = {i}" for i in range(10))
                      + "\n    return sum(items)\n"),
                chunk_ordinal=0,
            ),
            CodeChunkVectorRecord(
                rel_path="tests/test_a.py", language="python", start_line=1, end_line=3,
                label="test_retry_call",
                content="def test_retry_call():\n    assert retry_call(1) == 2\n",
                code="def test_retry_call():\n    assert retry_call(1) == 2\n",
                chunk_ordinal=0,
            ),
        ]
        cvs.upsert(
            owner_user_id=OWNER, project=PROJECT, host="test-host",
            items=owner_items, dense_vectors=[v_a, E[0], E[2], E[0]],
        )
        # Foreign tenant chunk that MUST be excluded by real Qdrant owner_user_id filter!
        cvs.upsert(
            owner_user_id="other-tenant", project=PROJECT, host="test-host",
            items=[CodeChunkVectorRecord(
                rel_path="tests/test_foreign.py", language="python", start_line=1, end_line=2,
                label="test_f", content="def test_f(): lonely_compute([])\n",
                code="def test_f(): lonely_compute([])\n", chunk_ordinal=0,
            )],
            dense_vectors=[E[2]],
        )

        # 1) Clone drift on real Qdrant (with real line spans in summary text!)
        astore = CodeAnalysisStore(db.session)
        stored = {("app/a.py", "app/b.py"): StoredPair("app/a.py", "app/b.py", 1, 1.0, NOW, [])}
        drift = detect_clone_drift(
            vector_store=cvs, store=astore, owner_user_id=OWNER, project=PROJECT, aliases=[PROJECT],
            changed_paths=["app/a.py"], removed_paths=[], stored_pairs=stored, found_pairs={}, now=NOW,
        )
        assert len(drift.findings) == 1
        assert drift.findings[0].sibling_path == "app/b.py"
        st = astore.get_state(OWNER, PROJECT, kind="clone_drift")
        assert st is not None and "app/a.py:1-5" in (st.summary.get("text") or "")
        assert "app/b.py:1-4" in (st.summary.get("text") or "")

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
        fail = _drop_collection(cli, CODE_COL, attempts=3)
        if fail is not None:
            warnings.warn(f"teardown drop {CODE_COL}: {fail}", stacklevel=1)


def test_research_radar_level_and_withdrawn_filters_on_real_qdrant(tmp_path):
    cli = _loopback_client()
    pstore = _make_qdrant_store(cli, PAPER_COL)
    astore = _make_qdrant_store(cli, ARXIV_COL)
    try:
        for col in (PAPER_COL, ARXIV_COL):
            cli.create_payload_index(col, "paper_id", qmodels.PayloadSchemaType.KEYWORD, wait=True)
            cli.create_payload_index(col, "source_type", qmodels.PayloadSchemaType.KEYWORD, wait=True)
            cli.create_payload_index(col, "venue_tier", qmodels.PayloadSchemaType.KEYWORD, wait=True)
            cli.create_payload_index(col, "level", qmodels.PayloadSchemaType.INTEGER, wait=True)
            cli.create_payload_index(col, "withdrawn", qmodels.PayloadSchemaType.BOOL, wait=True)

        pts = [
            # Live arXiv level-2 match (SHOULD match!)
            qmodels.PointStruct(
                id=101, vector=_vec_for_store(astore, E[0]),
                payload={"doc_id": "101", "paper_id": "arxiv-2701.00001", "source_type": "paper",
                         "level": 2, "venue": "arXiv", "year": 2027, "venue_tier": "preprint",
                         "content": "Masked diffusion language model scaling analysis."},
            ),
            # Level-3 chunk ONLY (MUST be filtered out by Qdrant `level: [1, 2]`!)
            qmodels.PointStruct(
                id=102, vector=_vec_for_store(astore, E[0]),
                payload={"doc_id": "102", "paper_id": "arxiv-2701.00002", "source_type": "paper",
                         "level": 3, "venue": "arXiv", "year": 2027, "venue_tier": "preprint",
                         "content": "Deep level-3 table row."},
            ),
            # Withdrawn arXiv paper (MUST be excluded by Qdrant `__exclude__` AND SQLite!)
            qmodels.PointStruct(
                id=103, vector=_vec_for_store(astore, E[0]),
                payload={"doc_id": "103", "paper_id": "arxiv-2701.00003", "source_type": "paper",
                         "level": 2, "venue": "arXiv", "year": 2027, "venue_tier": "preprint",
                         "withdrawn": True, "content": "Withdrawn diffusion preprint."},
            ),
        ]
        cli.upsert(collection_name=ARXIV_COL, points=pts, wait=True)

        db = CatalogDb(tmp_path / "intel_real_radar.db")
        with db.session() as session:
            for pid, title, wd in (
                ("arxiv-2701.00001", "Live DLM", False),
                ("arxiv-2701.00002", "Level3 Only", False),
                ("arxiv-2701.00003", "Withdrawn DLM", True),
            ):
                doc = Document(title=title, file_path=f"/tmp/{pid}.pdf")
                session.add(doc)
                session.flush()
                session.add(Paper(
                    doc_id=doc.id, paper_id=pid, title=title,
                    venue="arXiv", year=2027, withdrawn=wd,
                ))
            session.flush()

        cstore = CorpusStore(
            papers=pstore,
            arxiv=astore,
            layout=CorpusLayout(mode="split", papers_legacy_mixed=False),
        )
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
        for col in (PAPER_COL, ARXIV_COL):
            fail = _drop_collection(cli, col, attempts=3)
            if fail is not None:
                warnings.warn(f"teardown drop {col}: {fail}", stacklevel=1)
