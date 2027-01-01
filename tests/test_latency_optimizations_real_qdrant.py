"""TDD for the Qdrant-facing latency optimizations, on a real Qdrant (127.0.0.1:6333).

* Opt #2: research_radar scores the delta server-side (``query_points`` with
  ``SearchParams(exact=True)``, payload-only) instead of scrolling 345 MB of dense vectors,
  and its hits (ranking, blended score, coverage) and ``papers_scanned`` stay identical
  to the full-scan semantics. The oracle below recomputes those semantics from the
  vectors actually written, so it is independent of either implementation; it passes
  against today's scroll code, which is what proves it encodes today's behaviour.
* Opt #5: an in-paper search (paper_id scope) reaches only the collection that can hold
  the paper, with no empty request to the other one (and so no "returned 0 points"
  warning or client re-validation probe).
* Opt #3 / #4: ``min_rescore_pool`` reaches Qdrant as the oversampling of the dense
  request, from QdrantStore / CorpusStore / PublicCodeVectorStore and from the two
  callers that lower it (match_code_to_papers -> 160, find_oss_reference -> 100).

Every collection is test-private (``tests.qdrant_scratch.scratch_names``), dropped before
it is created and after the module. Calls are observed through ``RecordingClient``, a
pass-through proxy over the real ``QdrantClient``: every request still goes to Qdrant.
Skipped (not failed) when no Qdrant answers on loopback.
"""
from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http import models as qmodels  # noqa: E402

from app.services.research_radar.radar import ResearchRadarService, WatchFingerprint  # noqa: E402
from core.db.models import Document, Paper, SourceType  # noqa: E402
from core.storage.corpus_layout import CorpusLayout  # noqa: E402
from core.storage.corpus_store import CorpusStore  # noqa: E402
from core.storage.qdrant_store import QdrantStore  # noqa: E402
from tests.catalog_sqlite import CatalogDb  # noqa: E402
from tests.qdrant_scratch import drop, scratch_names  # noqa: E402

LOCAL_QDRANT = "http://127.0.0.1:6333"
DIM = 16
OWNER = "internal-admin"
E1, E2, E3 = (np.eye(DIM, dtype=np.float64)[i] for i in range(3))


class RecordingClient:
    """Pass-through proxy over a real QdrantClient that records (method, args, kwargs)."""

    def __init__(self, inner: QdrantClient):
        self._inner = inner
        self.calls: list[tuple[str, tuple, dict]] = []

    def __getattr__(self, name: str):
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return attr(*args, **kwargs)

        return call

    def reset(self) -> None:
        self.calls.clear()

    def of(self, method: str, collection: str | None = None) -> list[dict]:
        out = []
        for name, args, kwargs in self.calls:
            if name != method:
                continue
            target = args[0] if args else kwargs.get("collection_name")
            if collection is None or target == collection:
                out.append({"collection": target, **kwargs})
        return out


@pytest.fixture(scope="module")
def qdrant():
    try:
        client = QdrantClient(url=LOCAL_QDRANT, timeout=30, prefer_grpc=False)
        client.get_collections()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no local Qdrant on {LOCAL_QDRANT}: {exc}")
    return client


def _create(client: QdrantClient, name: str, *, withdrawn_index: bool = False) -> None:
    drop(client, [name])  # AGENTS.md: test-private names are dropped before they are created
    client.create_collection(
        collection_name=name,
        vectors_config={"dense": qmodels.VectorParams(size=DIM, distance=qmodels.Distance.COSINE)},
        sparse_vectors_config={"sparse": qmodels.SparseVectorParams()},
    )
    for key in ("paper_id", "source_type", "venue_tier", "venue", "doc_id"):
        client.create_payload_index(name, key, qmodels.PayloadSchemaType.KEYWORD, wait=True)
    client.create_payload_index(name, "level", qmodels.PayloadSchemaType.INTEGER, wait=True)
    if withdrawn_index:
        client.create_payload_index(name, "withdrawn", qmodels.PayloadSchemaType.BOOL, wait=True)


def _upsert(client: QdrantClient, name: str, points: list[qmodels.PointStruct]) -> None:
    for start in range(0, len(points), 256):
        client.upsert(name, points=points[start:start + 256], wait=True)
    assert client.count(name, exact=True).count == len(points)


def _store(client, name: str) -> QdrantStore:
    store = QdrantStore.__new__(QdrantStore)
    store.collection_name = name
    store.client = client
    return store


def _vec(a: float, b: float = 0.0, c: float = 0.0, *, seed: int) -> np.ndarray:
    """A unit vector whose cosine with E1/E2/E3 is exactly a/b/c (up to float32)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=DIM)
    noise[:3] = 0.0
    noise /= np.linalg.norm(noise)
    rest = 1.0 - a * a - b * b - c * c
    assert rest >= 0.0, (a, b, c)
    return (a * E1 + b * E2 + c * E3 + math.sqrt(rest) * noise).astype(np.float32)


# =============================================================================================
# Opt #2 - research radar: exact server-side scoring, identical to the full-scan semantics
# =============================================================================================

DOMINANT = "arxiv-2612.09000"
WITHDRAWN = "arxiv-2612.09100"
NOT_IN_DELTA = "arxiv-2612.09200"
NOT_INDEXED = "arxiv-2612.09300"
FORMAL = "iclr-2025-1"


def _pid(i: int) -> str:
    return f"arxiv-2612.{i:05d}"


def _radar_dataset() -> list[tuple[str, int, np.ndarray]]:
    """(paper_id, level, vector) of every preprint chunk. Designed scores (cosine with the
    watch vectors), every one >= 0.004 away from the 0.62 / 0.50 thresholds:

    * DOMINANT: 150 level-2 chunks at 0.905-0.950 on E1 plus a 0.910 title chunk. They
      out-score every other paper's chunks for watch A, so a top-120 chunk limit
      (max(120, max_papers * 20)) would return nothing but this paper.
    * P00-P09: watch-A papers, best 0.890 - 0.011 i, four chunks above 0.62.
    * P10-P19: watch-B papers through E2 (best 0.800 - 0.02 j); their best chunk is ALSO
      above 0.50 on E3, so it comes back from both of watch B's vectors and must count once.
    * P20-P24: watch-B papers through E3 only (best 0.795 - 0.02 k): missed by anything
      that scores a watch with only its first vector.
    * P25-P29: no hits (still scanned). P25 also has level-0 / level-3 chunks at 0.99.
    * WITHDRAWN (SQL withdrawn=1) and NOT_IN_DELTA (not in new_paper_ids): 0.97-0.98 traps.
    """
    rows: list[tuple[str, int, np.ndarray]] = []
    seed = iter(range(1, 100_000))
    rows.append((DOMINANT, 1, _vec(0.910, 0.05, 0.05, seed=next(seed))))
    for k in range(150):
        rows.append((DOMINANT, 2, _vec(0.905 + 0.0003 * k, 0.05, 0.05, seed=next(seed))))
    for i in range(10):
        best = 0.890 - 0.011 * i
        rows.append((_pid(i), 1, _vec(best - 0.12, 0.05, 0.05, seed=next(seed))))
        for a in (best, best - 0.03, best - 0.06, best - 0.30):
            rows.append((_pid(i), 2, _vec(a, 0.05, 0.05, seed=next(seed))))
    for j in range(10):
        best = 0.800 - 0.02 * j
        pid = _pid(10 + j)
        rows.append((pid, 1, _vec(0.10, best - 0.15, 0.10, seed=next(seed))))
        rows.append((pid, 2, _vec(0.10, best, 0.55, seed=next(seed))))
        for b in (best - 0.03, best - 0.06, 0.20):
            rows.append((pid, 2, _vec(0.10, b, 0.20, seed=next(seed))))
    for k in range(5):
        best = 0.795 - 0.02 * k
        pid = _pid(20 + k)
        rows.append((pid, 1, _vec(0.10, 0.10, best - 0.15, seed=next(seed))))
        for c in (best, best - 0.03, best - 0.06, 0.20):
            rows.append((pid, 2, _vec(0.10, 0.10, c, seed=next(seed))))
    for i in range(25, 30):
        rows.append((_pid(i), 1, _vec(0.10, 0.10, 0.10, seed=next(seed))))
        rows.append((_pid(i), 2, _vec(0.10, 0.10, 0.10, seed=next(seed))))
        rows.append((_pid(i), 2, _vec(0.15, 0.10, 0.10, seed=next(seed))))
    rows.append((_pid(25), 0, _vec(0.99, 0.05, 0.05, seed=next(seed))))
    rows.append((_pid(25), 3, _vec(0.99, 0.05, 0.05, seed=next(seed))))
    for _ in range(3):
        rows.append((WITHDRAWN, 2, _vec(0.98, 0.05, 0.05, seed=next(seed))))
        rows.append((NOT_IN_DELTA, 2, _vec(0.97, 0.05, 0.05, seed=next(seed))))
    return rows


def _preprint_payload(pid: str, level: int, n: int) -> dict[str, Any]:
    payload = {"doc_id": str(1000 + n), "paper_id": pid, "source_type": "paper", "level": level,
               "venue": "arXiv", "year": 2026, "venue_tier": "preprint",
               "content": f"{pid} level {level} chunk {n}"}
    return payload


def _points(rows, *, start_id: int = 1, withdrawn_flag: bool) -> list[qmodels.PointStruct]:
    points = []
    for n, (pid, level, vec) in enumerate(rows):
        payload = _preprint_payload(pid, level, n)
        if withdrawn_flag and pid == WITHDRAWN:
            payload["withdrawn"] = True   # written only on withdrawn arXiv points, arxiv role only
        points.append(qmodels.PointStruct(id=start_id + n, vector={"dense": vec.tolist()}, payload=payload))
    return points


def _formal_points(start_id: int) -> list[qmodels.PointStruct]:
    return [qmodels.PointStruct(
        id=start_id + n, vector={"dense": _vec(0.99, 0.05, 0.05, seed=900_000 + n).tolist()},
        payload={"doc_id": "1", "paper_id": FORMAL, "source_type": "paper", "level": 2,
                 "venue": "ICLR", "year": 2025, "venue_tier": "CCF-A", "content": f"formal {n}"})
        for n in range(3)]


@pytest.fixture(scope="module")
def radar_corpus(qdrant):
    """Both layouts over one dataset: split (formal in `papers`, preprints in `arxiv`)
    and mixed (everything in one `papers`)."""
    names = scratch_names("latency_radar", roles=("papers", "arxiv", "reviews", "mixed"))
    rows = _radar_dataset()
    _create(qdrant, names["papers"])
    _create(qdrant, names["arxiv"], withdrawn_index=True)
    _create(qdrant, names["reviews"])
    _create(qdrant, names["mixed"])
    _upsert(qdrant, names["papers"], _formal_points(500_000))
    _upsert(qdrant, names["arxiv"], _points(rows, withdrawn_flag=True))
    _upsert(qdrant, names["mixed"], _points(rows, withdrawn_flag=False) + _formal_points(500_000))
    try:
        yield names, rows
    finally:
        drop(qdrant, list(names.values()))


def _seed_radar_sql(db: CatalogDb) -> None:
    with db.session() as s:
        pids = [DOMINANT, WITHDRAWN, NOT_IN_DELTA, NOT_INDEXED] + [_pid(i) for i in range(30)]
        for pid in pids:
            doc = Document(title=pid, file_path=f"/x/{pid}.md", source_type=SourceType.paper)
            s.add(doc)
            s.flush()
            s.add(Paper(paper_id=pid, doc_id=doc.id, title=f"Title of {pid}", venue="arXiv", year=2026,
                        venue_tier="preprint", arxiv_id=pid.removeprefix("arxiv-"),
                        withdrawn=(pid == WITHDRAWN)))


DELTA_IDS = [DOMINANT, WITHDRAWN, NOT_INDEXED] + [_pid(i) for i in range(30)]
WATCH_B_VECTORS = [E2.astype(np.float32), E3.astype(np.float32)]


class FixedFingerprintRadar(ResearchRadarService):
    """Watch B is a two-vector fingerprint (as a project watch is); building one from a real
    code/journal scope is not what is under test, so its vectors are given here. Watch A
    goes through the real topic path (embed_fn -> E1). Scoring against Qdrant is untouched."""

    def __init__(self, *, fixed: dict[str, list[np.ndarray]], **kwargs):
        super().__init__(**kwargs)
        self._fixed = fixed

    def _build_fingerprint(self, watch, *, embed_priority):
        vectors = self._fixed.get(watch.label)
        if vectors is None:
            return super()._build_fingerprint(watch, embed_priority=embed_priority)
        return WatchFingerprint(
            watch_id=int(watch.id), owner_user_id=watch.owner_user_id, watch_key=watch.watch_key,
            project=watch.project, notice_project=watch.project, label=watch.label,
            min_score=float(watch.min_score), max_papers=int(watch.max_papers),
            vectors=np.stack(vectors, axis=0).astype(np.float32))


def _oracle(rows, delta_ids, withdrawn, watches):
    """Today's semantics from first principles: per watch, every eligible L1/L2 chunk scores
    max over the watch's vectors; a paper's hits are its chunks >= min_score; coverage is
    their count; blended = 0.7 best + 0.3 mean(top 3); rank by (-blended, -coverage, id)."""
    eligible = set(delta_ids) - set(withdrawn)
    out = {}
    for key, vectors, threshold, max_papers in watches:
        matrix = np.stack([np.asarray(v, dtype=np.float64) for v in vectors])
        per: dict[str, list[float]] = {}
        for pid, level, vec in rows:
            if pid not in eligible or level not in (1, 2):
                continue
            unit = vec.astype(np.float64) / np.linalg.norm(vec.astype(np.float64))
            score = float((matrix @ unit).max())
            if score >= threshold:
                per.setdefault(pid, []).append(score)
        ranked = []
        for pid, scores in per.items():
            top3 = sorted(scores, reverse=True)[:3]
            blended = 0.7 * top3[0] + 0.3 * (sum(top3) / len(top3))
            ranked.append((blended, len(scores), pid))
        ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
        out[key] = [(pid, blended, coverage) for blended, coverage, pid in ranked[:max_papers]]
    scanned = len({pid for pid, level, _vec_ in rows if pid in eligible and level in (1, 2)})
    return out, scanned


def _corpus(client, names, layout: str) -> CorpusStore:
    if layout == "split":
        return CorpusStore(papers=_store(client, names["papers"]), arxiv=_store(client, names["arxiv"]),
                           reviews=_store(client, names["reviews"]),
                           layout=CorpusLayout(split=True, papers_legacy_mixed=False))
    return CorpusStore(papers=_store(client, names["mixed"]), layout=CorpusLayout(split=False))


def _run_radar(tmp_path, corpus: CorpusStore, *, watch_b_vectors=None, delta_ids=None):
    db = CatalogDb(tmp_path / "radar.db")
    _seed_radar_sql(db)
    fixed = {"B": watch_b_vectors or WATCH_B_VECTORS}
    radar = FixedFingerprintRadar(
        fixed=fixed, session_factory=db.session, corpus_store_getter=lambda: corpus,
        embed_fn=lambda texts, priority="interactive": [E1.tolist() for _ in texts])
    watch_a = radar.upsert_watch(owner_user_id=OWNER, topic_query="watch a topic", label="A",
                                 min_score=0.62, max_papers=5)
    watch_b = radar.upsert_watch(owner_user_id=OWNER, topic_query="watch b topic", label="B",
                                 min_score=0.50, max_papers=4)
    summary = radar.run_for_delta(delta_task_id=8369, new_paper_ids=delta_ids or DELTA_IDS,
                                  owner_user_id=OWNER, all_owners=False, force=True)
    by_watch: dict[str, list[dict]] = {}
    for hit in summary.hits:
        by_watch.setdefault(hit["watch_key"], []).append(hit)
    return summary, by_watch, watch_a, watch_b


def _assert_matches_oracle(rows, summary, by_watch, watch_a, watch_b, *, watch_b_vectors=None):
    expected, scanned = _oracle(rows, DELTA_IDS, [WITHDRAWN], [
        (watch_a["watch_key"], [E1], 0.62, 5),
        (watch_b["watch_key"], watch_b_vectors or WATCH_B_VECTORS, 0.50, 4),
    ])
    for key, want in expected.items():
        got = by_watch.get(key, [])
        assert [(h["paper_id"], h["coverage"]) for h in got] == [(p, c) for p, _b, c in want], key
        for hit, (_pid_, blended, _cov) in zip(got, want):
            assert hit["score"] == pytest.approx(blended, abs=2e-4)
    assert summary.papers_scanned == scanned == 31
    assert summary.hits_found == sum(len(v) for v in expected.values())


@pytest.mark.parametrize("layout", ["split", "mixed"])
def test_radar_hits_equal_the_full_scan_oracle(radar_corpus, qdrant, tmp_path, layout):
    """Guard for the rewrite (passes on today's scroll code): ranking, blended score,
    coverage (151 for DOMINANT: all its chunks, not a top-k slice), the E3-only papers of
    the two-vector watch, the level/withdrawn/delta traps and papers_scanned."""
    names, rows = radar_corpus
    summary, by_watch, watch_a, watch_b = _run_radar(tmp_path, _corpus(qdrant, names, layout))

    _assert_matches_oracle(rows, summary, by_watch, watch_a, watch_b)
    a_hits = by_watch[watch_a["watch_key"]]
    assert [h["paper_id"] for h in a_hits] == [DOMINANT, _pid(0), _pid(1), _pid(2), _pid(3)]
    assert a_hits[0]["coverage"] == 151
    assert [h["paper_id"] for h in by_watch[watch_b["watch_key"]]] == [
        _pid(10), _pid(20), _pid(11), _pid(21)]


@pytest.mark.parametrize("layout", ["split", "mixed"])
def test_radar_sweep_scores_server_side_without_reading_dense_vectors(radar_corpus, qdrant, tmp_path, layout):
    """The 54.9 s of delta #8369 was the dense-vector scroll (345 MB over gRPC). The sweep
    must score with exact (brute-force, no HNSW / quantization approximation) query_points
    requests that return payload only, and still match the oracle."""
    names, rows = radar_corpus
    recorder = RecordingClient(qdrant)
    corpus = _corpus(recorder, names, layout)
    summary, by_watch, watch_a, watch_b = _run_radar(tmp_path, corpus)

    corpus_names = {names["papers"], names["arxiv"], names["reviews"], names["mixed"]}
    vector_scrolls = [c for c in recorder.of("scroll") if c["collection"] in corpus_names
                      and c.get("with_vectors") not in (None, False)]
    assert vector_scrolls == [], f"{len(vector_scrolls)} scroll(s) still read dense vectors"

    queries = [c for c in recorder.of("query_points") if c["collection"] in corpus_names]
    assert queries, "no server-side scoring request was sent"
    for call in queries:
        params = call.get("search_params")
        assert params is not None and params.exact is True, params
        assert call.get("with_vectors") in (None, False)
        assert call.get("collection") != (names["papers"] if layout == "split" else None)
    _assert_matches_oracle(rows, summary, by_watch, watch_a, watch_b)


@pytest.fixture(scope="module")
def wide_delta(qdrant):
    """1,100 one-chunk papers: more ids than one bounded MatchAny may carry.

    Review 2027-01-01: every paper gets its own score level (4e-5 apart). The original
    ``0.70 + (i % 50) * 0.002`` put 22 papers on each level; their cosines then differ only
    by float32 noise (spread 1.1e-8), so the f64 oracle, NumPy's float32 scroll path and
    Qdrant's float32 kernel each ordered the 22-way near-ties differently and the top-50 cut
    took a different 6 of 22 on the third level: the test failed on a real Qdrant for a
    reason unrelated to batching. Exact ties are covered by the tie tests at the end."""
    names = scratch_names("latency_radar_wide", roles=("papers", "arxiv", "reviews"))
    for role, name in names.items():
        _create(qdrant, name, withdrawn_index=(role == "arxiv"))
    rows = [(f"arxiv-2612.{20000 + i:05d}", 2, _vec(0.70 + i * 0.00004, 0.05, 0.05, seed=50_000 + i))
            for i in range(1100)]
    _upsert(qdrant, names["arxiv"], _points(rows, withdrawn_flag=True))
    try:
        yield names, rows
    finally:
        drop(qdrant, list(names.values()))


def test_radar_batches_paper_ids_into_bounded_requests(wide_delta, qdrant, tmp_path):
    names, rows = wide_delta
    db = CatalogDb(tmp_path / "wide.db")
    with db.session() as s:
        for pid, _level, _vec_ in rows:
            doc = Document(title=pid, file_path=f"/x/{pid}.md", source_type=SourceType.paper)
            s.add(doc)
            s.flush()
            s.add(Paper(paper_id=pid, doc_id=doc.id, title=pid, venue="arXiv", year=2026,
                        venue_tier="preprint", arxiv_id=pid.removeprefix("arxiv-")))
    recorder = RecordingClient(qdrant)
    corpus = CorpusStore(papers=_store(recorder, names["papers"]), arxiv=_store(recorder, names["arxiv"]),
                         reviews=_store(recorder, names["reviews"]),
                         layout=CorpusLayout(split=True, papers_legacy_mixed=False))
    radar = ResearchRadarService(session_factory=db.session, corpus_store_getter=lambda: corpus,
                                 embed_fn=lambda texts, priority="interactive": [E1.tolist() for _ in texts])
    watch = radar.upsert_watch(owner_user_id=OWNER, topic_query="wide", label="W",
                               min_score=0.62, max_papers=50)
    summary = radar.run_for_delta(delta_task_id=9001, new_paper_ids=[pid for pid, _l, _v in rows],
                                  owner_user_id=OWNER, all_owners=False, force=True)

    queries = recorder.of("query_points", names["arxiv"])
    assert queries, "no server-side scoring request was sent"

    def paper_id_values(query_filter) -> list[str]:
        if query_filter is None:
            return []
        for cond in query_filter.must or []:
            if getattr(cond, "key", None) == "paper_id" and hasattr(cond.match, "any"):
                return list(cond.match.any)
        return []

    batches = [paper_id_values(c.get("query_filter")) for c in queries]
    assert all(0 < len(batch) <= 1000 for batch in batches), [len(b) for b in batches]
    assert set().union(*batches) == {pid for pid, _l, _v in rows}   # every delta paper was scored
    expected, scanned = _oracle(rows, [pid for pid, _l, _v in rows], [],
                                [(watch["watch_key"], [E1], 0.62, 50)])
    assert [h["paper_id"] for h in summary.hits] == [p for p, _b, _c in expected[watch["watch_key"]]]
    assert summary.papers_scanned == scanned == 1100


def test_radar_with_many_fingerprint_vectors_still_matches_the_oracle(radar_corpus, qdrant, tmp_path):
    """Past the server-side path's fingerprint budget (M <= 64) the sweep may fall back to the
    matrix scan; either way the hits must not change. 70 vectors: E2, E3 and 68 directions
    orthogonal to E1-E3 that score nothing."""
    names, rows = radar_corpus
    filler = [np.eye(DIM, dtype=np.float32)[3 + (i % 13)] for i in range(68)]
    vectors = WATCH_B_VECTORS + filler
    summary, by_watch, watch_a, watch_b = _run_radar(
        tmp_path, _corpus(qdrant, names, "split"), watch_b_vectors=vectors)
    _assert_matches_oracle(rows, summary, by_watch, watch_a, watch_b, watch_b_vectors=vectors)


# =============================================================================================
# Opt #5 - in-paper search reaches only the collection that holds the paper
# =============================================================================================

ARXIV_PAPER = "arxiv-2609.08019"
QUERY = [1.0] + [0.0] * (DIM - 1)


@pytest.fixture(scope="module")
def routing_corpus(qdrant):
    names = scratch_names("latency_route", roles=("papers", "legacy", "arxiv", "reviews"))
    for role, name in names.items():
        _create(qdrant, name, withdrawn_index=(role == "arxiv"))

    def point(pid_num, pid, tier, source, sim, venue):
        return qmodels.PointStruct(
            id=pid_num,
            vector={"dense": _vec(sim, seed=pid_num).tolist(),
                    "sparse": qmodels.SparseVector(indices=[7], values=[sim])},
            payload={"doc_id": str(pid_num), "paper_id": pid, "source_type": source, "level": 2,
                     "venue": venue, "year": 2025, "venue_tier": tier, "content": f"point {pid_num}"})

    formal = [point(n, FORMAL, "CCF-A", "paper", 0.60 + n / 100, "ICLR") for n in (1, 2, 3)]
    preprint = [point(n, ARXIV_PAPER, "preprint", "paper", 0.70 + n / 1000, "arXiv") for n in (11, 12, 13)]
    review = [point(21, FORMAL, "CCF-A", "review", 0.55, "ICLR")]
    legacy_copies = [point(31, ARXIV_PAPER, "preprint", "paper", 0.75, "arXiv"),
                     point(32, FORMAL, "CCF-A", "review", 0.65, "ICLR")]
    _upsert(qdrant, names["papers"], formal)
    _upsert(qdrant, names["legacy"], formal + legacy_copies)
    _upsert(qdrant, names["arxiv"], preprint)
    _upsert(qdrant, names["reviews"], review)
    try:
        yield names
    finally:
        drop(qdrant, list(names.values()))


def _in_paper_filters(paper_ids, **request_kwargs) -> dict:
    from app.models.schemas import SearchRequest as HttpSearchRequest
    from app.services.search_grouping import build_qdrant_filters
    from core.retrieval.pipeline import SearchRequest, retrieve_filters

    http = HttpSearchRequest(query="q", paper_ids=list(paper_ids))
    return retrieve_filters(SearchRequest(query="q", filters=build_qdrant_filters(http),
                                          dedup_by_paper=False, **request_kwargs))


def _routed(recorder, names, *, legacy: bool) -> CorpusStore:
    return CorpusStore(papers=_store(recorder, names["legacy" if legacy else "papers"]),
                       arxiv=_store(recorder, names["arxiv"]), reviews=_store(recorder, names["reviews"]),
                       layout=CorpusLayout(split=True, papers_legacy_mixed=legacy))


def _point_ids(rows) -> set[int]:
    return {int(r["content"].split()[1]) for r in rows}


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy_mixed", "clean"])
@pytest.mark.parametrize("paper_id, owner, expected", [
    (ARXIV_PAPER, "arxiv", {11, 12, 13}),
    (FORMAL, "papers", {1, 2, 3}),
])
def test_in_paper_search_sends_one_request_to_the_owning_collection(
        routing_corpus, qdrant, caplog, legacy, paper_id, owner, expected):
    """search_within_paper = /api/search(method=hybrid, dedup_by_paper=False, paper_ids=[id])."""
    from core.storage.qdrant_store import sparse_dict_to_qdrant

    names = routing_corpus
    recorder = RecordingClient(qdrant)
    corpus = _routed(recorder, names, legacy=legacy)
    caplog.set_level(logging.WARNING)

    rows = corpus.hybrid_search(QUERY, sparse_dict_to_qdrant({"7": 1.0}), top_k=50,
                                filter_dict=_in_paper_filters([paper_id]))

    assert _point_ids(rows) == expected
    owner_name = names[owner] if owner == "arxiv" else names["legacy" if legacy else "papers"]
    assert [c["collection"] for c in recorder.of("query_points")] == [owner_name]
    assert not [r for r in caplog.records if "returned 0 points" in r.getMessage()]


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy_mixed", "clean"])
def test_dense_in_paper_search_routes_the_same_way(routing_corpus, qdrant, caplog, legacy):
    names = routing_corpus
    recorder = RecordingClient(qdrant)
    corpus = _routed(recorder, names, legacy=legacy)
    caplog.set_level(logging.WARNING)

    rows = corpus.search(QUERY, top_k=50, filter_dict=_in_paper_filters([ARXIV_PAPER]))

    assert _point_ids(rows) == {11, 12, 13}
    assert [c["collection"] for c in recorder.of("query_points")] == [names["arxiv"]]
    assert not [r for r in caplog.records if "returned 0 points" in r.getMessage()]


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy_mixed", "clean"])
def test_mixed_id_lists_still_merge_both_collections_without_duplicates(routing_corpus, qdrant, legacy):
    from core.storage.qdrant_store import sparse_dict_to_qdrant

    names = routing_corpus
    corpus = _routed(RecordingClient(qdrant), names, legacy=legacy)
    rows = corpus.hybrid_search(QUERY, sparse_dict_to_qdrant({"7": 1.0}), top_k=50,
                                filter_dict=_in_paper_filters([ARXIV_PAPER, FORMAL]))
    assert _point_ids(rows) == {1, 2, 3, 11, 12, 13}


def test_in_paper_search_with_reviews_keeps_the_review_of_a_formal_paper(routing_corpus, qdrant):
    names = routing_corpus
    recorder = RecordingClient(qdrant)
    corpus = _routed(recorder, names, legacy=False)
    rows = corpus.search(QUERY, top_k=50, filter_dict=_in_paper_filters([FORMAL], include_reviews=True))
    assert _point_ids(rows) == {1, 2, 3, 21}
    assert sorted(c["collection"] for c in recorder.of("query_points")) == sorted(
        [names["papers"], names["reviews"]])


# =============================================================================================
# Opt #3 / #4 - min_rescore_pool reaches Qdrant; match_code_to_papers -> 160, OSS -> 100
# =============================================================================================

@pytest.fixture()
def production_rescore_env(monkeypatch):
    from core.storage import qdrant_store

    monkeypatch.setattr(qdrant_store, "QDRANT_PAPERS_DENSE_OVERSAMPLING", 4.0)
    monkeypatch.setattr(qdrant_store, "QDRANT_PAPERS_DENSE_MIN_RESCORE_POOL", 400)
    monkeypatch.setattr(qdrant_store, "QDRANT_ARXIV_DENSE_OVERSAMPLING", None)
    monkeypatch.setattr(qdrant_store, "QDRANT_ARXIV_DENSE_MIN_RESCORE_POOL", None)


def _oversamplings(recorder: RecordingClient) -> list[float]:
    values = []
    for call in recorder.of("query_points"):
        params = call.get("search_params")
        values.append(params.quantization.oversampling if params is not None and params.quantization else None)
    return values


def test_qdrant_store_search_sends_the_requested_rescore_pool(routing_corpus, qdrant, production_rescore_env):
    names = routing_corpus
    recorder = RecordingClient(qdrant)
    store = _store(recorder, names["papers"])

    default_rows = store.search(QUERY, top_k=20)
    assert _oversamplings(recorder) == [20.0]          # 400 / 20: unchanged default
    recorder.reset()
    rows = store.search(QUERY, top_k=20, min_rescore_pool=160)
    assert _oversamplings(recorder) == [8.0]           # 160 / 20
    assert [r["id"] for r in rows] == [r["id"] for r in default_rows]


def test_corpus_store_forwards_the_rescore_pool_to_every_routed_collection(
        routing_corpus, qdrant, production_rescore_env):
    names = routing_corpus
    recorder = RecordingClient(qdrant)
    corpus = _routed(recorder, names, legacy=False)
    both = {"source_type": "paper", "__exclude__": {"withdrawn": True}}   # match_code_to_papers' filter

    corpus.search(QUERY, top_k=20, filter_dict=dict(both))
    assert sorted(_oversamplings(recorder)) == [20.0, 20.0]
    recorder.reset()
    rows = corpus.search(QUERY, top_k=20, filter_dict=dict(both), min_rescore_pool=160)
    assert sorted(_oversamplings(recorder)) == [8.0, 8.0]
    assert _point_ids(rows) == {1, 2, 3, 11, 12, 13}

    recorder.reset()
    query_filter = qmodels.Filter(must=[qmodels.FieldCondition(
        key="paper_id", match=qmodels.MatchValue(value=FORMAL))])
    corpus.search(QUERY, top_k=20, query_filter=query_filter, min_rescore_pool=160)
    assert _oversamplings(recorder) == [8.0]


def test_match_code_to_papers_asks_for_a_160_point_rescore_pool(routing_corpus, qdrant, tmp_path,
                                                               production_rescore_env):
    from app.services.research_radar.code_to_papers import match_code_to_papers

    names = routing_corpus
    recorder = RecordingClient(qdrant)
    corpus = _routed(recorder, names, legacy=False)
    db = CatalogDb(tmp_path / "c2p.db")
    with db.session() as s:
        for pid in (FORMAL, ARXIV_PAPER):
            doc = Document(title=pid, file_path=f"/x/{pid}.md", source_type=SourceType.paper)
            s.add(doc)
            s.flush()
            s.add(Paper(paper_id=pid, doc_id=doc.id, title=f"Title {pid}", venue="ICLR", year=2025))

    result = match_code_to_papers(
        owner_user_id=OWNER,
        code="def polar_quantize(x):\n    return quantize_1_5bit(x)\n\n\ndef rescore(y):\n    return y * 2\n",
        language="python", top_k=10, corpus_store_getter=lambda: corpus,
        embed_fn=lambda texts: [QUERY for _ in texts], session_factory=db.session)

    assert {p["paper_id"] for p in result.papers} == {FORMAL, ARXIV_PAPER}
    values = _oversamplings(recorder)
    assert values and all(v == 8.0 for v in values), values        # max(4.0, 160 / 20)


@pytest.fixture(scope="module")
def public_code(qdrant):
    name = scratch_names("latency_public", roles=("public",))["public"]
    drop(qdrant, [name])
    qdrant.create_collection(
        collection_name=name,
        vectors_config={"dense": qmodels.VectorParams(size=DIM, distance=qmodels.Distance.COSINE)},
        sparse_vectors_config={"sparse": qmodels.SparseVectorParams()},
    )
    for key in ("source_id", "revision", "domain", "path", "language"):
        qdrant.create_payload_index(name, key, qmodels.PayloadSchemaType.KEYWORD, wait=True)
    try:
        yield name
    finally:
        drop(qdrant, [name])


def _public_store(recorder, name):
    from app.services.public_code.vector_store import PublicCodeVectorStore
    from core.code_kb.vector_records import CodeChunkVectorRecord

    store = PublicCodeVectorStore(collection_name=name, store=_store(recorder, name))
    records = [CodeChunkVectorRecord(rel_path=f"lib/segment_{i}.rs", language="rust", start_line=1,
                                     end_line=20, label=f"seg{i}", content=f"fn seg{i}() {{}}",
                                     code=f"fn seg{i}() {{}}") for i in range(12)]
    vectors = [_vec(0.80 + i / 100, seed=70_000 + i).tolist() for i in range(12)]
    store.upsert(source_id="qdrant", revision="rev1", domain="databases", items=records,
                 dense_vectors=vectors)
    return store


def test_public_code_dense_search_sends_the_requested_rescore_pool(public_code, qdrant, production_rescore_env):
    recorder = RecordingClient(qdrant)
    store = _public_store(recorder, public_code)
    recorder.reset()

    store.search(dense_vector=QUERY, top_k=10, active_revisions={"qdrant": "rev1"}, mode="dense")
    assert _oversamplings(recorder) == [40.0]            # 400 / 10: search_code unchanged
    recorder.reset()
    hits = store.search(dense_vector=QUERY, top_k=10, active_revisions={"qdrant": "rev1"},
                        mode="dense", min_rescore_pool=100)
    assert _oversamplings(recorder) == [10.0]            # 100 / 10
    assert len(hits) == 10


def test_find_oss_reference_asks_for_a_100_point_rescore_pool(public_code, qdrant, tmp_path, production_rescore_env):
    from app.services.code_kb.reuse import find_oss_reference
    from app.services.public_code.repository import PublicCodeRepository
    from core.db.models import PublicCodeSourceRecord

    recorder = RecordingClient(qdrant)
    store = _public_store(recorder, public_code)
    recorder.reset()
    db = CatalogDb(tmp_path / "oss.db")
    with db.session() as s:
        s.add(PublicCodeSourceRecord(source_id="qdrant", domain="databases", relative_path="qdrant",
                                     upstream_url="https://github.com/qdrant/qdrant",
                                     active_revision="rev1"))
    service = SimpleNamespace(_repository=PublicCodeRepository(session_factory=db.session),
                              _vector_store=store)

    result = find_oss_reference(
        owner_user_id=OWNER,
        code="def segment_search(points):\n    return sorted(points)\n\n\ndef rescore(x):\n    return x\n",
        threshold=0.5, top_k=10, public_search_service_getter=lambda: service,
        embed_fn=lambda texts: [QUERY for _ in texts])

    assert result.reference_implementations, result
    values = _oversamplings(recorder)
    assert values and all(v == 10.0 for v in values), values      # max(4.0, 100 / 10)


# =============================================================================================
# Post-implementation adversarial review (2027-01-01): server-side radar vs the scroll path
# =============================================================================================
#
# Differential tests: one dataset is scored twice, through the server-side fast path and
# through the original scroll + NumPy path (forced by lowering
# ``_SERVER_SIDE_MAX_FINGERPRINT_VECTORS`` to 0, which is exactly the pre-Opt-#2 code), and
# the hits (paper, coverage, blended score) plus ``papers_scanned`` must agree. The scroll
# path is production's behaviour before the change, so parity with it is the contract.

import app.services.research_radar.radar as radar_module  # noqa: E402
from core.db.models import ResearchRadarHit, ResearchRadarRun  # noqa: E402

ADV_OWNER = OWNER
# The float32 cosine of [0.6, 0.8, 0, ...] with E1: the stored vector is already unit in
# float32 (0.6f^2 + 0.8f^2 rounds to 1.0f), so Qdrant and NumPy both score it 0.6f exactly.
BOUNDARY = float(np.float32(0.6))


def _adv_create(client: QdrantClient, name: str, *, indexed: bool = True, segments: int | None = None) -> None:
    drop(client, [name])
    extra: dict[str, Any] = {}
    if segments:
        extra["optimizers_config"] = qmodels.OptimizersConfigDiff(default_segment_number=segments)
    client.create_collection(
        collection_name=name,
        vectors_config={"dense": qmodels.VectorParams(size=DIM, distance=qmodels.Distance.COSINE)},
        sparse_vectors_config={"sparse": qmodels.SparseVectorParams()},
        **extra,
    )
    if indexed:
        for key in ("paper_id", "source_type", "venue_tier", "venue", "doc_id"):
            client.create_payload_index(name, key, qmodels.PayloadSchemaType.KEYWORD, wait=True)
        client.create_payload_index(name, "level", qmodels.PayloadSchemaType.INTEGER, wait=True)
        client.create_payload_index(name, "withdrawn", qmodels.PayloadSchemaType.BOOL, wait=True)


def _adv_corpus(client, names) -> CorpusStore:
    return CorpusStore(papers=_store(client, names["papers"]), arxiv=_store(client, names["arxiv"]),
                       reviews=_store(client, names["reviews"]),
                       layout=CorpusLayout(split=True, papers_legacy_mixed=False))


def _adv_seed_sql(db: CatalogDb, pids) -> None:
    with db.session() as s:
        for pid in pids:
            doc = Document(title=pid, file_path=f"/x/{pid}.md", source_type=SourceType.paper)
            s.add(doc)
            s.flush()
            s.add(Paper(paper_id=pid, doc_id=doc.id, title=pid, venue="arXiv", year=2026,
                        venue_tier="preprint", arxiv_id=pid.removeprefix("arxiv-")))


def _adv_run(tmp_path, corpus, monkeypatch, *, tag: str, sql_pids, delta_ids, watches,
             force_scroll: bool, all_owners: bool = False, force: bool = True, delta_task_id: int = 7001,
             db: CatalogDb | None = None):
    """Run one sweep; ``watches`` = [(label, vectors, min_score, max_papers)].
    Returns (summary, {label: [(paper_id, coverage, score)]}, db)."""
    if db is None:
        db = CatalogDb(tmp_path / f"adv_{tag}_{'scroll' if force_scroll else 'server'}.db")
        _adv_seed_sql(db, sql_pids)
    radar = FixedFingerprintRadar(
        fixed={label: vectors for label, vectors, _m, _k in watches},
        session_factory=db.session, corpus_store_getter=lambda: corpus,
        embed_fn=lambda texts, priority="interactive": [E1.tolist() for _ in texts])
    labels: dict[str, str] = {}
    for label, _vectors, min_score, max_papers in watches:
        watch = radar.upsert_watch(owner_user_id=ADV_OWNER, topic_query=f"adversarial {label}",
                                   label=label, min_score=min_score, max_papers=max_papers)
        labels[watch["watch_key"]] = label
    with monkeypatch.context() as patch:
        if force_scroll:
            patch.setattr(radar_module, "_SERVER_SIDE_MAX_FINGERPRINT_VECTORS", 0)
        summary = radar.run_for_delta(
            delta_task_id=delta_task_id, new_paper_ids=list(delta_ids),
            owner_user_id=None if all_owners else ADV_OWNER, all_owners=all_owners, force=force)
    # summary.hits rounds score to 4 decimals (_hit_to_dict); compare the stored full-precision
    # blended score instead, so a 1-ulp difference is not hidden (or magnified) by rounding.
    with db.session() as s:
        full = {(r.watch_key, r.paper_id): float(r.score)
                for r in s.query(ResearchRadarHit).filter_by(delta_task_id=delta_task_id)}
    hits: dict[str, list[tuple[str, int, float]]] = {label: [] for label in labels.values()}
    for hit in summary.hits:
        hits[labels[hit["watch_key"]]].append(
            (hit["paper_id"], int(hit["coverage"]), full[(hit["watch_key"], hit["paper_id"])]))
    return summary, hits, db


def _adv_differential(tmp_path, client, names, monkeypatch, **kwargs):
    """(server summary, server hits, scroll summary, scroll hits, server recorder)."""
    recorder = RecordingClient(client)
    s_sum, s_hits, _ = _adv_run(tmp_path, _adv_corpus(recorder, names), monkeypatch, force_scroll=False, **kwargs)
    scroll_recorder = RecordingClient(client)
    f_sum, f_hits, _ = _adv_run(tmp_path, _adv_corpus(scroll_recorder, names), monkeypatch, force_scroll=True,
                                **kwargs)
    assert scroll_recorder.of("query_points") == [], "the forced scroll run took the server path"
    return s_sum, s_hits, f_sum, f_hits, recorder


def _assert_same_hits(s_sum, s_hits, f_sum, f_hits) -> None:
    assert s_hits.keys() == f_hits.keys()
    for label in f_hits:
        assert [(p, c) for p, c, _s in s_hits[label]] == [(p, c) for p, c, _s in f_hits[label]], label
        for (_p, _c, got), (_p2, _c2, want) in zip(s_hits[label], f_hits[label]):
            assert got == pytest.approx(want, abs=1e-6), label
    assert s_sum.papers_scanned == f_sum.papers_scanned
    assert s_sum.hits_found == f_sum.hits_found


# ---- (1) min_score boundary: Qdrant's score_threshold is strict, the scroll path is >= ----

BOUNDARY_PAPER, OTHER_PAPER = "arxiv-2613.00001", "arxiv-2613.00002"


@pytest.fixture(scope="module")
def boundary_corpus(qdrant):
    names = scratch_names("latency_adv_boundary")
    for name in names.values():
        _adv_create(qdrant, name)
    exact = np.zeros(DIM, dtype=np.float32)
    exact[0], exact[1] = 0.6, 0.8
    rows = [
        (BOUNDARY_PAPER, 2, _vec(0.90, 0.05, 0.05, seed=70_001)),
        (BOUNDARY_PAPER, 2, exact),                                  # point id 2: exactly BOUNDARY
        (OTHER_PAPER, 2, _vec(0.80, 0.05, 0.05, seed=70_002)),
    ]
    _upsert(qdrant, names["arxiv"], _points(rows, withdrawn_flag=False))
    try:
        yield names
    finally:
        drop(qdrant, list(names.values()))


def test_min_score_boundary_engine_facts_and_scroll_semantics(boundary_corpus, qdrant, tmp_path, monkeypatch):
    """Root-cause evidence for the boundary finding (passes today):
    * the chunk really scores exactly float32(0.6) in Qdrant;
    * Qdrant drops a point whose score EQUALS ``score_threshold`` (strict ``>``), keeps it one
      float32 ulp lower;
    * the pre-change scroll path keeps it (``w_max >= fp.min_score``): coverage 2."""
    names = boundary_corpus
    arxiv = names["arxiv"]
    full = qdrant.query_points(arxiv, query=E1.tolist(), using="dense", limit=10, with_payload=False,
                               search_params=qmodels.SearchParams(exact=True)).points
    scores = {p.id: p.score for p in full}
    assert np.float32(scores[2]) == np.float32(0.6), scores

    at = qdrant.query_points(arxiv, query=E1.tolist(), using="dense", limit=10, with_payload=False,
                             score_threshold=BOUNDARY, search_params=qmodels.SearchParams(exact=True)).points
    below = float(np.nextafter(np.float32(BOUNDARY), np.float32(-1.0)))
    under = qdrant.query_points(arxiv, query=E1.tolist(), using="dense", limit=10, with_payload=False,
                                score_threshold=below, search_params=qmodels.SearchParams(exact=True)).points
    assert 2 not in {p.id for p in at}, "Qdrant score_threshold became inclusive; the finding is moot"
    assert 2 in {p.id for p in under}

    _sum, hits, _db = _adv_run(tmp_path, _adv_corpus(qdrant, names), monkeypatch, tag="boundary_facts",
                               sql_pids=[BOUNDARY_PAPER, OTHER_PAPER], delta_ids=[BOUNDARY_PAPER, OTHER_PAPER],
                               watches=[("X", [E1.astype(np.float32)], BOUNDARY, 5)], force_scroll=True)
    assert [(p, c) for p, c, _s in hits["X"]] == [(BOUNDARY_PAPER, 2), (OTHER_PAPER, 1)]


def test_server_path_matches_scroll_at_the_min_score_boundary(boundary_corpus, qdrant, tmp_path, monkeypatch):
    s_sum, s_hits, f_sum, f_hits, _rec = _adv_differential(
        tmp_path, qdrant, boundary_corpus, monkeypatch, tag="boundary",
        sql_pids=[BOUNDARY_PAPER, OTHER_PAPER], delta_ids=[BOUNDARY_PAPER, OTHER_PAPER],
        watches=[("X", [E1.astype(np.float32)], BOUNDARY, 5)])
    _assert_same_hits(s_sum, s_hits, f_sum, f_hits)


# ---- (2) a paper collection without a `paper_id` keyword index ----------------------------

NOINDEX_PIDS = [f"arxiv-2613.1{i:04d}" for i in range(6)]


@pytest.fixture(scope="module")
def unindexed_corpus(qdrant):
    """Collections created bare, the way QdrantStore._ensure_collection creates a missing
    mixed-layout `papers` (no payload indexes at all)."""
    names = scratch_names("latency_adv_noindex")
    for name in names.values():
        _adv_create(qdrant, name, indexed=False)
    rows = []
    for i, pid in enumerate(NOINDEX_PIDS):
        rows += [(pid, 2, _vec(0.70 + 0.03 * i, 0.05, 0.05, seed=71_000 + 10 * i + k)) for k in range(3)]
    _upsert(qdrant, names["arxiv"], _points(rows, withdrawn_flag=False))
    try:
        yield names
    finally:
        drop(qdrant, list(names.values()))


def test_scroll_path_scores_a_collection_without_payload_indexes(unindexed_corpus, qdrant, tmp_path, monkeypatch):
    """Pre-change behaviour: filtered scroll needs no payload index."""
    summary, hits, _db = _adv_run(tmp_path, _adv_corpus(qdrant, unindexed_corpus), monkeypatch, tag="noindex_scroll",
                                  sql_pids=NOINDEX_PIDS, delta_ids=NOINDEX_PIDS,
                                  watches=[("N", [E1.astype(np.float32)], 0.62, 3)], force_scroll=True)
    assert [p for p, _c, _s in hits["N"]] == NOINDEX_PIDS[::-1][:3]
    assert summary.papers_scanned == 6


def test_server_path_survives_a_collection_without_a_paper_id_index(unindexed_corpus, qdrant, tmp_path, monkeypatch):
    s_sum, s_hits, f_sum, f_hits, _rec = _adv_differential(
        tmp_path, qdrant, unindexed_corpus, monkeypatch, tag="noindex",
        sql_pids=NOINDEX_PIDS, delta_ids=NOINDEX_PIDS,
        watches=[("N", [E1.astype(np.float32)], 0.62, 3)])
    _assert_same_hits(s_sum, s_hits, f_sum, f_hits)


# ---- (3) deleted / re-labelled points, every chunk above the threshold, several segments ----

CHURN_PIDS = [f"arxiv-2614.{p:05d}" for p in range(40)]
CHURN_OUTSIDER = "arxiv-2614.99999"


@pytest.fixture(scope="module")
def churned_corpus(qdrant):
    """40 papers x 6 chunks, all above 0.62, in a 4-segment collection written in small
    batches; then 2 chunks deleted from papers 0-9, 1 chunk of papers 10-19 re-labelled to a
    paper outside the delta, 1 chunk of papers 20-29 moved to level 3. ``limit=batch_total_n``
    is binding here (every chunk passes the threshold), so a facet count that still included
    deleted or re-labelled points would be harmless, and one that missed live points would
    drop coverage."""
    names = scratch_names("latency_adv_churn")
    for role, name in names.items():
        _adv_create(qdrant, name, segments=4 if role == "arxiv" else None)
    rows = []
    for p, pid in enumerate(CHURN_PIDS):
        for k in range(6):
            rows.append((pid, 1 if k == 0 else 2,
                         _vec(0.70 + 0.004 * p + 0.0007 * k, 0.05, 0.05, seed=80_000 + 10 * p + k)))
    points = _points(rows, withdrawn_flag=False)
    for start in range(0, len(points), 16):
        qdrant.upsert(names["arxiv"], points=points[start:start + 16], wait=True)

    def pid_of(p: int, k: int) -> int:
        return 1 + 6 * p + k                                  # _points: id = 1 + row index

    qdrant.delete(names["arxiv"], points_selector=qmodels.PointIdsList(
        points=[pid_of(p, k) for p in range(10) for k in (1, 2)]), wait=True)
    qdrant.set_payload(names["arxiv"], payload={"paper_id": CHURN_OUTSIDER},
                       points=[pid_of(p, 3) for p in range(10, 20)], wait=True)
    qdrant.set_payload(names["arxiv"], payload={"level": 3},
                       points=[pid_of(p, 4) for p in range(20, 30)], wait=True)
    assert qdrant.count(names["arxiv"], exact=True).count == 240 - 20
    try:
        yield names
    finally:
        drop(qdrant, list(names.values()))


@pytest.mark.parametrize("max_papers", [50, 3], ids=["all_papers", "fagin_early_stop"])
def test_server_path_matches_scroll_after_deletes_and_relabels(churned_corpus, qdrant, tmp_path, monkeypatch,
                                                               max_papers):
    s_sum, s_hits, f_sum, f_hits, rec = _adv_differential(
        tmp_path, qdrant, churned_corpus, monkeypatch, tag=f"churn{max_papers}",
        sql_pids=CHURN_PIDS + [CHURN_OUTSIDER], delta_ids=CHURN_PIDS,
        watches=[("C", [E1.astype(np.float32)], 0.62, max_papers)])
    assert rec.of("query_points"), "the server path was not taken"
    _assert_same_hits(s_sum, s_hits, f_sum, f_hits)
    coverage = {p: c for p, c, _s in f_hits["C"]}
    if max_papers == 50:
        assert len(coverage) == 40
        assert all(coverage[CHURN_PIDS[p]] == 4 for p in range(10))
        assert all(coverage[CHURN_PIDS[p]] == 5 for p in range(10, 30))
        assert all(coverage[CHURN_PIDS[p]] == 6 for p in range(30, 40))
    assert CHURN_OUTSIDER not in coverage
    assert s_sum.papers_scanned == 40


# ---- (4) exact ties: blended equal, broken by coverage then paper_id, at any Fagin batch ----

TIE_EXTRAS = {0: 0, 1: 2, 2: 1, 3: 3, 4: 0, 5: 2}
TIE_PIDS = [f"arxiv-2615.{t:05d}" for t in TIE_EXTRAS]
TIE_ORDER = [TIE_PIDS[3], TIE_PIDS[1], TIE_PIDS[5], TIE_PIDS[2], TIE_PIDS[0], TIE_PIDS[4]]


@pytest.fixture(scope="module")
def tie_corpus(qdrant):
    """Six papers share the SAME three top vectors (so every engine gives bit-equal scores and
    equal blended scores) and differ only in how many copies of a 0.65 chunk they carry:
    coverage 3/5/4/6/3/5. Expected order: coverage desc, then paper_id asc."""
    names = scratch_names("latency_adv_ties")
    for name in names.values():
        _adv_create(qdrant, name)
    top = [_vec(a, 0.05, 0.05, seed=90_000 + i) for i, a in enumerate((0.90, 0.85, 0.80))]
    extra = _vec(0.65, 0.05, 0.05, seed=90_010)
    rows = []
    for t, n_extra in TIE_EXTRAS.items():
        rows += [(TIE_PIDS[t], 2, v) for v in top] + [(TIE_PIDS[t], 2, extra)] * n_extra
    _upsert(qdrant, names["arxiv"], _points(rows, withdrawn_flag=False))
    try:
        yield names
    finally:
        drop(qdrant, list(names.values()))


@pytest.mark.parametrize("fagin_batch", [1, 2, 5, 256])
@pytest.mark.parametrize("max_papers", [1, 2, 3, 6])
def test_fagin_keeps_every_tied_candidate_at_any_batch_size(tie_corpus, qdrant, tmp_path, monkeypatch,
                                                            fagin_batch, max_papers):
    monkeypatch.setattr(radar_module, "_FAGIN_RETRIEVE_BATCH", fagin_batch)
    s_sum, s_hits, f_sum, f_hits, rec = _adv_differential(
        tmp_path, qdrant, tie_corpus, monkeypatch, tag=f"tie{fagin_batch}_{max_papers}",
        sql_pids=TIE_PIDS, delta_ids=TIE_PIDS,
        watches=[("T", [E1.astype(np.float32)], 0.62, max_papers)])
    assert rec.of("query_points"), "the server path was not taken"
    _assert_same_hits(s_sum, s_hits, f_sum, f_hits)
    assert [p for p, _c, _s in s_hits["T"]] == TIE_ORDER[:max_papers]
    assert len({s for _p, _c, s in s_hits["T"]}) == 1, "the blended scores were meant to tie exactly"


# ---- (5) 0-hit sweeps and deltas with no indexed paper -------------------------------------

def test_zero_hit_sweep_and_unindexed_delta_match_the_scroll_path(tie_corpus, qdrant, tmp_path, monkeypatch):
    far = (-E1).astype(np.float32)                            # cosine <= -0.65 with every chunk
    s_sum, s_hits, f_sum, f_hits, _rec = _adv_differential(
        tmp_path, qdrant, tie_corpus, monkeypatch, tag="zero_hit",
        sql_pids=TIE_PIDS, delta_ids=TIE_PIDS, watches=[("Z", [far], 0.62, 5)])
    _assert_same_hits(s_sum, s_hits, f_sum, f_hits)
    assert s_hits["Z"] == [] and s_sum.papers_scanned == 6

    ghosts = [f"arxiv-2615.9{i:04d}" for i in range(5)]       # in SQL, never indexed
    s_sum, s_hits, f_sum, f_hits, rec = _adv_differential(
        tmp_path, qdrant, tie_corpus, monkeypatch, tag="ghosts",
        sql_pids=ghosts, delta_ids=ghosts, watches=[("G", [E1.astype(np.float32)], 0.62, 5)])
    _assert_same_hits(s_sum, s_hits, f_sum, f_hits)
    assert s_hits["G"] == [] and s_sum.papers_scanned == 0
    assert rec.of("query_points") == [], "no scoring request is needed when the facet found no point"


# ---- (6) a failing query_points call leaves the delta retryable ----------------------------

class _FailingQueryClient(RecordingClient):
    def __init__(self, inner: QdrantClient, failures: int = 1):
        super().__init__(inner)
        self.failures = failures

    def __getattr__(self, name: str):
        if name == "query_points" and self.failures > 0:
            def boom(*_args, **_kwargs):
                self.failures -= 1
                raise RuntimeError("injected query_points failure")
            return boom
        return super().__getattr__(name)


def test_a_query_points_failure_marks_nothing_done_and_the_retry_matches_scroll(tie_corpus, qdrant, tmp_path,
                                                                             monkeypatch):
    watches = [("R", [E1.astype(np.float32)], 0.62, 3)]
    flaky = _FailingQueryClient(qdrant, failures=1)
    db = CatalogDb(tmp_path / "adv_retry.db")
    _adv_seed_sql(db, TIE_PIDS)
    with pytest.raises(RuntimeError, match="injected query_points failure"):
        _adv_run(tmp_path, _adv_corpus(flaky, tie_corpus), monkeypatch, tag="retry", sql_pids=TIE_PIDS,
                 delta_ids=TIE_PIDS, watches=watches, force_scroll=False, all_owners=True, force=False,
                 delta_task_id=7100, db=db)
    with db.session() as s:
        assert s.query(ResearchRadarRun).filter_by(delta_task_id=7100).one_or_none() is None

    summary, hits, _db = _adv_run(tmp_path, _adv_corpus(flaky, tie_corpus), monkeypatch, tag="retry",
                                  sql_pids=TIE_PIDS, delta_ids=TIE_PIDS, watches=watches, force_scroll=False,
                                  all_owners=True, force=False, delta_task_id=7100, db=db)
    assert not summary.already_completed
    assert [p for p, _c, _s in hits["R"]] == TIE_ORDER[:3]
    with db.session() as s:
        assert s.query(ResearchRadarRun).filter_by(delta_task_id=7100).one().status == "completed"
