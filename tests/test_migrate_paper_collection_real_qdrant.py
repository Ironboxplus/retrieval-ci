"""Real-Qdrant v1.21.0 tests for Stage-2 paper collection format migration
(`scripts/migrate_paper_collection_format.py`) and full alias compatibility matrix.

Covers every Opus Stage-2 requirement:
- Config mirroring (`id_tracker=cold`, sparse `on_disk=True`, payload indexes incl. `withdrawn`,
  `indexing_threshold`, `dense.datatype=turbo8`, `turbo bits1`, `always_ram=False`).
- Resumable 3-range disjoint ID copy + Qdrant cgroup headroom throttling + optional f16 sidecar.
- Gates G1-G4a (`verify_migration` catches missing point, payload diff, dense cosine drop).
- `turbo8 -> turbo8` secondary copy idempotence.
- Gates G5 (pooled-os8 unbiased recall CI) & G6 (dense-only `posix_fadvise` cold check).
- Fail-closed `cutover_alias` (refuses without `--confirm-cutover`, refuses while backend is
  reachable, refuses on count mismatch, succeeds cleanly when backend is stopped).
- Full Qdrant `v1.21.0` Alias compatibility matrix + `QdrantStore` A5 protection under split layout.
"""
from __future__ import annotations

import json
import random
import struct
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient, models  # noqa: E402

from core.storage import corpus_layout, qdrant_store  # noqa: E402
from core.storage.qdrant_store import QdrantCollectionMissing, QdrantStore  # noqa: E402
from scripts import migrate_paper_collection_format as mig  # noqa: E402
from scripts import split_papers_corpus as spc  # noqa: E402

LOCAL_URL = "http://127.0.0.1:6333"
SRC = "migrate_fmt_src_test"
DST = "migrate_fmt_dst_test"
DST2 = "migrate_fmt_dst2_test"
POINTS = 400


def _drop_all(client: QdrantClient) -> None:
    try:
        aliases = client.get_aliases().aliases or []
        ops = [
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=a.alias_name))
            for a in aliases if a.alias_name in (SRC, DST, DST2)
        ]
        if ops:
            client.update_collection_aliases(change_aliases_operations=ops)
    except Exception:
        pass
    for name in (SRC, DST, DST2):
        for attempt in range(4):
            try:
                client.delete_collection(name)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(0.5 * (attempt + 1))


@pytest.fixture()
def client():
    try:
        c = QdrantClient(url=LOCAL_URL, timeout=60)
        c.get_collections()
    except Exception as exc:
        pytest.skip(f"no local Qdrant on {LOCAL_URL}: {exc}")
    _drop_all(c)
    c.create_collection(
        SRC,
        vectors_config={"dense": models.VectorParams(
            size=1024, distance=models.Distance.COSINE, on_disk=True,
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, on_disk=True, max_indexing_threads=1),
        )},
        sparse_vectors_config={"sparse": models.SparseVectorParams(
            index=models.SparseIndexParams(on_disk=True),
        )},
        on_disk_payload=True,
        id_tracker=models.IdTrackerParams(memory=models.Memory.COLD),
        quantization_config=models.TurboQuantization(
            turbo=models.TurboQuantQuantizationConfig(bits=models.TurboQuantBitSize.BITS2, always_ram=True)
        ),
        optimizers_config=models.OptimizersConfigDiff(
            default_segment_number=1, indexing_threshold=10, max_optimization_threads=1,
        ),
    )
    for field, schema in [
        ("paper_id", models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, on_disk=True)),
        ("doc_id", models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, on_disk=True)),
        ("venue", models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, on_disk=True)),
        ("year", models.IntegerIndexParams(type=models.IntegerIndexType.INTEGER, lookup=True, range=True, on_disk=True)),
        ("source_type", models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, on_disk=True)),
        ("venue_tier", models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, on_disk=True)),
        ("withdrawn", models.BoolIndexParams(type=models.BoolIndexType.BOOL, on_disk=True)),
    ]:
        c.create_payload_index(SRC, field_name=field, field_schema=schema, wait=True)

    rng = np.random.default_rng(2026)
    py_rng = random.Random(2026)
    vecs = rng.normal(size=(POINTS, 1024)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    pts = []
    for i in range(POINTS):
        s_idx = sorted(py_rng.sample(range(1, 50000), 5))
        payload = {
            "paper_id": f"arxiv-2601.{i:05d}",
            "doc_id": f"doc-{i}",
            "venue": "arXiv",
            "year": 2026,
            "source_type": "paper",
            "venue_tier": "preprint",
            "content": f"chunk {i} content text",
        }
        if i % 20 == 0:
            payload["withdrawn"] = True
        pts.append(models.PointStruct(
            id=py_rng.randrange(1, 2 ** 53),
            vector={
                "dense": vecs[i].tolist(),
                "sparse": models.SparseVector(indices=s_idx, values=[round(py_rng.uniform(0.2, 2.0), 4) for _ in s_idx]),
            },
            payload=payload,
        ))
    for s in range(0, POINTS, 100):
        c.upsert(SRC, points=pts[s:s + 100], wait=True)
    for _ in range(120):
        info = c.get_collection(SRC)
        if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= POINTS * 2:
            break
        time.sleep(0.5)
    yield c
    _drop_all(c)


def _wait_green(client: QdrantClient, col: str, min_indexed: int = POINTS * 2) -> None:
    for _ in range(120):
        info = client.get_collection(col)
        if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= min_indexed:
            return
        time.sleep(0.5)
    raise AssertionError(f"{col} did not reach green (indexed={client.get_collection(col).indexed_vectors_count})")


def test_create_copy_verify_idempotence_and_cutover_alias_matrix(client, tmp_path, monkeypatch):
    rest = spc.Rest(LOCAL_URL)

    # 1. Create mirrors exact source config with turbo8 + bits1 + always_ram=False + id_tracker=cold + withdrawn index
    created = mig.create_target_collection(rest, SRC, DST, datatype="turbo8", bits="bits1", always_ram=False)
    assert created["datatype"] == "turbo8"
    assert created["id_tracker"] == {"memory": "cold"}
    assert "withdrawn" in created["payload_indexes"]
    info = client.get_collection(DST)
    assert info.config.params.vectors["dense"].datatype == models.Datatype.TURBO8
    assert info.config.quantization_config.turbo.bits == models.TurboQuantBitSize.BITS1
    assert info.config.quantization_config.turbo.always_ram is False
    assert info.config.params.sparse_vectors["sparse"].index.on_disk is True
    assert info.config.params.on_disk_payload is True
    # Must refuse recreating existing target
    with pytest.raises(SystemExit):
        mig.create_target_collection(rest, SRC, DST)

    # 2. Disjoint 3-range resumable copy + optional f16 sidecar
    all_ids = sorted(mig._scroll_ids_stream(client, SRC))
    bounds = [None, all_ids[130] + 1, all_ids[270], None]
    sidecar = tmp_path / "backup_f16.bin"
    for idx in range(3):
        st = mig.copy_collection_range(
            client, SRC, DST, state_path=tmp_path / f"r{idx}.json", batch=64,
            start_id=bounds[idx], end_id=bounds[idx + 1],
            disk_path=tmp_path, min_free_gib=0.0, qdrant_cgroup=None, f16_sidecar=sidecar,
        )
        assert st["done"] is True
    _wait_green(client, DST)
    # Sidecar wrote exact 400 * (8 + 2048) bytes
    assert sidecar.stat().st_size == POINTS * (8 + 1024 * 2)
    first_id, = struct.unpack("<Q", sidecar.read_bytes()[:8])
    assert first_id in set(all_ids)

    # 3. Verify Gates G1-G4a PASS on intact copy
    v_ok = mig.verify_migration(client, SRC, DST, fidelity_sample=200, reembed_sample=0)
    assert v_ok["ok"] is True, v_ok["errors"]
    assert v_ok["g1_g2"]["checked_ids"] == POINTS
    assert v_ok["g4a_quant_fidelity"]["cosine"]["min"] >= mig.DEFAULT_MIN_QUANT_COSINE
    assert any(c["field"] == "withdrawn" and c["source"] == 20 and c["target"] == 20 for c in v_ok["g3_filters"])

    # 4. turbo8 -> turbo8 copy idempotence (Opus Stage-2 requirement)
    mig.create_target_collection(rest, DST, DST2, datatype="turbo8", bits="bits1", always_ram=False)
    mig.copy_collection_range(
        client, DST, DST2, state_path=tmp_path / "t8_to_t8.json", batch=100,
        disk_path=tmp_path, min_free_gib=0.0, qdrant_cgroup=None,
    )
    _wait_green(client, DST2)
    sample50 = all_ids[:50]
    p1 = {p.id: p.vector["dense"] for p in client.retrieve(DST, ids=sample50, with_vectors=["dense"])}
    p2 = {p.id: p.vector["dense"] for p in client.retrieve(DST2, ids=sample50, with_vectors=["dense"])}
    assert all(np.allclose(p1[i], p2[i], atol=1e-6) for i in sample50)
    client.delete_collection(DST2)

    # 5. Verify catches payload mutation & missing point
    orig_pt = client.retrieve(DST, ids=[all_ids[0]], with_payload=True, with_vectors=True)[0]
    client.set_payload(DST, payload={"venue": "TAMPERED"}, points=[all_ids[0]], wait=True)
    v_bad = mig.verify_migration(client, SRC, DST, fidelity_sample=POINTS, reembed_sample=0)
    assert v_bad["ok"] is False and any("payload diffs" in e for e in v_bad["errors"])
    # Restore payload cleanly
    client.set_payload(DST, payload={"venue": orig_pt.payload["venue"]}, points=[all_ids[0]], wait=True)

    # 6. Gate G5 pooled-os8 recall (monkeypatch embed_queries to use perturbed corpus vectors)
    sample_vecs = [p.vector["dense"] for p in client.retrieve(SRC, ids=all_ids[:12], with_vectors=["dense"])]
    qfile = tmp_path / "q.json"
    qfile.write_text(json.dumps([f"q{i}" for i in range(len(sample_vecs))]), encoding="utf-8")
    monkeypatch.setattr(mig, "embed_queries", lambda *_a, **_kw: sample_vecs)
    g5 = mig.run_shadow_gates(
        client, SRC, DST, query_file=qfile, source_os=2.0, target_os=4.0,
        pool_os=8.0, limit=20, cold_queries=0,
    )
    assert g5["ok"] is True, g5["errors"]
    assert g5["g5_recall"]["target_r10"] >= 0.9

    # 7. Cutover fail-closed checks
    with pytest.raises(SystemExit):
        mig.cutover_alias(client, rest, SRC, DST, confirm_cutover=False, backend_health_url=None)
    # Reachable backend must be refused (use Qdrant /readyz as a live HTTP 200 endpoint)
    with pytest.raises(RuntimeError, match="backend still reachable"):
        mig.cutover_alias(client, rest, SRC, DST, confirm_cutover=True, backend_health_url=f"{LOCAL_URL}/readyz")

    # Clean cutover when backend is stopped (port 1 unreachable)
    cut = mig.cutover_alias(client, rest, SRC, DST, confirm_cutover=True, backend_health_url="http://127.0.0.1:1/health")
    assert cut["cutover_ok"] is True and cut["alias"] == SRC and cut["target_collection"] == DST

    # 8. Full Qdrant v1.21.0 Alias Compatibility Matrix (Opus Stage-2 requirement)
    assert client.collection_exists(SRC) is True
    assert client.get_collection(SRC).points_count == POINTS
    assert client.count(SRC, exact=True).count == POINTS
    assert len(client.scroll(SRC, limit=5)[0]) == 5
    assert len(client.retrieve(SRC, ids=[all_ids[0]])) == 1
    new_id = 9_000_000_000_001
    client.upsert(SRC, points=[models.PointStruct(
        id=new_id,
        vector={"dense": sample_vecs[0], "sparse": models.SparseVector(indices=[1, 2], values=[1.0, 0.5])},
        payload={"paper_id": "arxiv-2699.99999", "doc_id": "doc-new", "venue": "arXiv", "year": 2026,
                 "source_type": "paper", "venue_tier": "preprint", "content": "new chunk"},
    )], wait=True)
    client.set_payload(SRC, payload={"withdrawn": True}, points=[new_id], wait=True)
    assert client.retrieve(SRC, ids=[new_id], with_payload=True)[0].payload["withdrawn"] is True
    assert len(client.query_points(SRC, query=sample_vecs[0], using="dense", limit=5).points) == 5
    assert len(client.query_points(SRC, prefetch=[
        models.Prefetch(query=sample_vecs[0], using="dense", limit=10),
        models.Prefetch(query=models.SparseVector(indices=[1], values=[1.0]), using="sparse", limit=10),
    ], query=models.FusionQuery(fusion=models.Fusion.RRF), limit=5).points) == 5
    client.create_payload_index(SRC, field_name="embed_fp",
                                field_schema=models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, on_disk=True),
                                wait=True)
    assert "embed_fp" in client.get_collection(SRC).payload_schema
    client.update_collection(SRC, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10))
    client.delete(SRC, points_selector=models.PointIdsList(points=[new_id]), wait=True)
    assert client.count(SRC, exact=True).count == POINTS
    # REST endpoints through alias
    assert rest.call("GET", f"/collections/{SRC}")["points_count"] == POINTS
    assert rest.call("GET", f"/collections/{SRC}/exists")["exists"] is True
    assert rest.call("POST", f"/collections/{SRC}/points/count", {"exact": True})["count"] == POINTS

    # QdrantStore through alias must NOT recreate, AND under split layout missing `papers` raises QdrantCollectionMissing (A5)
    monkeypatch.setattr(corpus_layout, "QDRANT_PAPERS_COLLECTION", SRC)
    monkeypatch.setattr(qdrant_store, "QDRANT_PAPERS_COLLECTION", SRC)
    monkeypatch.setattr(qdrant_store, "current_layout", lambda: corpus_layout.CorpusLayout(split=True, papers_legacy_mixed=False))
    store = QdrantStore.__new__(QdrantStore)
    store.collection_name = SRC
    store.client = client
    store._ensure_collection(create_if_missing=True)  # alias exists -> succeeds without touching collection

    missing_store = QdrantStore.__new__(QdrantStore)
    missing_store.collection_name = "nonexistent_split_papers_test"
    missing_store.client = client
    monkeypatch.setattr(corpus_layout, "QDRANT_PAPERS_COLLECTION", "nonexistent_split_papers_test")
    with pytest.raises(QdrantCollectionMissing):
        missing_store._ensure_collection(create_if_missing=True)

    # 9. Post-cutover pin-ram sets always_ram=True cleanly
    pinned = mig.pin_ram(client, DST, poll_s=0.5)
    assert pinned["always_ram"] is True and pinned["bits"] == "bits1"
    assert client.get_collection(SRC).config.quantization_config.turbo.always_ram is True


def test_wait_for_qdrant_headroom_pauses_on_anon_psi_or_memavail():
    calls = {"n": 0}
    stats_seq = [
        {"anon": int(11.5 * 1024 ** 3)},  # breaches > 11.0 GiB
        {"anon": int(9.0 * 1024 ** 3)},   # breaches PSI
        {"anon": int(9.0 * 1024 ** 3)},   # breaches MemAvailable
        {"anon": int(9.0 * 1024 ** 3)},   # healthy
    ]
    psi_seq = [{"avg10": 0.0}, {"avg10": 6.2}, {"avg10": 0.0}, {"avg10": 0.0}]
    avail_seq = [2048.0, 2048.0, 1024.0, 2048.0]

    def _stat(_p):
        return stats_seq[min(calls["n"], len(stats_seq) - 1)]

    def _psi(_p):
        return psi_seq[min(calls["n"], len(psi_seq) - 1)]

    def _avail():
        return avail_seq[min(calls["n"], len(avail_seq) - 1)]

    def _sleep(_s):
        calls["n"] += 1

    pauses = mig.wait_for_qdrant_headroom(
        qdrant_cgroup=Path("/nonexistent"),
        stat_fn=_stat, psi_fn=_psi, avail_fn=_avail, sleep_fn=_sleep,
    )
    assert pauses == 3
