"""Real-Qdrant v1.21.0 tests for Stage-2 paper collection format migration
(`scripts/migrate_paper_collection_format.py`) and full alias compatibility matrix.

Covers every Opus, Neon, and Helium Stage-2 requirement:
- Config mirroring (`id_tracker=cold` server readback, sparse `on_disk=True`, payload indexes
  incl. `withdrawn`, `indexing_threshold`, `dense.datatype=turbo8`, `turbo bits1`, `always_ram=False`).
- Resumable 3-range disjoint ID copy + fail-closed Qdrant cgroup headroom throttling + per-range f16 sidecar.
- Gates G1-G4a (`verify_migration` hits full requested sample floor on 60-bit/53-bit IDs, verifies
  verbatim `payload_schema` + on-disk storage flags, catches payload diff, missing point, dense cosine drop).
- `turbo8 -> turbo8` secondary copy idempotence.
- Gates G5 (pooled-os8 unbiased recall CI on realistic clustered embeddings) & G6 (`drop_dense_raw_vectors_cache`
  advising `matrix.dat`, `tq_vectors.dat`, `vectors/*`, `tq_vectors/*` while preserving `quantized*`).
- Fail-closed `cutover_alias` (refuses without `--confirm-cutover`, refuses while backend is
  reachable, refuses when SQLite tasks are running/pending, refuses on count mismatch, succeeds cleanly).
- Full Qdrant `v1.21.0` Alias compatibility matrix (incl. `delete_payload`) + `QdrantStore` A5 protection.
- Post-cutover `pin_ram` confirming segment UUID rotation / `always_ram=True`.
"""
from __future__ import annotations

import json
import random
import sqlite3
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
TARGET_URL = "http://127.0.0.1:6335"
TARGET_GRPC_PORT = 6336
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
            hnsw_config=models.HnswConfigDiff(
                m=16, ef_construct=100, full_scan_threshold=10, on_disk=True, max_indexing_threads=1
            ),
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
    # Smooth low-rank semantic manifold (16-d subspace in 1024-d) mirrors real BGE-M3 geometry
    basis, _ = np.linalg.qr(rng.normal(size=(1024, 16)).astype(np.float32))
    vecs = rng.normal(size=(POINTS, 16)).astype(np.float32) @ basis.T + 0.05 * rng.normal(size=(POINTS, 1024)).astype(np.float32)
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
            id=py_rng.randrange(1, 2 ** 60),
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


def _make_tasks_db(path: Path, rows: list[tuple[int, str, str]]) -> Path:
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE tasks (id INTEGER PRIMARY KEY, task_type TEXT, status TEXT)")
        conn.executemany("INSERT INTO tasks VALUES (?, ?, ?)", rows)
        conn.commit()
    finally:
        conn.close()
    return path


def test_create_copy_verify_idempotence_and_cutover_alias_matrix(client, tmp_path, monkeypatch):
    rest = spc.Rest(LOCAL_URL)

    # 1. Create mirrors exact source config with turbo8 + bits1 + always_ram=False + server id_tracker=cold
    created = mig.create_target_collection(rest, SRC, DST, datatype="turbo8", bits="bits1", always_ram=False)
    assert created["datatype"] == "turbo8"
    assert "withdrawn" in created["payload_indexes"]
    info = client.get_collection(DST)
    assert info.config.params.vectors["dense"].datatype == models.Datatype.TURBO8
    assert info.config.params.id_tracker == models.IdTrackerParams(memory=models.Memory.COLD)
    assert info.config.quantization_config.turbo.bits == models.TurboQuantBitSize.BITS1
    assert info.config.quantization_config.turbo.always_ram is False
    assert info.config.params.sparse_vectors["sparse"].index.on_disk is True
    assert info.config.params.on_disk_payload is True
    with pytest.raises(SystemExit):
        mig.create_target_collection(rest, SRC, DST)

    # 2. Active SQLite task refuses copy; idle DB allows 3-range copy with distinct per-range f16 sidecars
    busy_db = _make_tasks_db(tmp_path / "busy.db", [(1, "ingest_pipeline", "running")])
    idle_db = _make_tasks_db(tmp_path / "idle.db", [(1, "ingest_pipeline", "completed")])
    with pytest.raises(RuntimeError, match="tasks are running/pending"):
        mig.copy_collection_range(
            client, SRC, DST, state_path=tmp_path / "blocked.json",
            disk_path=tmp_path, min_free_gib=0.0, qdrant_cgroup=None, tasks_db=busy_db,
        )

    all_ids = sorted(mig._scroll_ids_stream(client, SRC))
    bounds = [None, all_ids[130] + 1, all_ids[270], None]
    total_sidecar_bytes = 0
    seen_sidecar_ids = set()
    for idx in range(3):
        sidecar = tmp_path / f"backup_r{idx}.bin"
        st = mig.copy_collection_range(
            client, SRC, DST, state_path=tmp_path / f"r{idx}.json", batch=64,
            start_id=bounds[idx], end_id=bounds[idx + 1],
            disk_path=tmp_path, min_free_gib=0.0, qdrant_cgroup=None,
            f16_sidecar=sidecar, tasks_db=idle_db,
        )
        assert st["done"] is True
        raw = sidecar.read_bytes()
        total_sidecar_bytes += len(raw)
        stride = 8 + 1024 * 2
        assert len(raw) % stride == 0
        for off in range(0, len(raw), stride):
            pid, = struct.unpack("<Q", raw[off:off + 8])
            seen_sidecar_ids.add(pid)
    _wait_green(client, DST)
    assert total_sidecar_bytes == POINTS * (8 + 1024 * 2)
    assert seen_sidecar_ids == set(all_ids)

    # 3. Verify Gates G1-G4a PASS on intact copy & hit full requested sample count (Helium/Neon P0)
    v_ok = mig.verify_migration(client, SRC, DST, fidelity_sample=200, reembed_sample=0)
    assert v_ok["ok"] is True, v_ok["errors"]
    assert v_ok["g1_g2"]["checked_ids"] == POINTS
    assert v_ok["g3_schema_match"] is True
    assert v_ok["g4a_quant_fidelity"]["sampled"] == 200
    assert v_ok["g4a_quant_fidelity"]["cosine"]["count"] == 200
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

    # 5. Verify catches payload mutation, dense cosine drop, and missing point (Neon P2 #12)
    orig_pt = client.retrieve(DST, ids=[all_ids[0]], with_payload=True, with_vectors=True)[0]
    client.set_payload(DST, payload={"venue": "TAMPERED"}, points=[all_ids[0]], wait=True)
    v_bad = mig.verify_migration(client, SRC, DST, fidelity_sample=POINTS, reembed_sample=0)
    assert v_bad["ok"] is False and any("payload diffs" in e for e in v_bad["errors"])
    client.set_payload(DST, payload={"venue": orig_pt.payload["venue"]}, points=[all_ids[0]], wait=True)

    flipped = [-float(x) for x in orig_pt.vector["dense"]]
    client.upsert(DST, points=[models.PointStruct(
        id=orig_pt.id, vector={"dense": flipped, "sparse": orig_pt.vector["sparse"]}, payload=orig_pt.payload
    )], wait=True)
    v_cos_bad = mig.verify_migration(client, SRC, DST, fidelity_sample=POINTS, reembed_sample=0)
    assert v_cos_bad["ok"] is False and any("min dense cosine" in e for e in v_cos_bad["errors"])
    client.upsert(DST, points=[models.PointStruct(
        id=orig_pt.id, vector=orig_pt.vector, payload=orig_pt.payload
    )], wait=True)

    client.delete(DST, points_selector=models.PointIdsList(points=[all_ids[-1]]), wait=True)
    v_miss = mig.verify_migration(client, SRC, DST, fidelity_sample=POINTS, reembed_sample=0)
    assert v_miss["ok"] is False and any("exact count mismatch" in e for e in v_miss["errors"])
    with pytest.raises(RuntimeError, match="final G1/G2 failed"):
        mig.cutover_alias(
            client, rest, SRC, DST, confirm_cutover=True,
            backend_health_urls=("http://127.0.0.1:1/health",), tasks_db=idle_db,
        )
    # Restore missing point from source (single restored point stays in a tiny appendable
    # segment below indexing_threshold=10 KB, so accept G1's 98% indexed floor + GREEN/ok)
    src_last = client.retrieve(SRC, ids=[all_ids[-1]], with_payload=True, with_vectors=True)[0]
    client.upsert(DST, points=[models.PointStruct(id=src_last.id, vector=src_last.vector, payload=src_last.payload)], wait=True)
    _wait_green(client, DST, min_indexed=(POINTS - 2) * 2)

    # 6. Gate G5 pooled-os8 recall (clustered embeddings) + G6 fail-closed check when storage_path=None
    rng_q = np.random.default_rng(77)
    sample_vecs = [
        (np.asarray(p.vector["dense"], dtype=np.float32) + 0.05 * rng_q.normal(size=1024).astype(np.float32)).tolist()
        for p in client.retrieve(SRC, ids=all_ids[:20], with_vectors=["dense"])
    ]
    qfile = tmp_path / "q.json"
    qfile.write_text(json.dumps([f"q{i}" for i in range(len(sample_vecs))]), encoding="utf-8")
    monkeypatch.setattr(mig, "embed_queries", lambda *_a, **_kw: sample_vecs)
    with pytest.raises(ValueError, match="G6 requires --storage-path"):
        mig.run_shadow_gates(client, SRC, DST, query_file=qfile, cold_queries=5, storage_path=None)
    # Use limit=10 with source_os=1.0 vs target_os=4.0 so the 400-pt fixture isn't trivially
    # saturated at 1.000 (at limit=20 even os=1.0 gives top-10 an effective 2x oversampling).
    g5 = mig.run_shadow_gates(
        client, SRC, DST, query_file=qfile, source_os=1.0, target_os=4.0,
        pool_os=8.0, limit=10, cold_queries=0,
    )
    assert g5["ok"] is True, g5["errors"]
    assert g5["g5_recall"]["target_r10"] >= 0.9

    # 7. Cutover fail-closed checks: no confirm, reachable backend, busy tasks DB
    with pytest.raises(SystemExit):
        mig.cutover_alias(client, rest, SRC, DST, confirm_cutover=False, backend_health_urls=(), tasks_db=idle_db)
    with pytest.raises(RuntimeError, match="backend still reachable"):
        mig.cutover_alias(client, rest, SRC, DST, confirm_cutover=True,
                          backend_health_urls=(f"{LOCAL_URL}/readyz",), tasks_db=idle_db)
    with pytest.raises(RuntimeError, match="SQLite tasks still running/pending"):
        mig.cutover_alias(client, rest, SRC, DST, confirm_cutover=True,
                          backend_health_urls=("http://127.0.0.1:1/health",), tasks_db=busy_db)

    # Clean cutover when backend is stopped and task queue is idle
    cut = mig.cutover_alias(
        client, rest, SRC, DST, confirm_cutover=True,
        backend_health_urls=("http://127.0.0.1:1/health", "http://127.0.0.1:2/health"),
        tasks_db=idle_db,
    )
    assert cut["cutover_ok"] is True and cut["alias"] == SRC and cut["target_collection"] == DST

    # 8. Full Qdrant v1.21.0 Alias Compatibility Matrix (incl. delete_payload for withdrawn sync)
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
    client.delete_payload(SRC, keys=["withdrawn"], points=[new_id], wait=True)
    assert "withdrawn" not in client.retrieve(SRC, ids=[new_id], with_payload=True)[0].payload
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
    store._ensure_collection(create_if_missing=True)

    missing_store = QdrantStore.__new__(QdrantStore)
    missing_store.collection_name = "nonexistent_split_papers_test"
    missing_store.client = client
    monkeypatch.setattr(corpus_layout, "QDRANT_PAPERS_COLLECTION", "nonexistent_split_papers_test")
    with pytest.raises(QdrantCollectionMissing):
        missing_store._ensure_collection(create_if_missing=True)

    # 9. Post-cutover pin-ram refuses alias name, sets always_ram=True on physical target, and rotates segments
    with pytest.raises(RuntimeError, match="physical collection name"):
        mig.pin_ram(client, rest, SRC, storage_path=None, poll_s=0.5, timeout_s=30.0)
    pinned = mig.pin_ram(client, rest, DST, storage_path=None, poll_s=0.5, timeout_s=120.0)
    assert pinned["always_ram"] is True and pinned["bits"] == "bits1"
    assert pinned["uuids_rotated"] is True
    assert client.get_collection(SRC).config.quantization_config.turbo.always_ram is True
    # Calling pin_ram a second time short-circuits cleanly
    pinned2 = mig.pin_ram(client, rest, DST, storage_path=None, poll_s=0.5, timeout_s=30.0)
    assert pinned2["already_pinned"] is True


def test_drop_dense_raw_vectors_cache_matches_v121_layout_and_preserves_quantized(tmp_path):
    """Neon P0 #1: advises matrix.dat, tq_vectors.dat, vectors/*, tq_vectors/* while leaving
    quantized.data, quantized_data/*, *.json, and status.dat untouched."""
    base = tmp_path / "collections" / "c1" / "0" / "segments" / "seg0" / "vector_storage-dense"
    for rel in [
        "matrix.dat",
        "tq_vectors.dat",
        "vectors/chunk_0.mmap",
        "vectors/config.json",
        "vectors/status.dat",
        "tq_vectors/chunk_0.mmap",
        "tq_vectors/config.json",
        "quantized.data",
        "quantized.config.json",
        "quantized_data/chunk_0.mmap",
        "quantized_offsets_data/chunk_0.mmap",
    ]:
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 64)

    assert mig._is_raw_dense_vector_file("0/segments/seg0/vector_storage-dense/matrix.dat") is True
    assert mig._is_raw_dense_vector_file("0/segments/seg0/vector_storage-dense/tq_vectors.dat") is True
    assert mig._is_raw_dense_vector_file("0/segments/seg0/vector_storage-dense/vectors/chunk_0.mmap") is True
    assert mig._is_raw_dense_vector_file("0/segments/seg0/vector_storage-dense/tq_vectors/chunk_0.mmap") is True
    assert mig._is_raw_dense_vector_file("0/segments/seg0/vector_storage-dense/quantized.data") is False
    assert mig._is_raw_dense_vector_file("0/segments/seg0/vector_storage-dense/quantized_data/chunk_0.mmap") is False
    assert mig._is_raw_dense_vector_file("0/segments/seg0/vector_storage-dense/vectors/config.json") is False
    assert mig._is_raw_dense_vector_file("0/segments/seg0/vector_storage-dense/vectors/status.dat") is False
    assert mig.drop_dense_raw_vectors_cache(tmp_path, "c1") == 4

    # Opus 3b: symmetric --fadvise-hnsw also advises vector_index-dense/{graph.bin,links*.bin}
    # while leaving hnsw_config.json and quantized* untouched
    idx_dir = tmp_path / "collections" / "c1" / "0" / "segments" / "seg0" / "vector_index-dense"
    for rel in ("graph.bin", "links_compressed.bin", "hnsw_config.json"):
        p = idx_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"h" * 64)
    assert mig._is_dense_hnsw_links_file("0/segments/seg0/vector_index-dense/graph.bin") is True
    assert mig._is_dense_hnsw_links_file("0/segments/seg0/vector_index-dense/links_compressed.bin") is True
    assert mig._is_dense_hnsw_links_file("0/segments/seg0/vector_index-dense/hnsw_config.json") is False
    assert mig.drop_dense_raw_vectors_cache(tmp_path, "c1", include_hnsw=False) == 4
    assert mig.drop_dense_raw_vectors_cache(tmp_path, "c1", include_hnsw=True) == 6


def test_wait_for_qdrant_headroom_pauses_and_fails_closed():
    calls = {"n": 0}
    stats_seq = [
        {"anon": int(11.5 * 1024 ** 3)},  # breaches > 11.0 GiB
        {"anon": int(9.0 * 1024 ** 3)},   # breaches PSI
        {"anon": int(9.0 * 1024 ** 3)},   # breaches MemAvailable
        {"anon": int(9.0 * 1024 ** 3)},   # healthy
    ]
    psi_seq = [{"avg10": 0.0}, {"avg10": 6.2}, {"avg10": 0.0}, {"avg10": 0.0}]
    avail_seq = [2048.0, 2048.0, 1024.0, 2048.0]

    pauses = mig.wait_for_qdrant_headroom(
        qdrant_cgroup=Path("/mock"),
        stat_fn=lambda _p: stats_seq[min(calls["n"], 3)],
        psi_fn=lambda _p: psi_seq[min(calls["n"], 3)],
        avail_fn=lambda: avail_seq[min(calls["n"], 3)],
        sleep_fn=lambda _s: calls.__setitem__("n", calls["n"] + 1),
    )
    assert pauses == 3

    # Fail-closed when cgroup/meminfo is unreadable (Helium/Neon P1)
    with pytest.raises(RuntimeError, match="memory.stat"):
        mig.wait_for_qdrant_headroom(
            qdrant_cgroup=Path("/missing"), stat_fn=lambda _p: {}, psi_fn=lambda _p: {"avg10": 0.0}, avail_fn=lambda: 2048.0
        )
    with pytest.raises(RuntimeError, match="memory.pressure"):
        mig.wait_for_qdrant_headroom(
            qdrant_cgroup=Path("/missing"), stat_fn=lambda _p: {"anon": 100}, psi_fn=lambda _p: {}, avail_fn=lambda: 2048.0
        )
    with pytest.raises(RuntimeError, match="MemAvailable"):
        mig.wait_for_qdrant_headroom(
            qdrant_cgroup=Path("/missing"), stat_fn=lambda _p: {"anon": 100}, psi_fn=lambda _p: {"avg10": 0.0}, avail_fn=lambda: None
        )


def test_cross_instance_create_copy_and_probe_cmd_real_qdrant(client, tmp_path):
    """Opus Phase 2B-2 offload: cross-instance create (--always-ram, --default-segment-number,
    --max-segment-size-kb), cross-instance copy with real --probe-cmd (local /bin/sh -c, no mocks),
    and fail-closed rejections on single-instance subcommands & unreadable/busy probes."""
    try:
        t_client = QdrantClient(url=TARGET_URL, grpc_port=TARGET_GRPC_PORT, prefer_grpc=True, timeout=60)
        t_client.get_collections()
    except Exception as exc:
        pytest.skip(f"no second local Qdrant on {TARGET_URL}: {exc}")

    _drop_all(t_client)
    try:
        # 1. Cross-instance --target-url/--target-grpc-port rejected on single-instance subcommands
        #    and malformed/incomplete target overrides fail closed (Neon P1 #2/#3)
        for forbidden_argv in (
            ["--url", LOCAL_URL, "--target-url", TARGET_URL, "verify", "--source", SRC, "--target", DST],
            ["--url", LOCAL_URL, "--target-url", TARGET_URL, "gate", "--source", SRC, "--target", DST, "--query-file", str(tmp_path / "q.json")],
            ["--url", LOCAL_URL, "--target-url", TARGET_URL, "cutover", "--source", SRC, "--target", DST, "--confirm-cutover"],
            ["--url", LOCAL_URL, "--target-url", TARGET_URL, "pin-ram", "--target", DST],
            ["--url", LOCAL_URL, "--target-url", TARGET_URL, "copy", "--source", SRC, "--target", DST, "--state", str(tmp_path / "x.json")],
            ["--url", LOCAL_URL, "--target-grpc-port", str(TARGET_GRPC_PORT), "create", "--source", SRC, "--target", DST],
            ["--url", LOCAL_URL, "--target-url", "   ", "create", "--source", SRC, "--target", DST],
            ["--url", LOCAL_URL, "--target-url", TARGET_URL, "--target-grpc-port", "0", "copy", "--source", SRC, "--target", DST, "--state", str(tmp_path / "x.json")],
            ["--url", LOCAL_URL, "--target-url", TARGET_URL, "--target-grpc-port", str(TARGET_GRPC_PORT), "copy", "--source", SRC, "--target", DST, "--state", str(tmp_path / "x.json"), "--probe-interval-s", "nan"],
            ["--url", LOCAL_URL, "--target-url", TARGET_URL, "--target-grpc-port", str(TARGET_GRPC_PORT), "copy", "--source", SRC, "--target", DST, "--state", str(tmp_path / "x.json"), "--probe-interval-s", "inf"],
            ["--url", LOCAL_URL, "--target-url", TARGET_URL, "--target-grpc-port", str(TARGET_GRPC_PORT), "copy", "--source", SRC, "--target", DST, "--state", str(tmp_path / "x.json"), "--probe-interval-s", "-1"],
        ):
            with pytest.raises(SystemExit):
                mig.main(forbidden_argv)

        # 2. Cross-instance create with --always-ram + explicit segment bounds (30 / 512000)
        rc = mig.main([
            "--url", LOCAL_URL, "--grpc-port", "6334",
            "--target-url", TARGET_URL, "--target-grpc-port", str(TARGET_GRPC_PORT),
            "create", "--source", SRC, "--target", DST,
            "--datatype", "turbo8", "--bits", "bits1",
            "--always-ram", "--default-segment-number", "2", "--max-segment-size-kb", "512000",
        ])
        assert rc == 0
        assert client.collection_exists(DST) is False
        assert t_client.collection_exists(DST) is True
        t_info = t_client.get_collection(DST)
        assert t_info.config.params.vectors["dense"].datatype == models.Datatype.TURBO8
        assert t_info.config.quantization_config.turbo.bits == models.TurboQuantBitSize.BITS1
        assert t_info.config.quantization_config.turbo.always_ram is True
        assert t_info.config.optimizer_config.default_segment_number == 2
        assert t_info.config.optimizer_config.max_segment_size == 512000
        assert t_info.config.params.id_tracker == models.IdTrackerParams(memory=models.Memory.COLD)
        assert t_info.config.params.sparse_vectors["sparse"].index.on_disk is True
        assert "withdrawn" in (t_info.payload_schema or {})

        # 3. Real probe files (no mocks) for --probe-cmd "" (/bin/sh -c on Linux)
        fake_cg = tmp_path / "qdrant.service"
        fake_cg.mkdir()
        (fake_cg / "memory.stat").write_text(f"anon {int(8.5 * 1024 ** 3)}\nfile 1048576\n", encoding="utf-8")
        (fake_cg / "memory.pressure").write_text("some avg10=0.12 avg60=0.05 avg300=0.01 total=100\n", encoding="utf-8")
        fake_mem = tmp_path / "meminfo"
        fake_mem.write_text("MemTotal:       16384000 kB\nMemAvailable:    3145728 kB\n", encoding="utf-8")

        st_p, psi_p, avail_p = mig.read_headroom_via_probe((), fake_cg, meminfo_path=fake_mem)
        assert st_p["anon"] == int(8.5 * 1024 ** 3)
        assert psi_p["avg10"] == pytest.approx(0.12)
        assert avail_p == pytest.approx(3072.0)

        # Missing cgroup file fails closed
        with pytest.raises(RuntimeError, match="probe command exited"):
            mig.read_headroom_via_probe((), tmp_path / "missing_cg", meminfo_path=fake_mem)

        # Real SQLite tasks probe: busy refuses, missing refuses, idle passes
        busy_db = _make_tasks_db(tmp_path / "busy.db", [(7, "ingest_pipeline", "running")])
        idle_db = _make_tasks_db(tmp_path / "idle.db", [(7, "ingest_pipeline", "completed")])
        assert len(mig.find_active_tasks_via_probe((), busy_db)) == 1
        assert mig.find_active_tasks_via_probe((), idle_db) == []
        with pytest.raises(RuntimeError, match="probe command exited"):
            mig.find_active_tasks_via_probe((), tmp_path / "no_such.db")

        with pytest.raises(RuntimeError, match="tasks are running/pending"):
            mig.main([
                "--url", LOCAL_URL, "--grpc-port", "6334",
                "--target-url", TARGET_URL, "--target-grpc-port", str(TARGET_GRPC_PORT),
                "copy", "--source", SRC, "--target", DST,
                "--state", str(tmp_path / "blocked_remote.json"),
                "--disk-path", str(tmp_path), "--min-free-gib", "0",
                "--qdrant-cgroup", str(fake_cg), "--tasks-db", str(busy_db),
                "--probe-cmd", "",
            ])

        # 4. Cross-instance copy via CLI with real --probe-cmd "" and --probe-interval-s 1.0
        rc = mig.main([
            "--url", LOCAL_URL, "--grpc-port", "6334",
            "--target-url", TARGET_URL, "--target-grpc-port", str(TARGET_GRPC_PORT),
            "copy", "--source", SRC, "--target", DST,
            "--state", str(tmp_path / "cross_state.json"),
            "--batch", "128",
            "--disk-path", str(tmp_path), "--min-free-gib", "0",
            "--qdrant-cgroup", str(fake_cg),
            "--max-qdrant-anon-gib", "11.0", "--max-qdrant-psi", "5.0", "--min-mem-avail-gib", "0.1",
            "--tasks-db", str(idle_db),
            "--probe-cmd", "", "--probe-interval-s", "1.0",
        ])
        assert rc == 0
        _wait_green(t_client, DST)
        assert t_client.count(DST, exact=True).count == POINTS

        # Verify bit-exact ID set, payload, sparse, and turbo8 dense cosine >= 0.99981 across instances
        src_ids = sorted(mig._scroll_ids_stream(client, SRC))
        dst_ids = sorted(mig._scroll_ids_stream(t_client, DST))
        assert src_ids == dst_ids
        sample_ids = src_ids[:50]
        src_pts = {p.id: p for p in client.retrieve(SRC, ids=sample_ids, with_payload=True, with_vectors=True)}
        dst_pts = {p.id: p for p in t_client.retrieve(DST, ids=sample_ids, with_payload=True, with_vectors=True)}
        for pid in sample_ids:
            assert src_pts[pid].payload == dst_pts[pid].payload
            cos = spc._vector_cosine(src_pts[pid].vector["dense"], dst_pts[pid].vector["dense"])
            assert cos >= mig.DEFAULT_MIN_QUANT_COSINE
            assert spc._same_vector(src_pts[pid].vector["sparse"], dst_pts[pid].vector["sparse"])

        # pin_ram on an already always_ram=True target immediately short-circuits
        t_rest = spc.Rest(TARGET_URL)
        pin_res = mig.pin_ram(t_client, t_rest, DST, storage_path=None, poll_s=0.5, timeout_s=30.0)
        assert pin_res["already_pinned"] is True and pin_res["always_ram"] is True
    finally:
        _drop_all(t_client)


def test_g1_ratio_error_caps_source_tombstones():
    """Opus G1 fix: source tombstones inflating indexed/points > expected_vpp (e.g. arxiv 2.0346 > 2)
    must not reject a clean copy (1.9997), while still failing under-indexed or over-bound targets."""
    base, err = mig._g1_ratio_error(2.0346, 1.9997, 2)
    assert base == pytest.approx(2.0) and err is None

    # Resynced target carrying the same tombstone ratio as source also passes
    base, err = mig._g1_ratio_error(2.0333, 2.0333, 2)
    assert base == pytest.approx(2.0) and err is None

    base, err = mig._g1_ratio_error(2.0346, 1.95, 2)
    assert base == pytest.approx(2.0) and err is not None and "indexed/points ratio mismatch" in err

    base, err = mig._g1_ratio_error(2.0, 2.05, 2)
    assert base == pytest.approx(2.0) and err is not None and "indexed/points ratio mismatch" in err

    base, err = mig._g1_ratio_error(1.5, 1.5, 2)
    assert base == pytest.approx(1.5) and err is None

    base, err = mig._g1_ratio_error(1.0, 1.0, 1)
    assert base == pytest.approx(1.0) and err is None


def test_chunked_g5_fallback_f32_cache_and_split_g6_real_qdrant(client, tmp_path, monkeypatch):
    """Opus split-G5/G6 contract: chunked G5 JSONL + aggregate + exact f32 cache fallback
    after source deletion (3c) + symmetric split G6 source->target baseline check (3a/3b)."""
    rest = spc.Rest(LOCAL_URL)
    mig.create_target_collection(rest, SRC, DST, datatype="turbo8", bits="bits1", always_ram=False)
    mig.copy_collection_range(
        client, SRC, DST, state_path=tmp_path / "cp.json", batch=128,
        disk_path=tmp_path, min_free_gib=0.0, qdrant_cgroup=None,
    )
    _wait_green(client, DST)

    all_ids = sorted(mig._scroll_ids_stream(client, SRC))
    rng_q = np.random.default_rng(123)
    sample_vecs = [
        (np.asarray(p.vector["dense"], dtype=np.float32) + 0.05 * rng_q.normal(size=1024).astype(np.float32)).tolist()
        for p in client.retrieve(SRC, ids=all_ids[:16], with_vectors=["dense"])
    ]
    qfile = tmp_path / "q16.json"
    qfile.write_text(json.dumps([f"q{i}" for i in range(len(sample_vecs))]), encoding="utf-8")
    monkeypatch.setattr(mig, "embed_queries", lambda _url, texts, **_kw: [sample_vecs[int(t[1:])] for t in texts])

    # 1. Chunked G5 (2 chunks of 8) writing per-query JSONL + exact f32 cache -> aggregate
    g5_jsonl = tmp_path / "g5.jsonl"
    f32_cache = tmp_path / "g5_f32.jsonl"
    c1 = mig.run_shadow_gates(
        client, SRC, DST, query_file=qfile, source_os=1.0, target_os=4.0,
        pool_os=8.0, limit=10, query_offset=0, query_count=8, cold_queries=0,
        g5_jsonl=g5_jsonl, g5_f32_cache=f32_cache,
    )
    assert c1["ok"] is True and c1["g5_recall"]["partial_chunk"] is True and c1["g5_recall"]["query_count"] == 8
    # Incomplete aggregate fails closed
    with pytest.raises(RuntimeError, match="8/16 queries missing"):
        mig.aggregate_g5_jsonl(g5_jsonl, expected_queries=16)

    c2 = mig.run_shadow_gates(
        client, SRC, DST, query_file=qfile, source_os=1.0, target_os=4.0,
        pool_os=8.0, limit=10, query_offset=8, query_count=8, cold_queries=0,
        g5_jsonl=g5_jsonl, g5_f32_cache=f32_cache,
    )
    assert c2["ok"] is True and c2["g5_recall"]["partial_chunk"] is True
    agg = mig.aggregate_g5_jsonl(g5_jsonl, expected_queries=16)
    assert agg["ok"] is True, agg["errors"]
    assert agg["queries"] == 16 and agg["g5_recall"]["target_r10"] >= 0.9

    # 2. Split G6 source baseline -> fail-closed symmetry check -> target against baseline
    # Use a synthetic storage tree matching v1.21.0 layout so fadvise works in CI container
    fake_storage = tmp_path / "qdrant_storage"
    for col, vfile in ((SRC, "matrix.dat"), (DST, "tq_vectors.dat")):
        seg = fake_storage / "collections" / col / "0" / "segments" / "seg0"
        (seg / "vector_storage-dense").mkdir(parents=True, exist_ok=True)
        (seg / "vector_storage-dense" / vfile).write_bytes(b"v" * 4096)
        (seg / "vector_index-dense").mkdir(parents=True, exist_ok=True)
        (seg / "vector_index-dense" / "links_compressed.bin").write_bytes(b"l" * 4096)

    base_path = tmp_path / "g6_src.json"
    src_g6 = mig.run_shadow_gates(
        client, SRC, DST, query_file=qfile, source_os=1.0, target_os=4.0,
        limit=10, cold_queries=5, storage_path=fake_storage, qdrant_pid=None,
        g6_role="source", fadvise_hnsw=True, qdrant_cgroup=None,
    )
    assert src_g6["ok"] is True and src_g6["g6_cold"]["include_hnsw"] is True
    assert "captured_at" in src_g6["g6_cold"]["env_snapshot"]
    assert src_g6["g6_cold"]["source"]["fadvise_files"] == 2
    assert "target" not in src_g6["g6_cold"]
    base_path.write_text(json.dumps(src_g6), encoding="utf-8")

    # Conflicting flag combinations fail closed (Neon P1 #1)
    with pytest.raises(ValueError, match="cannot be combined with G5 flags"):
        mig.run_shadow_gates(
            client, SRC, DST, query_file=qfile, cold_queries=5, storage_path=fake_storage,
            g6_role="source", g5_jsonl=g5_jsonl,
        )
    with pytest.raises(ValueError, match="partial G5 chunk.*--cold-queries 0"):
        mig.run_shadow_gates(
            client, SRC, DST, query_file=qfile, query_offset=0, query_count=4,
            cold_queries=5, storage_path=fake_storage,
        )
    with pytest.raises(ValueError, match="requires --cold-queries 0"):
        mig.run_shadow_gates(
            client, SRC, DST, query_file=qfile, cold_queries=5, storage_path=fake_storage,
            g5_from_f32_cache=f32_cache,
        )
    with pytest.raises(ValueError, match="only valid with --g6-role target"):
        mig.run_shadow_gates(
            client, SRC, DST, query_file=qfile, cold_queries=5, storage_path=fake_storage,
            g6_role="source", g6_baseline=base_path,
        )

    # Symmetry mismatch and invalid/un-evicted baseline fail closed (Neon P1 #3)
    with pytest.raises(RuntimeError, match="G6 symmetry violation"):
        mig.run_shadow_gates(
            client, SRC, DST, query_file=qfile, source_os=1.0, target_os=4.0,
            limit=10, cold_queries=5, storage_path=fake_storage, qdrant_pid=None,
            g6_role="target", g6_baseline=base_path, fadvise_hnsw=False, qdrant_cgroup=None,
        )
    bad_base = tmp_path / "g6_bad.json"
    bad_doc = json.loads(json.dumps(src_g6))
    bad_doc["g6_cold"]["source"]["zero_read_queries"] = 2
    bad_base.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(RuntimeError, match="zero_read_queries"):
        mig.run_shadow_gates(
            client, SRC, DST, query_file=qfile, source_os=1.0, target_os=4.0,
            limit=10, cold_queries=5, storage_path=fake_storage, qdrant_pid=None,
            g6_role="target", g6_baseline=bad_base, fadvise_hnsw=True, qdrant_cgroup=None,
        )

    tgt_g6 = mig.run_shadow_gates(
        client, SRC, DST, query_file=qfile, source_os=1.0, target_os=4.0,
        limit=10, cold_queries=5, storage_path=fake_storage, qdrant_pid=None,
        cold_p95_ratio_limit=100.0, g6_role="target", g6_baseline=base_path,
        fadvise_hnsw=True, qdrant_cgroup=None,
    )
    assert tgt_g6["ok"] is True, tgt_g6["errors"]
    assert tgt_g6["g6_cold"]["target"]["fadvise_files"] == 2
    assert "p95_ratio" in tgt_g6["g6_cold"]

    # 3. Opus 3c: delete source completely, drop 1 vector from row 0 of cache to exercise fallback fill,
    #    then run chunked replay writing replay JSONL + aggregate (Neon P1 #2 & P2 #5)
    client.delete_collection(SRC)
    cache_lines = [json.loads(l) for l in f32_cache.read_text(encoding="utf-8").splitlines() if l.strip()]
    first_key = next(iter(cache_lines[0]["f32_vecs"]))
    cache_lines[0]["f32_vecs"].pop(first_key)
    f32_cache.write_text("\n".join(json.dumps(r) for r in cache_lines) + "\n", encoding="utf-8")

    replay_jsonl = tmp_path / "g5_replay.jsonl"
    for off in (0, 8):
        r_chunk = mig.run_shadow_gates(
            client, SRC, DST, query_file=qfile, source_os=1.0, target_os=4.0,
            pool_os=8.0, limit=10, query_offset=off, query_count=8, cold_queries=0,
            g5_jsonl=replay_jsonl, g5_from_f32_cache=f32_cache,
        )
        assert r_chunk["ok"] is True and r_chunk["g5_recall"]["partial_chunk"] is True
    replay_agg = mig.aggregate_g5_jsonl(replay_jsonl, expected_queries=16)
    assert replay_agg["ok"] is True, replay_agg["errors"]
    assert replay_agg["g5_recall"]["fallback_filled_ids"] >= 1
    assert replay_agg["g5_recall"]["target_r10"] == pytest.approx(agg["g5_recall"]["target_r10"], abs=1e-4)

    # Small --limit replay against wider cached s_got slices s_got[:limit] cleanly (Opus limit=10/50 check)
    replay_small = mig.run_shadow_gates(
        client, SRC, DST, query_file=qfile, source_os=1.0, target_os=4.0,
        pool_os=8.0, limit=5, cold_queries=0, g5_from_f32_cache=f32_cache,
    )
    assert 0.0 <= replay_small["g5_recall"]["source_r100"] <= 1.0
    assert 0.0 <= replay_small["g5_recall"]["target_r100"] <= 1.0


def test_non_paper_forced_on_disk_resync_and_scoped_point_gates(client, tmp_path):
    """Opus Phase 2B-3: non-paper migration (journal/code/public_code/reviews) forces on-disk
    HNSW + cold id_tracker + by_segment rescoring, verifies custom G3 filter fields, resyncs
    concurrent inserts/payload-overwrites/deletes, and runs scoped point-query G5 gates."""
    np_src = "migrate_nonpaper_src_test"
    np_dst = "migrate_nonpaper_dst_test"
    rest = spc.Rest(LOCAL_URL)
    for name in (np_src, np_dst):
        try:
            client.delete_collection(name)
        except Exception:
            pass

    try:
        # Deliberately mirror journal_chunks: hnsw_config.on_disk=False, no vector-level hnsw_config,
        # scalar int8 always_ram=True quantization.
        client.create_collection(
            np_src,
            vectors_config={"dense": models.VectorParams(size=1024, distance=models.Distance.COSINE, on_disk=True)},
            sparse_vectors_config={"sparse": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=True))},
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, full_scan_threshold=10, on_disk=False),
            on_disk_payload=True,
            id_tracker=models.IdTrackerParams(memory=models.Memory.COLD),
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, always_ram=True)
            ),
            optimizers_config=models.OptimizersConfigDiff(
                default_segment_number=1, indexing_threshold=10, max_optimization_threads=1,
            ),
        )
        # Deliberately include a legacy on_disk=False payload index ("path") to verify
        # create/verify/cutover promote it cleanly to on_disk=True without aborting cutover.
        for field, on_disk in (("owner_user_id", True), ("project", True), ("path", False)):
            client.create_payload_index(
                np_src, field_name=field,
                field_schema=models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, on_disk=on_disk),
                wait=True,
            )

        rng = np.random.default_rng(20261226)
        py_rng = random.Random(20261226)
        basis, _ = np.linalg.qr(rng.normal(size=(1024, 12)).astype(np.float32))
        n_pts = 120
        vecs = rng.normal(size=(n_pts, 12)).astype(np.float32) @ basis.T + 0.05 * rng.normal(size=(n_pts, 1024)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        ids = sorted(py_rng.sample(range(1000, 2 ** 60 - 1000), n_pts))
        pts = []
        for i, pid in enumerate(ids):
            scope_idx = i % 3
            s_idx = sorted(py_rng.sample(range(1, 20000), 4))
            pts.append(models.PointStruct(
                id=pid,
                vector={
                    "dense": vecs[i].tolist(),
                    "sparse": models.SparseVector(indices=s_idx, values=[1.0] * 4),
                },
                payload={
                    "owner_user_id": f"owner-{scope_idx}",
                    "project": f"/repo-{scope_idx}",
                    "path": f"src/mod_{i % 10}.py",
                    "content": f"def fn_{i}(): return {i}",
                },
            ))
        client.upsert(np_src, points=pts, wait=True)
        _wait_green(client, np_src, min_indexed=n_pts * 2)

        # 1. create_target_collection MUST override hnsw.on_disk -> True and set rescoring_strategy=by_segment
        created = mig.create_target_collection(
            rest, np_src, np_dst, datatype="turbo8", bits="bits1_5", always_ram=True,
            default_segment_number=2, max_segment_size_kb=512000, rescoring_strategy="by_segment",
        )
        assert created["rescoring_strategy"] == "by_segment"
        dst_doc = rest.call("GET", f"/collections/{np_dst}")
        assert dst_doc["config"]["rescoring_strategy"] == "by_segment"
        assert dst_doc["config"]["hnsw_config"]["on_disk"] is True
        assert dst_doc["config"]["params"]["vectors"]["dense"]["hnsw_config"]["on_disk"] is True
        assert dst_doc["config"]["params"]["id_tracker"] == {"memory": "cold"}
        assert dst_doc["config"]["quantization_config"]["turbo"] == {"bits": "bits1_5", "always_ram": True}

        mig.copy_collection_range(
            client, np_src, np_dst, state_path=tmp_path / "np_copy.json", batch=64,
            disk_path=tmp_path, min_free_gib=0.0, qdrant_cgroup=None, tasks_db=None,
        )
        _wait_green(client, np_dst, min_indexed=n_pts * 2)

        # 2. verify_migration with explicit domain filter_fields PASSES; unknown field fails closed
        v_ok = mig.verify_migration(
            client, np_src, np_dst, fidelity_sample=n_pts, reembed_sample=0,
            expected_datatype="turbo8", expected_bits="bits1_5",
            expected_rescoring_strategy="by_segment",
            filter_fields=["owner_user_id", "project", "path"], rest=rest,
        )
        assert v_ok["ok"] is True, v_ok["errors"]
        assert {c["field"] for c in v_ok["g3_filters"]} == {"owner_user_id", "project", "path"}

        v_bad_field = mig.verify_migration(
            client, np_src, np_dst, fidelity_sample=20, reembed_sample=0,
            expected_datatype="turbo8", expected_bits="bits1_5",
            filter_fields=["nonexistent_field"], rest=rest,
        )
        assert v_bad_field["ok"] is False and any("not in payload_schema" in e for e in v_bad_field["errors"])

        # 3. resync_collection catches concurrent insert, same-ID payload overwrite, and delete
        new_ids = [ids[-1] + 10, ids[-1] + 20]
        new_pts = [
            models.PointStruct(
                id=nid,
                vector={"dense": vecs[0].tolist(), "sparse": models.SparseVector(indices=[1, 2], values=[1.0, 1.0])},
                payload={"owner_user_id": "owner-0", "project": "/repo-0", "path": "src/new.py", "content": f"new {nid}"},
            )
            for nid in new_ids
        ]
        client.upsert(np_src, points=new_pts, wait=True)
        client.set_payload(np_src, payload={"content": "UPDATED_CONTENT"}, points=ids[:2], wait=True)
        client.delete(np_src, points_selector=models.PointIdsList(points=ids[-2:]), wait=True)

        rs = mig.resync_collection(client, np_src, np_dst, qdrant_cgroup=None, tasks_db=None)
        assert rs["upserted_missing"] == 2
        assert rs["upserted_changed"] == 2
        assert rs["deleted_extra"] == 2
        _wait_green(client, np_dst, min_indexed=(n_pts - 4) * 2)

        v_after = mig.verify_migration(
            client, np_src, np_dst, fidelity_sample=n_pts, reembed_sample=0,
            expected_datatype="turbo8", expected_bits="bits1_5",
            filter_fields=["owner_user_id", "project", "path"], rest=rest,
        )
        assert v_after["ok"] is True, v_after["errors"]

        # 4. Scoped point-query G5 gate (unfiltered + scope-filtered)
        # Note: np_src has exact f32 with only 40 pts/scope (source_r10 == 1.0000), so a single
        # 1e-4 turbo8 tie flip yields point_diff=-1/180; verify >=0.98 recall on both legs directly.
        g_filt = mig.run_shadow_gates(
            client, np_src, np_dst, sample_point_queries=18,
            scope_filter_fields=["owner_user_id", "project"],
            source_os=2.0, target_os=4.0, target_min_rescore_pool=400,
            pool_os=8.0, limit=10, cold_queries=0,
        )
        assert g_filt["queries"] == 18
        assert g_filt["g5_recall"]["source_r10"] >= 0.98 and g_filt["g5_recall"]["target_r10"] >= 0.98
        assert g_filt["g5_recall"]["ci_r10"]["point_diff"] >= -0.02
        g_unfilt = mig.run_shadow_gates(
            client, np_src, np_dst, sample_point_queries=18,
            source_os=2.0, target_os=4.0, target_min_rescore_pool=400,
            pool_os=8.0, limit=10, cold_queries=0,
        )
        assert g_unfilt["queries"] == 18
        assert g_unfilt["g5_recall"]["source_r10"] >= 0.98 and g_unfilt["g5_recall"]["target_r10"] >= 0.98
        assert g_unfilt["g5_recall"]["ci_r10"]["point_diff"] >= -0.02

        # 5. cutover_alias succeeds even when legacy source had an on_disk=False payload index
        cut = mig.cutover_alias(
            client, rest, np_src, np_dst,
            confirm_cutover=True, backend_health_urls=(), tasks_db=None,
        )
        assert cut["cutover_ok"] is True and cut["aliases"][np_src] == np_dst
    finally:
        try:
            aliases = client.get_aliases().aliases or []
            ops = [
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=a.alias_name))
                for a in aliases if a.alias_name in (np_src, np_dst)
            ]
            if ops:
                client.update_collection_aliases(change_aliases_operations=ops)
        except Exception:
            pass
        for name in (np_src, np_dst):
            try:
                client.delete_collection(name)
            except Exception:
                pass
