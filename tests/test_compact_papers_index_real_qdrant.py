"""Real-Qdrant checks of the compact papers copy (scripts/compact_papers_index.py).

The copy is what a later production switch would serve from, so the properties that
matter are about stored data, not bookkeeping: every point arrives with identical
payload, dense and sparse vectors; an interrupted copy resumes from its checkpoint
without loss; the collection is born with the pinned compact quantization and
on-disk payload indexes the compact instance depends on; and indexing stays off
until the copy is complete.

Skipped unless a local Qdrant is reachable on loopback.
"""
from __future__ import annotations

import random
import shutil
import sys
import time

import pytest

pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http import models  # noqa: E402

from scripts import compact_papers_index as compact  # noqa: E402

# Loopback only, hardcoded: never resolved from settings/QDRANT_URL.
LOCAL_URL = "http://127.0.0.1:6333"
SOURCE = "compact_copy_source_test"
TARGET = "compact_copy_target_test"
POINTS = 600


def _drop(client: QdrantClient, name: str, attempts: int = 4) -> None:
    # Windows Qdrant can leave the data directory behind; deleting an unregistered
    # name clears it, so this is safe to call unconditionally.
    for attempt in range(attempts):
        try:
            client.delete_collection(name)
            return
        except Exception:  # noqa: BLE001
            if attempt == attempts - 1:
                raise
            time.sleep(0.5 * (attempt + 1))


def _payload(i: int) -> dict:
    return {"doc_id": f"doc-{i // 3}", "paper_id": f"paper-{i // 3}", "source_type": "paper",
            "level": i % 3, "venue": "ICLR", "year": 2020 + i % 5, "venue_tier": "A",
            "content": f"chunk {i} — 中文 text"}


@pytest.fixture()
def client():
    try:
        c = QdrantClient(url=LOCAL_URL, timeout=60)
        c.get_collections()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no local Qdrant on {LOCAL_URL}: {exc}")
    for name in (SOURCE, TARGET):
        _drop(c, name)
    c.create_collection(
        SOURCE,
        vectors_config={"dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    rng = random.Random(7)
    points = []
    for i in range(POINTS):
        ids = sorted(rng.sample(range(1, 250000), 5))
        points.append(models.PointStruct(
            id=rng.randrange(1, 2**53),
            vector={"dense": [rng.gauss(0, 1) for _ in range(1024)],
                    "sparse": models.SparseVector(indices=ids,
                                                  values=[rng.random() for _ in ids])},
            payload=_payload(i)))
    for start in range(0, POINTS, 200):
        c.upsert(SOURCE, points=points[start:start + 200], wait=True)
    yield c
    for name in (SOURCE, TARGET):
        _drop(c, name)


def _all(client: QdrantClient, name: str) -> dict:
    out, offset = {}, None
    while True:
        page, offset = client.scroll(name, limit=256, offset=offset, with_payload=True,
                                     with_vectors=True)
        out.update({p.id: p for p in page})
        if offset is None:
            return out


@pytest.mark.parametrize("grpc_port", [None, 6334], ids=["rest", "grpc"])
def test_interrupted_copy_resumes_to_an_identical_compact_collection(client, tmp_path,
                                                                     grpc_port):
    state = tmp_path / "copy_state.json"
    compact.create_compact_papers(client, TARGET, compact._variants()["turbo_bits2"],
                                  indexing_threads=1)
    # Production runs the copy over gRPC, whose point/vector types differ from REST.
    transport = compact._client(LOCAL_URL, grpc_port)

    first = compact.copy_points(transport, SOURCE, transport, TARGET, state_path=state,
                                batch=128, limit=256)
    assert first["done"] is False and first["copied"] == 256 and first["offset"] is not None
    assert client.count(TARGET, exact=True).count == 256

    final = compact.copy_points(transport, SOURCE, transport, TARGET, state_path=state,
                                batch=128)
    assert final["done"] is True and final["copied"] == POINTS

    source, target = _all(client, SOURCE), _all(client, TARGET)
    assert set(target) == set(source)
    for pid, src in source.items():
        dst = target[pid]
        assert dst.payload == src.payload
        assert dst.vector["dense"] == pytest.approx(src.vector["dense"], abs=1e-6)
        assert dst.vector["sparse"].indices == src.vector["sparse"].indices
        assert dst.vector["sparse"].values == pytest.approx(src.vector["sparse"].values)


def test_disjoint_id_ranges_together_copy_every_point_exactly_once(client, tmp_path):
    compact.create_compact_papers(client, TARGET, compact._variants()["turbo_bits2"],
                                  indexing_threads=1)
    ids = sorted(_all(client, SOURCE))
    # Split points that are not themselves point ids, plus one that is, so both the
    # "bound falls between ids" and "bound equals an id" cases are exercised.
    bounds = [None, ids[200] + 1, ids[400], None]
    states = []
    for i in range(3):
        states.append(compact.copy_points(
            client, SOURCE, client, TARGET, state_path=tmp_path / f"range{i}.json", batch=64,
            start_id=bounds[i], end_id=bounds[i + 1]))
    assert all(s["done"] for s in states)
    assert [s["copied"] for s in states] == [201, 199, 200]
    assert sorted(_all(client, TARGET)) == ids


def test_copy_stops_resumably_when_free_disk_falls_below_the_floor(client, tmp_path):
    compact.create_compact_papers(client, TARGET, compact._variants()["turbo_bits2"],
                                  indexing_threads=1)
    state = tmp_path / "copy_state.json"
    impossible_floor = shutil.disk_usage(tmp_path).total + 1
    stopped = compact.copy_points(client, SOURCE, client, TARGET, state_path=state, batch=64,
                                  disk_path=tmp_path, min_free_bytes=impossible_floor)
    assert stopped["stopped"] == "low disk" and stopped["done"] is False
    assert stopped["copied"] == 0 and client.count(TARGET, exact=True).count == 0

    resumed = compact.copy_points(client, SOURCE, client, TARGET, state_path=state, batch=64,
                                  disk_path=tmp_path, min_free_bytes=0)
    assert resumed["done"] is True and "stopped" not in resumed
    assert client.count(TARGET, exact=True).count == POINTS


def test_compact_collection_is_born_pinned_disk_safe_and_indexing(client):
    compact.create_compact_papers(client, TARGET, compact._variants()["turbo_bits2"],
                                  indexing_threads=1)
    info = client.get_collection(TARGET)
    turbo = info.config.quantization_config.turbo
    assert turbo.bits == models.TurboQuantBitSize.BITS2 and turbo.always_ram is True
    dense = info.config.params.vectors["dense"]
    assert dense.on_disk is True and dense.hnsw_config.on_disk is False
    assert info.config.params.sparse_vectors["sparse"].index.on_disk is True
    assert info.config.params.on_disk_payload is True
    # Indexing on from birth: unoptimized segments hold their sparse/payload indexes
    # on the heap, which is what got the copy oomd-killed with indexing off.
    assert info.config.optimizer_config.indexing_threshold == \
        compact.PRODUCTION_INDEXING_THRESHOLD_KB
    assert set(info.payload_schema) == set(compact.PAYLOAD_INDEX_FIELDS)
    assert "content" not in info.payload_schema
    for field, schema in info.payload_schema.items():
        assert schema.params.on_disk is True, field


def test_existing_target_is_never_recreated(client):
    compact.create_compact_papers(client, TARGET, compact._variants()["turbo_bits2"],
                                  indexing_threads=1)
    client.upsert(TARGET, points=[models.PointStruct(
        id=1, vector={"dense": [0.1] * 1024}, payload=_payload(1))], wait=True)
    with pytest.raises(SystemExit):
        compact.create_compact_papers(client, TARGET, compact._variants()["turbo_bits2"],
                                      indexing_threads=1)
    assert client.count(TARGET, exact=True).count == 1


@pytest.mark.parametrize("argv", [
    ["copy", "--quantization", "turbo_bits2", "--state", "s.json",
     "--target-url", "http://127.0.0.1:16333"],
    ["copy", "--quantization", "turbo_bits2", "--state", "s.json", "--target-grpc-port", "16334"],
    ["trial", "--report", "r.json", "--target-url", "http://127.0.0.1:16333/"],
    ["probe", "--target-url", "http://127.0.0.1:16333"],
    ["prepare-base", "--target-storage", "/tmp", "--work-dir", "/tmp", "--query-file", "q.json",
     "--target-grpc-port", "16334"],
    ["copy-dense-variant", "--target-storage", "/tmp", "--collection", "x", "--variant", "turbo8_bits1",
     "--target-url", "http://127.0.0.1:16333"],
    ["patch-quant", "--target-storage", "/tmp", "--collection", "x", "--variant", "f32_bits1",
     "--target-url", "http://127.0.0.1:16333"],
    ["patch-id-tracker", "--collection", "x", "--memory", "cold", "--target-grpc-port", "16334"],
    ["eval-variant", "--target-storage", "/tmp", "--collection", "x", "--work-dir", "/tmp",
     "--report", "r.json", "--target-url", "http://127.0.0.1:16333"],
    ["eval-variant", "--target-storage", "/tmp", "--collection", "x", "--work-dir", "/tmp",
     "--report", "r.json", "--target-url", "http://127.0.0.1:16333/collections"],
    ["eval-variant", "--target-storage", "/home/arc/retrival-4090-migration/retrival/data/indices/qdrant_server",
     "--collection", "papers", "--work-dir", "/tmp", "--report", "r.json", "--target-url", "http://127.0.0.1:16335"],
    ["drop-collection", "--collection", "x", "--target-url", "http://127.0.0.1:16333"],
])
def test_cli_refuses_production_as_target(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["compact_papers_index.py", *argv])
    with pytest.raises(SystemExit) as exc:
        compact.main()
    assert exc.value.code == 2


def test_exact_topk_tracker_matches_qdrant_exact_search(client):
    pts = _all(client, SOURCE)
    rng = random.Random(99)
    queries = [[rng.gauss(0, 1) for _ in range(1024)] for _ in range(8)]
    tracker = compact.ExactTopKTracker(queries, limit=50)
    ids = list(pts.keys())
    tracker.update(ids[:250], [pts[i].vector["dense"] for i in ids[:250]])
    tracker.update(ids[250:], [pts[i].vector["dense"] for i in ids[250:]])
    client_top = tracker.top_k_ids()

    exact_params = models.SearchParams(exact=True, quantization=models.QuantizationSearchParams(ignore=True))
    overlaps = []
    for qvec, c_ids in zip(queries, client_top):
        srv_ids = [int(p.id) for p in client.query_points(
            SOURCE, query=qvec, using="dense", limit=50, search_params=exact_params).points]
        overlaps.append(len(set(c_ids) & set(srv_ids)) / 50.0)
    assert min(overlaps) >= 0.999


def test_client_rrf_matches_qdrant_server_rrf_exact(client):
    pts = _all(client, SOURCE)
    sample_pt = next(iter(pts.values()))
    q_dense = sample_pt.vector["dense"]
    q_sparse = sample_pt.vector["sparse"]

    got_d = [int(p.id) for p in client.query_points(
        SOURCE, query=q_dense, using="dense", limit=60).points]
    got_s = [int(p.id) for p in client.query_points(
        SOURCE, query=q_sparse, using="sparse", limit=60).points]
    sc = compact.rrf_scores([got_d, got_s], k=2)
    client_fused = compact.rrf_fuse([got_d, got_s], k=2, limit=40)

    srv_fused = [int(p.id) for p in client.query_points(
        SOURCE,
        prefetch=[
            models.Prefetch(query=q_dense, using="dense", limit=60),
            models.Prefetch(query=q_sparse, using="sparse", limit=60),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=40,
    ).points]
    # Tie-order-tolerant exact RRF score equivalence + top-1 match (Neon P1 #6).
    assert compact.rrf_lists_score_equivalent(client_fused, srv_fused, sc) is True
    assert client_fused[0] == srv_fused[0]
    assert set(client_fused[:20]) == set(srv_fused[:20])


def test_api_probe_runs_f16_turbo8_turbo4_with_bits1_and_patches_on_real_qdrant(client):
    res = compact.run_api_probe(client, source=None, sample=300)
    assert res["sample_points"] == 300
    for key in ("f16_bits1", "turbo8_bits1", "turbo4_bits1"):
        v = res["variants"][key]
        assert v["created_ok"] is True
        assert v["patch_bits1_to_bits1_5_ok"] is True
        assert v["patch_id_tracker_cold_ok"] is True
        assert v["exact_top1_id"] is not None
        assert v["rescore_top1_id"] is not None
    assert res["variants"]["f16_bits1"]["readback_cosine_vs_f32"]["min"] >= 0.999
    assert res["variants"]["turbo8_bits1"]["readback_cosine_vs_f32"]["min"] >= 0.99
    assert res["variants"]["turbo4_bits1"]["readback_cosine_vs_f32"]["mean"] < (
        res["variants"]["f16_bits1"]["readback_cosine_vs_f32"]["mean"]
    )
    # Probe must clean up all temporary collections it created.
    existing = {c.name for c in client.get_collections().collections}
    assert not any(name.startswith(f"{compact.TRIAL_PREFIX}probe_") for name in existing)


def test_paired_bootstrap_ci_and_watchdog_c5_abort_triggers(tmp_path):
    from scripts import qdrant_trial_watchdog as wd

    # Paired bootstrap CI
    base = [0.90] * 100
    better = [0.91] * 100
    worse = [0.85] * 100
    assert compact.paired_bootstrap_ci(base, better, ci_floor=-0.005)["passed"] is True
    assert compact.paired_bootstrap_ci(base, worse, ci_floor=-0.005)["passed"] is False

    # Disk breakdown
    cdir = tmp_path / "collections" / "c1" / "0"
    (cdir / "vector_storage").mkdir(parents=True)
    (cdir / "vector_storage" / "quantized.data").write_bytes(b"x" * 100)
    (cdir / "vector_storage" / "chunk_0.dat").write_bytes(b"y" * 200)
    bd = compact.collection_disk_breakdown(tmp_path, "c1")
    assert bd["total_bytes"] == 300 and bd["quantized_bytes"] == 100 and bd["vectors_bytes"] == 200

    # Watchdog C5 triggers (Opus Q1 + PSI hierarchy fix: app.slice>=5%, prod>=5%, user some/full>=25%, trial>=20%)
    th = wd.WatchdogThresholds()
    ev = wd.WatchdogEvaluator(th, baseline_pswpin_pps=10.0, initial_trial_high_events=0)
    ok_sample = wd.WatchdogSample(
        ts=100.0, mem_available_mib=1800.0, user_avg10=1.0, prod_qdrant_avg10=0.0,
        trial_avg10=2.0, trial_anon_mib=250.0, trial_events_high=0, pswpin_pps=20.0,
        app_slice_avg10=0.0, user_full_avg10=0.0,
    )
    assert ev.check(ok_sample) is None
    assert "MemAvailable" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "mem_available_mib": 700.0})) or "")
    # Regression from live Step 4d: user=12.03 / trial=11.3 / app=0.0 must NOT trigger
    assert ev.check(wd.WatchdogSample(**{
        **ok_sample.__dict__, "user_avg10": 12.03, "user_full_avg10": 11.3,
        "trial_avg10": 11.3, "app_slice_avg10": 0.0, "prod_qdrant_avg10": 0.0,
    })) is None
    assert "user@1001 memory.pressure some" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "user_avg10": 25.0})) or "")
    assert "user@1001 memory.pressure full" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "user_full_avg10": 25.0})) or "")
    # app.slice >= 5.0% triggers and takes precedence over trial_avg10 >= 20.0%
    assert "app.slice" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "app_slice_avg10": 5.0, "trial_avg10": 21.0})) or "")
    assert "trial slice memory.pressure" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "trial_avg10": 21.0})) or "")
    # Fail-closed when production/user PSI is unreadable (None)
    assert "app.slice memory.pressure unreadable" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "app_slice_avg10": None})) or "")
    assert "prod Qdrant memory.pressure unreadable" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "prod_qdrant_avg10": None})) or "")
    assert "user@1001 memory.pressure unreadable" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "user_full_avg10": None})) or "")
    # `high` increase (e.g. clean page-cache reclaim at MemoryHigh) must NOT trigger, only track delta
    assert ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "trial_events_high": 60})) is None
    assert ev.high_delta == 60
    # Hard pressure / OOM events MUST trigger
    assert "memory.events max" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "trial_events_max": 1})) or "")
    assert "memory.events oom_kill" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "trial_events_oom_kill": 1})) or "")
    assert "prod Qdrant" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "prod_qdrant_avg10": 5.5})) or "")
    assert "anon" in (ev.check(wd.WatchdogSample(**{**ok_sample.__dict__, "trial_anon_mib": 620.0})) or "")
    # Sustained pswpin >= 30s triggers; brief spike does not
    ev2 = wd.WatchdogEvaluator(th, baseline_pswpin_pps=10.0)
    assert ev2.check(wd.WatchdogSample(**{**ok_sample.__dict__, "ts": 10.0, "pswpin_pps": 300.0})) is None
    assert ev2.check(wd.WatchdogSample(**{**ok_sample.__dict__, "ts": 35.0, "pswpin_pps": 300.0})) is None
    assert "pswpin" in (ev2.check(wd.WatchdogSample(**{**ok_sample.__dict__, "ts": 41.0, "pswpin_pps": 300.0})) or "")

    # Slice nesting path (systemd.slice(5)) + slice restart counter re-baseline for fatal events
    from pathlib import Path
    nested = wd.slice_cgroup_path(Path("/sys/fs/cgroup/user@1001.service"), "qdrant-trial.slice")
    assert nested.as_posix().endswith("/qdrant.slice/qdrant-trial.slice")
    ev3 = wd.WatchdogEvaluator(th, initial_trial_events={"high": 5, "max": 5, "oom_kill": 2})
    assert ev3.check(wd.WatchdogSample(**{**ok_sample.__dict__, "trial_events_high": 0, "trial_events_max": 0, "trial_events_oom_kill": 0})) is None
    assert "memory.events max" in (ev3.check(wd.WatchdogSample(**{**ok_sample.__dict__, "trial_events_max": 1})) or "")
    assert "memory.events oom_kill" in (ev3.check(wd.WatchdogSample(**{**ok_sample.__dict__, "trial_events_max": 1, "trial_events_oom_kill": 1})) or "")

    # run_preflight fails closed when cgroup PSI files are missing/unreadable
    pf = wd.run_preflight(
        duration_s=0.0, min_free_disk_gib=0.0, disk_path=tmp_path, ports=(), api_base=None,
        user_cgroup=tmp_path / "missing_user",
        app_slice_cgroup=tmp_path / "missing_app",
        prod_qdrant_cgroup=tmp_path / "missing_prod",
    )
    assert pf["ok"] is False
    assert any("unreadable user cgroup PSI" in e for e in pf["errors"])
    assert any("unreadable app.slice cgroup PSI" in e for e in pf["errors"])
    assert any("unreadable prod Qdrant cgroup PSI" in e for e in pf["errors"])

    # find_active_ingest_tasks paginates with page_size=100
    import io
    import json as _json

    class _FakeResp:
        def __init__(self, payload):
            self._data = _json.dumps(payload).encode("utf-8")

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    seen_urls = []

    class _FakeOpener:
        def open(self, url, timeout=10):
            seen_urls.append(url)
            if "status=running&page=1&page_size=100" in url:
                return _FakeResp({"total": 101, "items": [{"id": i} for i in range(1, 101)]})
            if "status=running&page=2&page_size=100" in url:
                return _FakeResp({"total": 101, "items": [{"id": 101}]})
            if "/api/tasks/101/subtasks" in url:
                return _FakeResp({"subtasks": [{"subtask_key": "ingest", "status": "running"}]})
            if "/subtasks" in url:
                return _FakeResp({"subtasks": [{"subtask_key": "extract", "status": "running"}]})
            return _FakeResp({"total": 0, "items": []})

    active = wd.find_active_ingest_tasks("http://127.0.0.1:18080", opener=_FakeOpener())
    assert active == [{"task_id": 101, "status": "running", "running_stages": ["ingest"]}]
    assert any("page=2&page_size=100" in u for u in seen_urls)

    # ExactTopKTracker handles zero-norm vectors and deterministic tie-breaking without NaN
    tracker = compact.ExactTopKTracker([[1.0, 0.0], [0.0, 0.0]], limit=2)
    tracker.update([30, 10, 20], [[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    assert tracker.top_k_ids()[0] == [10, 30]

    # Watchdog writes receipt BEFORE calling stop_fn so parent EXIT traps never wipe the reason,
    # and attributes file cache + child unit anon memory in the receipt.
    trial_cg = tmp_path / "trial_cg"
    trial_cg.mkdir()
    (trial_cg / "memory.stat").write_text(
        f"anon {50 * 1024 * 1024}\nfile {120 * 1024 * 1024}\n", encoding="utf-8"
    )
    (trial_cg / "memory.events").write_text("high 12\nmax 0\noom 0\noom_kill 0\n", encoding="utf-8")
    (trial_cg / "memory.pressure").write_text(
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=0\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
        encoding="utf-8",
    )
    srv_cg = trial_cg / "qdrant-trial-srv.service"
    srv_cg.mkdir()
    (srv_cg / "memory.stat").write_text(f"anon {35 * 1024 * 1024}\n", encoding="utf-8")
    scope_cg = trial_cg / "run-test.scope"
    scope_cg.mkdir()
    (scope_cg / "memory.stat").write_text(f"anon {15 * 1024 * 1024}\n", encoding="utf-8")
    receipt = tmp_path / "wd_receipt.json"
    receipt.write_text('{"stale": true}', encoding="utf-8")
    pre_stop_seen = {}

    def _fake_stop(_slice: str):
        assert receipt.exists(), "receipt must be written before stop_fn runs"
        pre_stop_seen.update(_json.loads(receipt.read_text(encoding="utf-8")))
        return 0, "ok"

    rc = wd.run_watch_loop(
        slice_name="qdrant-trial.slice",
        thresholds=wd.WatchdogThresholds(max_trial_anon_mib=10.0),
        interval_s=0.01,
        heartbeat_s=0.0,
        user_cgroup=trial_cg,
        app_slice_cgroup=trial_cg,
        prod_qdrant_cgroup=trial_cg,
        trial_cgroup=trial_cg,
        stop_fn=_fake_stop,
        receipt_path=receipt,
    )
    assert rc == 2
    assert pre_stop_seen["triggered"] is True and pre_stop_seen["stop_status"] == "stopping"
    assert "stale" not in pre_stop_seen
    assert "anon" in pre_stop_seen["reason"]
    assert pre_stop_seen["sample"]["trial_file_mib"] == 120.0
    assert pre_stop_seen["sample"]["trial_child_anon_mib"] == {
        "qdrant-trial-srv.service": 35.0,
        "run-test.scope": 15.0,
    }
    assert pre_stop_seen["max_trial_child_anon_mib"]["qdrant-trial-srv.service"] == 35.0
    assert pre_stop_seen["max_trial_child_anon_mib"]["client_scope_peak"] == 15.0
    final_receipt = _json.loads(receipt.read_text(encoding="utf-8"))
    assert final_receipt["stop_status"] == "stopped" and final_receipt["stop_rc"] == 0

    # Clean-exit path removes stale receipt first and records max_trial_child_anon_mib
    rc_clean = wd.run_watch_loop(
        slice_name="qdrant-trial.slice",
        thresholds=wd.WatchdogThresholds(max_trial_anon_mib=500.0),
        interval_s=0.01,
        heartbeat_s=0.0,
        max_duration_s=0.02,
        user_cgroup=trial_cg,
        app_slice_cgroup=trial_cg,
        prod_qdrant_cgroup=trial_cg,
        trial_cgroup=trial_cg,
        stop_fn=_fake_stop,
        receipt_path=receipt,
    )
    assert rc_clean == 0
    clean_doc = _json.loads(receipt.read_text(encoding="utf-8"))
    assert clean_doc["triggered"] is False
    assert clean_doc["max_trial_child_anon_mib"]["qdrant-trial-srv.service"] == 35.0

    # Unreadable app.slice memory.pressure triggers fail-closed inside run_watch_loop (Opus P1)
    rc_missing = wd.run_watch_loop(
        slice_name="qdrant-trial.slice",
        thresholds=wd.WatchdogThresholds(max_trial_anon_mib=500.0),
        interval_s=0.01,
        heartbeat_s=0.0,
        user_cgroup=trial_cg,
        app_slice_cgroup=tmp_path / "missing_app_slice",
        prod_qdrant_cgroup=trial_cg,
        trial_cgroup=trial_cg,
        stop_fn=_fake_stop,
        receipt_path=receipt,
    )
    assert rc_missing == 2
    missing_doc = _json.loads(receipt.read_text(encoding="utf-8"))
    assert "app.slice memory.pressure unreadable" in missing_doc["reason"]


def test_exact_sparse_topk_tracker_matches_qdrant_sparse_search(client):
    pts = _all(client, SOURCE)
    ids = list(pts.keys())
    # Build queries using actual tokens present in SOURCE (plus one empty query)
    # so both dense ties and sparse overlaps are exercised against Qdrant's scorer.
    rng = random.Random(123)
    token_pool = sorted({idx for p in pts.values() for idx in p.vector["sparse"].indices})
    queries: list[dict[str, float]] = []
    for _ in range(8):
        toks = rng.sample(token_pool, min(25, len(token_pool)))
        queries.append({str(t): round(rng.uniform(0.1, 2.0), 4) for t in toks})
    queries.append({})

    tracker = compact.ExactSparseTopKTracker(queries, limit=10)
    tracker.update(ids[:250], [pts[i].vector["sparse"] for i in ids[:250]])
    tracker.update(ids[250:], [pts[i].vector["sparse"] for i in ids[250:]])
    client_scored = tracker.top_k_scored()

    for qmap, c_scored in zip(queries, client_scored):
        if not qmap:
            assert c_scored == []
            continue
        srv_pts = client.query_points(
            SOURCE, query=compact.sparse_dict_to_qdrant(qmap), using="sparse", limit=10
        ).points
        assert len(c_scored) == len(srv_pts)
        # Tie-order-tolerant exact score sequence equivalence (float32 vs float64 within 1e-4)
        for (_, c_score), s_pt in zip(c_scored, srv_pts):
            assert c_score == pytest.approx(float(s_pt.score), rel=1e-4, abs=1e-4)
        # Verify every server-returned id has the exact dot product matching client's score map
        c_scores_by_id = dict(c_scored)
        cutoff = c_scored[-1][1] if c_scored else 0.0
        for s_pt in srv_pts:
            if s_pt.id in c_scores_by_id:
                assert c_scores_by_id[s_pt.id] == pytest.approx(float(s_pt.score), rel=1e-4, abs=1e-4)
            else:
                assert float(s_pt.score) == pytest.approx(cutoff, abs=1e-4)

    # Deterministic tie-breaking + None/zero-weight edge cases (Neon P2 #1)
    edge = compact.ExactSparseTopKTracker([{"1": 1.0, "2": 0.0}], limit=2)
    edge.update([30, 10, 20, 40], [{"1": 2.0}, {"1": 2.0}, None, {"1": 0.0, "2": 5.0}])
    assert edge.top_k_ids() == [[10, 30]]


def test_prepare_base_dense_only_builds_exact_dense_and_sparse_ground_truth(client, tmp_path, monkeypatch):
    import json as _json
    from types import SimpleNamespace

    pts = _all(client, SOURCE)
    sample_pt = next(iter(pts.values()))
    q_dense = [sample_pt.vector["dense"]]
    q_sparse = [{str(i): float(v) for i, v in zip(sample_pt.vector["sparse"].indices,
                                                   sample_pt.vector["sparse"].values)}]

    monkeypatch.setattr(compact, "embed_queries", lambda *_a, **_kw: (q_dense, q_sparse))
    # Inject one oversized content string at the lowest ID (scrolled first) to verify reporting
    oversized_id = min(pts)
    expected_oversized_len = compact._MAX_FIDELITY_CHARS + 50
    client.set_payload(SOURCE, payload={"content": "x" * expected_oversized_len},
                       points=[oversized_id], wait=True)

    qfile = tmp_path / "queries.json"
    qfile.write_text(_json.dumps(["synthetic query"]), encoding="utf-8")
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True)
    # Seed stale fresh-embed cache to verify prepare_base removes it (Neon P2 #4)
    stale_fresh = work_dir / "fidelity_fresh_embed.json"
    stale_fresh.write_text('{"stale": true}', encoding="utf-8")
    storage_dir = tmp_path / "storage"
    storage_dir.mkdir()
    # Stub on-disk quantized.config.json check since the CI Qdrant runs in a Docker container.
    monkeypatch.setattr(compact, "_on_disk_quantized_bits", lambda _p, _n: ["bits2"])

    args = SimpleNamespace(
        source_url=LOCAL_URL,
        source_grpc_port=None,
        source_collection=SOURCE,
        target_url=LOCAL_URL,
        target_grpc_port=None,
        target_storage=str(storage_dir),
        collection=TARGET,
        work_dir=str(work_dir),
        query_file=str(qfile),
        embed_url="http://unused",
        sample=200,
        max_queries=0,
        fidelity_sample=10,
        limit=20,
        batch=100,
        indexing_threads=1,
        indexing_threshold_kb=10,
        segments=1,
    )
    summary = compact.prepare_base(args)
    assert not stale_fresh.exists()
    assert summary["sample_points"] == 200
    assert summary["fidelity_points"] == 10
    assert summary["fidelity_oversized_excluded"] == {
        "count": 1,
        "char_lengths": [expected_oversized_len],
    }
    non_empty = [s for s in summary["segment_layout"] if s["points"] > 0]
    assert len(non_empty) == 1 and non_empty[0]["points"] == 200 and non_empty[0]["indexed"] == 200

    info = client.get_collection(TARGET)
    assert not info.config.params.sparse_vectors, "Opus A': base_f32 must be dense-only"
    gt = _json.loads((work_dir / "ground_truth.json").read_text(encoding="utf-8"))
    assert len(gt["exact_dense_top"][0]) == 20
    assert len(gt["sparse_top"][0]) >= 1
    assert len(gt["exact_hybrid_top"][0]) >= 1
    fid = _json.loads((work_dir / "fidelity_originals.json").read_text(encoding="utf-8"))
    assert len(fid) == 10 and all(len(item["sparse_indices"]) > 0 for item in fid)

    # Exercise eval_variant_cmd Q3 outputs (all 3 rescore cold labels + winning_os + missing baseline error)
    dummy_col = storage_dir / "collections" / TARGET / "0"
    dummy_col.mkdir(parents=True, exist_ok=True)
    (dummy_col / "chunk_0.dat").write_bytes(b"0" * 64)
    base_rep_path = work_dir / "base_eval.json"
    ev_args = SimpleNamespace(
        target_url=LOCAL_URL, target_grpc_port=None, target_storage=str(storage_dir),
        collection=TARGET, work_dir=str(work_dir), label="base",
        embed_url="", baseline_report=None, ci_floor=-0.005, cold_queries=1,
        qdrant_pid=None, cgroup_dir=None, verify_server_exact=False, verify_server_rrf=False,
        expected_segments=1, report=str(base_rep_path),
    )
    base_rep = compact.eval_variant_cmd(ev_args)
    assert set(base_rep["cold_search"].keys()) == {"rescore_os2", "rescore_os3", "rescore_os4"}
    assert all("elapsed_seconds" in v for v in base_rep["cold_search"].values())
    assert base_rep["winning_os"] is None

    # Against itself as baseline, minimum passing oversampling is rescore_os2
    ev_args.baseline_report = str(base_rep_path)
    ev_args.cold_queries = 0
    ev_args.report = str(work_dir / "self_eval.json")
    self_rep = compact.eval_variant_cmd(ev_args)
    assert self_rep["winning_os"] == "rescore_os2"

    # Missing --baseline-report must fail loudly (Neon P2 #1)
    ev_args.baseline_report = str(work_dir / "does_not_exist.json")
    with pytest.raises(FileNotFoundError):
        compact.eval_variant_cmd(ev_args)


def test_segment_layout_verification_enforces_single_non_empty_segment(client, tmp_path, monkeypatch):
    """Opus Q1 red/green test: low max_segment_size splits into multiple segments -> MUST raise;
    simultaneous PATCH to max_segment_size=4_000_000 + quantization collapses to 1 non-empty segment."""
    from types import SimpleNamespace

    pts = _all(client, SOURCE)
    dense_pts = [(pid, p.vector["dense"]) for pid, p in pts.items()]
    spec = compact.trial_variants()["f32_bits2"]

    # Red case: 600 float32 1024-d vectors ≈ 2,400 KB; cap at 500 KB with two indexed waves
    # deterministically seals >= 2 non-empty segments that the optimizer refuses to merge.
    compact._create_production_like_collection(
        client, TARGET, spec,
        indexing_threads=1, indexing_threshold_kb=10,
        with_sparse=False, default_segment_number=1, max_segment_size_kb=500,
    )
    half = len(dense_pts) // 2
    compact.upload(client, TARGET, dense_pts[:half])
    compact.wait_collection_green(client, TARGET, half, poll=0.5, settle_s=0.5, timeout_s=120.0)
    compact.upload(client, TARGET, dense_pts[half:])
    compact.wait_collection_green(client, TARGET, len(dense_pts), poll=0.5, settle_s=1.0, timeout_s=120.0)
    raw_layout = compact.inspect_segment_layout(LOCAL_URL, TARGET)
    red_ne = [s for s in raw_layout if s["points"] > 0]
    assert len(red_ne) >= 2, f"expected multi-segment split, got {raw_layout}"
    with pytest.raises(RuntimeError, match="segment layout mismatch"):
        compact.verify_segment_layout(LOCAL_URL, TARGET, len(dense_pts), expected_non_empty=1)

    # Green case (fresh create with 4_000_000 KB cap -> 1 non-empty indexed segment)
    _drop(client, TARGET)
    compact._create_production_like_collection(
        client, TARGET, spec,
        indexing_threads=1, indexing_threshold_kb=10,
        with_sparse=False, default_segment_number=1,
        max_segment_size_kb=compact.DEFAULT_MAX_SEGMENT_SIZE_KB,
    )
    for start in range(0, len(dense_pts), 150):
        compact.upload(client, TARGET, dense_pts[start:start + 150])
    compact.wait_collection_green(
        client, TARGET, len(dense_pts), poll=0.5, settle_s=1.0, timeout_s=120.0,
        target_url=LOCAL_URL, expected_non_empty_segments=1,
    )
    ok_layout = compact.verify_segment_layout(LOCAL_URL, TARGET, len(dense_pts), expected_non_empty=1)
    non_empty = [s for s in ok_layout if s["points"] > 0]
    assert len(non_empty) == 1 and non_empty[0]["points"] == len(dense_pts) and non_empty[0]["indexed"] == len(dense_pts)

    # Simultaneous PATCH max_segment_size=4_000_000 + bits1 preserves 1-segment layout cleanly
    monkeypatch.setattr(compact, "_on_disk_quantized_bits", lambda _p, _n: ["bits1"])
    patch_res = compact.patch_quant_cmd(SimpleNamespace(
        target_url=LOCAL_URL, target_grpc_port=None, target_storage=str(tmp_path),
        collection=TARGET, variant="f32_bits1",
        max_segment_size_kb=compact.DEFAULT_MAX_SEGMENT_SIZE_KB, expected_segments=1,
    ))
    patch_ne = [s for s in patch_res["segment_layout"] if s["points"] > 0]
    assert len(patch_ne) == 1 and patch_ne[0]["points"] == len(dense_pts) and patch_ne[0]["indexed"] == len(dense_pts)

    # Disk-fallback must reject unindexed segments (points=-1, indexed=0) (Neon P1 #1)
    seg_dir = tmp_path / "collections" / "fb_col" / "0" / "segments" / "seg0"
    seg_dir.mkdir(parents=True)
    (seg_dir / "chunk_0.dat").write_bytes(b"z" * 250_000)
    with pytest.raises(RuntimeError, match="disk fallback"):
        compact.verify_segment_layout(
            "http://127.0.0.1:1", "fb_col", 100, expected_non_empty=1, storage_path=tmp_path
        )


def test_copy_dense_variant_deferred_indexing_builds_single_non_empty_segment(client, tmp_path, monkeypatch):
    """Opus review: defer_indexing=True with sparse raises ValueError; dense-only copy_dense_variant
    keeps indexed==0 during upload then builds exactly 1 non-empty indexed segment in one pass."""
    from types import SimpleNamespace

    spec = compact.trial_variants()["turbo8_bits1"]
    with pytest.raises(ValueError, match="with_sparse=True"):
        compact._create_production_like_collection(
            client, TARGET, spec, with_sparse=True, defer_indexing=True,
        )

    monkeypatch.setattr(compact, "_on_disk_quantized_bits", lambda _p, _n: ["bits1"])
    summary = compact.copy_dense_variant(SimpleNamespace(
        target_url=LOCAL_URL,
        target_grpc_port=None,
        target_storage=str(tmp_path),
        base_collection=SOURCE,
        collection=TARGET,
        variant="turbo8_bits1",
        batch=64,
        indexing_threads=1,
        indexing_threshold_kb=10,
        segments=1,
        max_segment_size_kb=compact.DEFAULT_MAX_SEGMENT_SIZE_KB,
    ))
    assert summary["indexing_mode"] == "deferred"
    assert summary["copied_points"] == POINTS
    assert all(s["indexed"] == 0 for s in summary["pre_enable_layout"])
    non_empty = [s for s in summary["segment_layout"] if s["points"] > 0]
    assert len(non_empty) == 1 and non_empty[0]["points"] == POINTS and non_empty[0]["indexed"] == POINTS
