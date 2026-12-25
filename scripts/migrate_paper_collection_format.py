#!/usr/bin/env python3
"""Stage-2 production format migration for `papers` and `arxiv` (`float32+bits2` -> `turbo8+bits1`).

Reuses `split_papers_corpus` schema mirroring, `compact_papers_index.copy_points` resumable
range copying, and `qdrant_trial_watchdog` cgroup/PSI probes. Subcommands (in order):

    create    Mirror exact source config (sparse, payload indexes, cold id_tracker, HNSW,
              optimizer_config with indexing_threshold=20000) into `<target>` with
              `vectors.dense.datatype=turbo8` and `turbo bits1 (always_ram=false)`.
    copy      Resumable id-range copy (`wait=True` + bounded backoff + checkpoint),
              fail-closed throttled on production Qdrant cgroup anon/PSI and MemAvailable,
              verifies SQLite task queue idle, optional per-range float16 sidecar (A2).
    verify    Pre-cutover gates G1 (green + indexed ratio), G2 (exact count + lockstep full
              ID equality), G3 (verbatim payload_schema + on-disk storage/quant parity +
              filter counts incl. `withdrawn`), G4a (>=20k random dense cosine >= 0.99981
              + exact sparse/payload), and G4b (2k live BGE-M3 re-encode check >= 0.999).
    gate      Pre-cutover multi-segment gates G5 (288 real queries, pooled-os8 exact f32 GT,
              paired bootstrap CI) and G6 (100 cold queries with dense-only posix_fadvise
              on `matrix.dat` / `tq_vectors.dat`, target cold P95 <= source cold P95 * 1.3).
    cutover   Fail-closed alias cutover: requires `--confirm-cutover`, stopped backend
              (18080 & 18181 unreachable), SQLite tasks idle, payload_schema parity, and
              fresh G1+G2 pass -> DELETE old physical collection -> retried CREATE alias
              `<source> -> <target>` -> verify `/aliases` and physical collection list.
    pin-ram   Run AFTER backend restarts: PATCH `always_ram=true` on `<target>`, confirm
              segment turnover / on-disk `quantized.config.json`, log cgroup stats, and
              wait bounded timeout until GREEN+ok.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shlex
import sqlite3
import statistics
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
os.environ["no_proxy"] = "localhost,127.0.0.1,::1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient, models  # noqa: E402

from core.storage.qdrant_operations import retry_qdrant_operation  # noqa: E402
from pipeline.paper_crawler.runtime_files import write_text_atomic  # noqa: E402
from scripts.compact_papers_index import (  # noqa: E402
    _MAX_FIDELITY_CHARS,
    _client,
    _sparse_top_tokens,
    copy_points,
    embed_queries,
    paired_bootstrap_ci,
    read_proc_io_read_bytes,
    summarize_cosines,
)
from scripts.qdrant_trial_watchdog import (  # noqa: E402
    DEFAULT_PROD_QDRANT_CGROUP,
    parse_cgroup_memory_stat,
    parse_memavailable_mib,
    parse_psi_some,
    read_cgroup_memory_stat,
    read_memavailable_mib,
    read_psi_some,
)
from scripts.split_papers_corpus import (  # noqa: E402
    Rest,
    _same_vector,
    _vector_cosine,
    collection_body,
    payload_index_bodies,
)

RETRY_ATTEMPTS = 6
READ_TIMEOUT_S = 600
# Opus Stage-2 A1 quantitative budget: arccos(0.999) - arccos(0.999684) = 0.0196 rad -> cos >= 0.99981
DEFAULT_MIN_QUANT_COSINE = 0.99981
DEFAULT_MIN_REEMBED_COSINE = 0.999
DEFAULT_MIN_SPARSE_OVERLAP = 0.9
DEFAULT_BACKEND_HEALTH_URLS: tuple[str, ...] = (
    "http://127.0.0.1:18080/health",
    "http://127.0.0.1:18181/health",
)
# Production paper point IDs are 60-bit (`hexdigest()[:15]` in qdrant_store.py & dump_chunks.py).
PRODUCTION_ID_SPACE_UPPER = 2 ** 60


def log(*args: Any) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *args, flush=True)


def _check_distinct_names(source: str, target: str) -> None:
    if not source or not target or source.strip() == target.strip():
        raise ValueError(f"source ({source!r}) and target ({target!r}) must be distinct non-empty names")


def find_active_tasks_sqlite(db_path: Path) -> list[dict[str, Any]]:
    """Read-only check of SQLite `tasks` table for running/pending tasks (works even when backend is stopped)."""
    if not db_path.exists():
        raise FileNotFoundError(f"tasks SQLite database not found: {db_path}")
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            "SELECT id, task_type, status FROM tasks WHERE status IN ('running', 'pending') ORDER BY id"
        ).fetchall()
        return [{"id": int(r[0]), "task_type": r[1], "status": r[2]} for r in rows]
    finally:
        conn.close()


def _exec_probe(probe_cmd: Sequence[str], shell_cmd: str, *, timeout_s: float = 20.0) -> str:
    """Execute a read-only shell probe locally (`probe_cmd=()`) or via prefix (e.g. `['ssh', '4090-88-lan']`)."""
    argv = [*probe_cmd, shell_cmd] if probe_cmd else ["/bin/sh", "-c", shell_cmd]
    try:
        proc = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"probe command failed ({argv[:-1] or ['/bin/sh', '-c']}): {exc}") from exc
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[:400]
        raise RuntimeError(f"probe command exited {proc.returncode}: {err}")
    return proc.stdout


def find_active_tasks_via_probe(
    probe_cmd: Sequence[str],
    db_path: Path,
    *,
    timeout_s: float = 20.0,
) -> list[dict[str, Any]]:
    """Read-only SQLite `tasks` check over `probe_cmd` (fails closed if DB missing or probe errors)."""
    py_src = (
        "import json, os, sqlite3, sys; "
        "p = sys.argv[1]; "
        "os.path.exists(p) or sys.exit(f'tasks SQLite database not found: {p}'); "
        "conn = sqlite3.connect(f'file:{p}?mode=ro', uri=True, timeout=10.0); "
        "rows = conn.execute(\"SELECT id, task_type, status FROM tasks "
        "WHERE status IN ('running', 'pending') ORDER BY id\").fetchall(); "
        "conn.close(); "
        "print(json.dumps([{'id': int(r[0]), 'task_type': r[1], 'status': r[2]} for r in rows]))"
    )
    shell_cmd = f"python3 -c {shlex.quote(py_src)} {shlex.quote(db_path.as_posix())}"
    out = _exec_probe(probe_cmd, shell_cmd, timeout_s=timeout_s)
    try:
        rows = json.loads(out)
    except ValueError as exc:
        raise RuntimeError(f"unparseable remote tasks probe output: {out[:200]!r}") from exc
    if not isinstance(rows, list):
        raise RuntimeError(f"unexpected remote tasks probe payload: {rows!r}")
    return rows


def read_headroom_via_probe(
    probe_cmd: Sequence[str],
    qdrant_cgroup: Path,
    *,
    meminfo_path: Path = Path("/proc/meminfo"),
    timeout_s: float = 20.0,
) -> tuple[dict[str, int], dict[str, float], Optional[float]]:
    """Read cgroup memory.stat, memory.pressure, and /proc/meminfo in one atomic probe call."""
    stat_p = shlex.quote((qdrant_cgroup / "memory.stat").as_posix())
    psi_p = shlex.quote((qdrant_cgroup / "memory.pressure").as_posix())
    mem_p = shlex.quote(meminfo_path.as_posix())
    shell_cmd = (
        f"printf '__STAT__\\n' && cat {stat_p} && "
        f"printf '__PSI__\\n' && cat {psi_p} && "
        f"printf '__MEM__\\n' && cat {mem_p}"
    )
    out = _exec_probe(probe_cmd, shell_cmd, timeout_s=timeout_s)
    i_stat = out.find("__STAT__\n")
    i_psi = out.find("__PSI__\n", i_stat + len("__STAT__\n")) if i_stat >= 0 else -1
    i_mem = out.find("__MEM__\n", i_psi + len("__PSI__\n")) if i_psi >= 0 else -1
    if i_stat < 0 or i_psi < 0 or i_mem < 0:
        raise RuntimeError(f"incomplete or misordered headroom probe output from {qdrant_cgroup}")
    stat_txt = out[i_stat + len("__STAT__\n"):i_psi]
    psi_txt = out[i_psi + len("__PSI__\n"):i_mem]
    mem_txt = out[i_mem + len("__MEM__\n"):]
    return (
        parse_cgroup_memory_stat(stat_txt),
        parse_psi_some(psi_txt),
        parse_memavailable_mib(mem_txt),
    )


def create_target_collection(
    rest: Rest,
    source: str,
    target: str,
    *,
    target_rest: Optional[Rest] = None,
    datatype: str = "turbo8",
    bits: str = "bits1",
    always_ram: bool = False,
    max_segment_size_kb: Optional[int] = None,
    default_segment_number: Optional[int] = None,
) -> dict[str, Any]:
    """Create `<target>` (on `target_rest` or `rest`) mirroring `<source>` verbatim except
    dense datatype, TurboQuant, and optional optimizer segment bounds."""
    _check_distinct_names(source, target)
    dst_rest = target_rest or rest
    if dst_rest.call("GET", f"/collections/{target}/exists").get("exists"):
        raise SystemExit(f"target collection {target!r} already exists; refusing to recreate")
    src_doc = rest.call("GET", f"/collections/{source}")
    quant_cfg = {"turbo": {"bits": bits, "always_ram": bool(always_ram)}}
    body = collection_body(
        src_doc,
        max_segment_size_kb=max_segment_size_kb,
        default_segment_number=default_segment_number,
        defer_indexing=False,
        quantized_on_disk=not always_ram,
        dense_datatype=datatype,
        quantization_config=quant_cfg,
    )
    dst_rest.call("PUT", f"/collections/{target}", body, timeout=120)
    indexes = payload_index_bodies(src_doc)
    for idx in indexes:
        dst_rest.call("PUT", f"/collections/{target}/index?wait=true", idx, timeout=3600)
    summary = {
        "source": source,
        "target": target,
        "source_url": rest.url,
        "target_url": dst_rest.url,
        "datatype": datatype,
        "quantization_config": body.get("quantization_config"),
        "id_tracker": body.get("id_tracker"),
        "optimizers_config": body.get("optimizers_config"),
        "payload_indexes": [i["field_name"] for i in indexes],
    }
    log("[create]", json.dumps(summary))
    return summary


def wait_for_qdrant_headroom(
    *,
    qdrant_cgroup: Path = DEFAULT_PROD_QDRANT_CGROUP,
    max_qdrant_anon_gib: float = 11.0,
    max_qdrant_psi_avg10: float = 5.0,
    min_mem_available_gib: float = 1.5,
    sleep_s: float = 15.0,
    stat_fn: Callable[[Path], dict[str, int]] = read_cgroup_memory_stat,
    psi_fn: Callable[[Path], dict[str, float]] = read_psi_some,
    avail_fn: Callable[[], Optional[float]] = read_memavailable_mib,
    snapshot_fn: Optional[Callable[[], tuple[dict[str, int], dict[str, float], Optional[float]]]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Pause copying whenever production Qdrant cgroup anon/PSI or host MemAvailable
    approaches unsafe bounds (Opus Stage-2 finding #7). Fails CLOSED if cgroup/meminfo
    is unreadable so throttling can never silently disable itself."""
    pauses = 0
    while True:
        if snapshot_fn is not None:
            st, psi, avail_mib = snapshot_fn()
        else:
            st = stat_fn(qdrant_cgroup)
            psi = psi_fn(qdrant_cgroup)
            avail_mib = avail_fn()
        if "anon" not in st:
            raise RuntimeError(f"unreadable Qdrant cgroup memory.stat (`anon`) at {qdrant_cgroup}")
        if "avg10" not in psi:
            raise RuntimeError(f"unreadable Qdrant cgroup memory.pressure (`avg10`) at {qdrant_cgroup}")
        if avail_mib is None:
            raise RuntimeError("unreadable host MemAvailable from /proc/meminfo")

        reasons: list[str] = []
        anon_gib = st["anon"] / (1024.0 ** 3)
        if anon_gib > max_qdrant_anon_gib:
            reasons.append(f"qdrant_anon={anon_gib:.2f}GiB > {max_qdrant_anon_gib:.1f}GiB")
        if psi["avg10"] >= max_qdrant_psi_avg10:
            reasons.append(f"qdrant_psi_avg10={psi['avg10']:.2f}% >= {max_qdrant_psi_avg10:.1f}%")
        if (avail_mib / 1024.0) < min_mem_available_gib:
            reasons.append(f"MemAvailable={avail_mib / 1024.0:.2f}GiB < {min_mem_available_gib:.1f}GiB")
        if not reasons:
            return pauses
        pauses += 1
        log(f"[throttle] pausing {sleep_s:.0f}s ({'; '.join(reasons)})")
        sleep_fn(sleep_s)


def _append_f16_sidecar(path: Path, page: Sequence[Any]) -> None:
    """Optional A2 recovery insurance: append one contiguous buffer of (uint64 id, float16[1024])
    records per confirmed page. Parallel range workers MUST use distinct per-range paths
    (e.g. backup_r0.bin, backup_r1.bin, backup_r2.bin); restore deduplicates by id."""
    buf = bytearray()
    for p in page:
        vec = (p.vector or {}).get("dense") if isinstance(p.vector, dict) else None
        if vec is None:
            continue
        arr = np.asarray(vec, dtype=np.float16)
        buf.extend(struct.pack("<Q", int(p.id)))
        buf.extend(arr.tobytes())
    if not buf:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as fh:
        fh.write(buf)
        fh.flush()


def copy_collection_range(
    client: QdrantClient,
    source: str,
    target: str,
    *,
    target_client: Optional[QdrantClient] = None,
    state_path: Path,
    batch: int = 256,
    limit: Optional[int] = None,
    start_id: Optional[int] = None,
    end_id: Optional[int] = None,
    disk_path: Optional[Path] = None,
    min_free_gib: float = 80.0,
    pause_s: float = 0.0,
    qdrant_cgroup: Optional[Path] = DEFAULT_PROD_QDRANT_CGROUP,
    max_qdrant_anon_gib: float = 11.0,
    max_qdrant_psi_avg10: float = 5.0,
    min_mem_available_gib: float = 1.5,
    throttle_sleep_s: float = 15.0,
    f16_sidecar: Optional[Path] = None,
    tasks_db: Optional[Path] = None,
    probe_cmd: Optional[Sequence[str]] = None,
    probe_interval_s: float = 0.0,
) -> dict[str, Any]:
    _check_distinct_names(source, target)
    if not math.isfinite(probe_interval_s) or probe_interval_s < 0:
        raise ValueError(f"probe_interval_s must be finite and >= 0, got {probe_interval_s!r}")
    dst_client = target_client or client
    if tasks_db is not None:
        active = (
            find_active_tasks_via_probe(probe_cmd, tasks_db)
            if probe_cmd is not None
            else find_active_tasks_sqlite(tasks_db)
        )
        if active:
            raise RuntimeError(f"refusing copy while tasks are running/pending: {active}")

    snapshot_fn = (
        (lambda: read_headroom_via_probe(probe_cmd, qdrant_cgroup))
        if (probe_cmd is not None and qdrant_cgroup is not None)
        else None
    )
    last_probe_ts: list[Optional[float]] = [None]

    def _before_batch() -> None:
        if qdrant_cgroup is not None:
            now = time.monotonic()
            if last_probe_ts[0] is None or probe_interval_s <= 0 or (now - last_probe_ts[0]) >= probe_interval_s:
                wait_for_qdrant_headroom(
                    qdrant_cgroup=qdrant_cgroup,
                    max_qdrant_anon_gib=max_qdrant_anon_gib,
                    max_qdrant_psi_avg10=max_qdrant_psi_avg10,
                    min_mem_available_gib=min_mem_available_gib,
                    sleep_s=throttle_sleep_s,
                    snapshot_fn=snapshot_fn,
                )
                last_probe_ts[0] = time.monotonic()
        if pause_s > 0:
            time.sleep(pause_s)

    on_page = (lambda page: _append_f16_sidecar(f16_sidecar, page)) if f16_sidecar else None
    return copy_points(
        client, source, dst_client, target,
        state_path=state_path, batch=batch, limit=limit,
        start_id=start_id, end_id=end_id,
        disk_path=disk_path, min_free_bytes=int(min_free_gib * (2 ** 30)),
        before_batch=_before_batch, on_page=on_page,
    )


def _scroll_ids_stream(client: QdrantClient, collection: str, batch: int = 4096):
    offset = None
    while True:
        page, offset = retry_qdrant_operation(
            f"scroll ids {collection}",
            lambda: client.scroll(
                collection, limit=batch, offset=offset,
                with_payload=False, with_vectors=False, timeout=READ_TIMEOUT_S,
            ),
            max_attempts=RETRY_ATTEMPTS,
        )
        for p in page:
            yield int(p.id)
        if offset is None:
            return


def _payload_schema_signature(info: Any) -> dict[str, tuple[str, Optional[bool]]]:
    sig: dict[str, tuple[str, Optional[bool]]] = {}
    for field, schema in sorted((info.payload_schema or {}).items()):
        dtype = str(getattr(schema, "data_type", None))
        params = getattr(schema, "params", None)
        on_disk = getattr(params, "on_disk", None) if params is not None else None
        sig[field] = (dtype, on_disk)
    return sig


def _expected_vectors_per_point(info: Any) -> int:
    params = getattr(getattr(info, "config", None), "params", None)
    if params is None:
        return 0
    vectors = getattr(params, "vectors", None)
    if isinstance(vectors, dict):
        dense_n = len(vectors)
    elif vectors is not None:
        dense_n = 1
    else:
        dense_n = 0
    sparse_n = len(getattr(params, "sparse_vectors", None) or {})
    return dense_n + sparse_n


def _g1_ratio_error(
    s_ratio: float,
    t_ratio: float,
    expected_vpp: int,
    ratio_tol: float = 0.02,
) -> tuple[float, Optional[str]]:
    """Cap source indexed/points ratio at physical vectors-per-point (`expected_vpp`) so
    deleted tombstones in legacy source segments (e.g. arxiv 2.0346 > 2.0) do not reject
    a clean zero-tombstone copy (1.9997), while still enforcing both lower and upper bounds."""
    baseline = min(s_ratio, float(expected_vpp)) if expected_vpp > 0 else s_ratio
    if abs(t_ratio - baseline) > ratio_tol:
        return (
            baseline,
            f"G1: indexed/points ratio mismatch target={t_ratio:.4f} vs baseline={baseline:.4f} "
            f"(source={s_ratio:.4f}, expected_vpp={expected_vpp}, tol={ratio_tol})",
        )
    return baseline, None


def check_g1_g2(client: QdrantClient, source: str, target: str, *, ratio_tol: float = 0.02) -> dict[str, Any]:
    """Opus Gates G1 (green + optimizer ok + indexed/points ratio aligned with source)
    and G2 (exact count equality + lockstep full ID set equality in O(1) RAM)."""
    errors: list[str] = []
    s_info = retry_qdrant_operation(f"get_collection {source}", lambda: client.get_collection(source), max_attempts=RETRY_ATTEMPTS)
    t_info = retry_qdrant_operation(f"get_collection {target}", lambda: client.get_collection(target), max_attempts=RETRY_ATTEMPTS)
    s_cnt = retry_qdrant_operation(f"count {source}", lambda: client.count(source, exact=True, timeout=READ_TIMEOUT_S), max_attempts=RETRY_ATTEMPTS).count
    t_cnt = retry_qdrant_operation(f"count {target}", lambda: client.count(target, exact=True, timeout=READ_TIMEOUT_S), max_attempts=RETRY_ATTEMPTS).count

    t_opt_ok = (t_info.optimizer_status == models.OptimizersStatusOneOf.OK
                or str(t_info.optimizer_status).lower() == "ok")
    if t_info.status != models.CollectionStatus.GREEN or not t_opt_ok:
        errors.append(f"G1: target not green/ok (status={t_info.status}, opt={t_info.optimizer_status})")

    s_ratio = (s_info.indexed_vectors_count or 0) / max(1, s_cnt)
    t_ratio = (t_info.indexed_vectors_count or 0) / max(1, t_cnt)
    expected_vpp = _expected_vectors_per_point(t_info)
    baseline_ratio, ratio_err = _g1_ratio_error(s_ratio, t_ratio, expected_vpp, ratio_tol=ratio_tol)
    if s_cnt > 0 and ratio_err is not None:
        errors.append(ratio_err)

    if t_cnt != s_cnt:
        errors.append(f"G2: exact count mismatch target={t_cnt} vs source={s_cnt}")

    id_mismatches = 0
    first_mismatch: Optional[dict[str, Any]] = None
    checked_ids = 0
    if t_cnt == s_cnt:
        s_iter = _scroll_ids_stream(client, source)
        t_iter = _scroll_ids_stream(client, target)
        while True:
            sid = next(s_iter, None)
            tid = next(t_iter, None)
            if sid is None and tid is None:
                break
            checked_ids += 1
            if sid != tid:
                id_mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {"index": checked_ids - 1, "source_id": sid, "target_id": tid}
                break
        if id_mismatches:
            errors.append(f"G2: ID set mismatch at {first_mismatch}")
        elif checked_ids != s_cnt:
            errors.append(f"G2: streamed {checked_ids} IDs != exact count {s_cnt}")

    return {
        "ok": not errors,
        "errors": errors,
        "source_count": s_cnt,
        "target_count": t_cnt,
        "source_indexed_ratio": round(s_ratio, 4),
        "target_indexed_ratio": round(t_ratio, 4),
        "baseline_indexed_ratio": round(baseline_ratio, 4),
        "expected_vectors_per_point": expected_vpp,
        "target_status": str(t_info.status),
        "target_optimizer_status": str(t_info.optimizer_status),
        "checked_ids": checked_ids,
        "first_id_mismatch": first_mismatch,
    }


def _sample_random_ids(
    client: QdrantClient,
    source: str,
    total_sample: int,
    source_count: int,
    *,
    windows: int = 100,
    seed: int = 20261225,
    id_space_upper: int = PRODUCTION_ID_SPACE_UPPER,
) -> list[int]:
    """Uniformly sample `min(total_sample, source_count)` point IDs across the actual ID space.

    Uses 60-bit upper bound (`2**60`) matching production paper point IDs (Helium/Neon P0),
    dynamically shrinks `upper` if probes land above max ID (e.g. 53-bit test IDs), and falls
    back to direct streaming when `total_sample >= source_count` so full sample count is guaranteed.
    """
    want = min(max(0, total_sample), max(0, source_count))
    if want == 0:
        return []
    if want >= source_count:
        return list(_scroll_ids_stream(client, source))[:want]

    rng = random.Random(seed)
    per_win = max(4, (want + windows - 1) // windows)
    seen: list[int] = []
    seen_set: set[int] = set()
    upper = max(1, int(id_space_upper))
    empty_streak = 0
    max_probes = max(windows * 6, 400)

    for probe_idx in range(max_probes):
        if len(seen) >= want:
            break
        off = None if probe_idx == 0 else rng.randrange(upper)
        page, _ = retry_qdrant_operation(
            f"sample scroll {source}",
            lambda: client.scroll(
                source, limit=min(per_win, want - len(seen)), offset=off,
                with_payload=False, with_vectors=False, timeout=READ_TIMEOUT_S,
            ),
            max_attempts=RETRY_ATTEMPTS,
        )
        added = 0
        for p in page:
            pid = int(p.id)
            if pid not in seen_set:
                seen_set.add(pid)
                seen.append(pid)
                added += 1
                if len(seen) >= want:
                    break
        if not page:
            empty_streak += 1
            if empty_streak >= 6 and upper > 1024:
                upper //= 2
                empty_streak = 0
        else:
            empty_streak = 0
    return seen


def verify_migration(
    client: QdrantClient,
    source: str,
    target: str,
    *,
    fidelity_sample: int = 20000,
    min_quant_cosine: float = DEFAULT_MIN_QUANT_COSINE,
    reembed_sample: int = 0,
    embed_url: str = "http://127.0.0.1:18080/api/embed",
    min_reembed_cosine: float = DEFAULT_MIN_REEMBED_COSINE,
    min_sparse_overlap: float = DEFAULT_MIN_SPARSE_OVERLAP,
    expected_datatype: str = "turbo8",
    expected_bits: str = "bits1",
    batch: int = 256,
) -> dict[str, Any]:
    """Run Opus pre-cutover verification gates G1, G2, G3 (schema + storage + filters),
    G4a (fail-closed sample floor + cosine >= 0.99981), and optional G4b."""
    _check_distinct_names(source, target)
    errors: list[str] = []

    g12 = check_g1_g2(client, source, target)
    errors.extend(g12["errors"])
    s_cnt = g12["source_count"]

    # G3: verbatim payload_schema + on-disk storage/quantization config parity + filter counts
    s_info = client.get_collection(source)
    t_info = client.get_collection(target)
    s_sig = _payload_schema_signature(s_info)
    t_sig = _payload_schema_signature(t_info)
    if s_sig != t_sig:
        errors.append(f"G3: payload_schema mismatch target={t_sig} vs source={s_sig}")

    s_params = s_info.config.params
    t_params = t_info.config.params
    t_dense = t_params.vectors["dense"]
    if t_params.on_disk_payload != s_params.on_disk_payload:
        errors.append(f"G3: on_disk_payload mismatch target={t_params.on_disk_payload} vs source={s_params.on_disk_payload}")
    if t_dense.on_disk is not True:
        errors.append(f"G3: target dense.on_disk is {t_dense.on_disk} (expected True)")
    t_hnsw_on_disk = getattr(t_dense.hnsw_config, "on_disk", None)
    if t_hnsw_on_disk is None:
        t_hnsw_on_disk = getattr(t_info.config.hnsw_config, "on_disk", None)
    if t_hnsw_on_disk is not True:
        errors.append(f"G3: target effective hnsw_config.on_disk is {t_hnsw_on_disk} (expected True)")
    if str(getattr(t_dense.datatype, "value", t_dense.datatype)).lower() != expected_datatype.lower():
        errors.append(f"G3: target dense.datatype is {t_dense.datatype} (expected {expected_datatype})")
    if s_params.sparse_vectors:
        t_sp = (t_params.sparse_vectors or {}).get("sparse")
        if t_sp is None or getattr(getattr(t_sp, "index", None), "on_disk", None) is not True:
            errors.append(f"G3: target sparse index on_disk mismatch ({t_sp!r})")
    if getattr(s_params, "id_tracker", None) is not None:
        if getattr(t_params, "id_tracker", None) != s_params.id_tracker:
            errors.append(f"G3: id_tracker mismatch target={t_params.id_tracker} vs source={s_params.id_tracker}")
    t_q = t_info.config.quantization_config
    t_bits = getattr(getattr(t_q, "turbo", None), "bits", None)
    if str(getattr(t_bits, "value", t_bits)).lower() != expected_bits.lower():
        errors.append(f"G3: target quantization bits is {t_bits} (expected {expected_bits})")

    schema_keys = set(s_sig.keys())
    g3_checks: list[dict[str, Any]] = []
    probe_pts, _ = retry_qdrant_operation(
        f"g3 probe {source}",
        lambda: client.scroll(source, limit=10, with_payload=True, with_vectors=False, timeout=READ_TIMEOUT_S),
        max_attempts=RETRY_ATTEMPTS,
    )
    for field in ("paper_id", "doc_id", "venue", "year", "source_type", "venue_tier"):
        if field not in schema_keys:
            continue
        val = next(((p.payload or {}).get(field) for p in probe_pts if (p.payload or {}).get(field) is not None), None)
        if val is None:
            continue
        flt = models.Filter(must=[models.FieldCondition(key=field, match=models.MatchValue(value=val))])
        sc = client.count(source, count_filter=flt, exact=True, timeout=READ_TIMEOUT_S).count
        tc = client.count(target, count_filter=flt, exact=True, timeout=READ_TIMEOUT_S).count
        g3_checks.append({"field": field, "value": val, "source": sc, "target": tc, "match": sc == tc})
        if sc != tc:
            errors.append(f"G3: filter {field}={val!r} count mismatch target={tc} vs source={sc}")
    if "withdrawn" in schema_keys:
        flt = models.Filter(must=[models.FieldCondition(key="withdrawn", match=models.MatchValue(value=True))])
        sc = client.count(source, count_filter=flt, exact=True, timeout=READ_TIMEOUT_S).count
        tc = client.count(target, count_filter=flt, exact=True, timeout=READ_TIMEOUT_S).count
        g3_checks.append({"field": "withdrawn", "value": True, "source": sc, "target": tc, "match": sc == tc})
        if sc != tc:
            errors.append(f"G3: withdrawn=True count mismatch target={tc} vs source={sc}")

    # G4a: fail-closed >=20k random dense cosine vs source f32 + exact sparse + exact payload
    want_fidelity = min(fidelity_sample, s_cnt)
    sample_ids = _sample_random_ids(client, source, fidelity_sample, s_cnt)
    cosines: list[float] = []
    payload_diffs = 0
    sparse_diffs = 0
    missing_pts = 0
    reembed_candidates: list[dict[str, Any]] = []
    for i in range(0, len(sample_ids), batch):
        chunk = sample_ids[i:i + batch]
        s_pts = {int(p.id): p for p in retry_qdrant_operation(
            f"g4 retrieve {source}",
            lambda: client.retrieve(source, ids=chunk, with_payload=True, with_vectors=True, timeout=READ_TIMEOUT_S),
            max_attempts=RETRY_ATTEMPTS,
        )}
        t_pts = {int(p.id): p for p in retry_qdrant_operation(
            f"g4 retrieve {target}",
            lambda: client.retrieve(target, ids=chunk, with_payload=True, with_vectors=True, timeout=READ_TIMEOUT_S),
            max_attempts=RETRY_ATTEMPTS,
        )}
        for pid in chunk:
            sp = s_pts.get(pid)
            tp = t_pts.get(pid)
            if sp is None or tp is None:
                missing_pts += 1
                continue
            if sp.payload != tp.payload:
                payload_diffs += 1
            s_vec = sp.vector or {}
            t_vec = tp.vector or {}
            sd = s_vec.get("dense") if isinstance(s_vec, dict) else s_vec
            td = t_vec.get("dense") if isinstance(t_vec, dict) else t_vec
            if sd is not None and td is not None:
                cosines.append(_vector_cosine(sd, td))
            if isinstance(s_vec, dict) and "sparse" in s_vec:
                if not _same_vector(s_vec["sparse"], t_vec.get("sparse")):
                    sparse_diffs += 1
            if reembed_sample > 0 and len(reembed_candidates) < reembed_sample:
                txt = (tp.payload or {}).get("content")
                if isinstance(txt, str) and txt.strip() and len(txt) <= _MAX_FIDELITY_CHARS and td is not None:
                    tsv = t_vec.get("sparse") if isinstance(t_vec, dict) else None
                    reembed_candidates.append({
                        "id": pid, "content": txt, "dense": td,
                        "sparse_indices": list(tsv.indices) if tsv is not None else [],
                        "sparse_values": list(tsv.values) if tsv is not None else [],
                    })

    g4a_cos = summarize_cosines(cosines)
    if missing_pts:
        errors.append(f"G4a: {missing_pts} sampled points missing in target")
    if payload_diffs:
        errors.append(f"G4a: {payload_diffs} sampled points have payload diffs")
    if sparse_diffs:
        errors.append(f"G4a: {sparse_diffs} sampled points have sparse vector diffs")
    if want_fidelity > 0 and g4a_cos["count"] < want_fidelity:
        errors.append(f"G4a: under-sampled dense vectors ({g4a_cos['count']} < required {want_fidelity})")
    if g4a_cos["count"] > 0 and g4a_cos["min"] < min_quant_cosine:
        errors.append(f"G4a: min dense cosine {g4a_cos['min']:.6f} < {min_quant_cosine:.5f}")

    # G4b: optional live BGE-M3 re-encode check on target (fail-closed floor)
    g4b_report: dict[str, Any] = {}
    if reembed_sample > 0:
        want_reembed = min(reembed_sample, s_cnt)
        re_cos: list[float] = []
        re_ov: list[float] = []
        skipped = 0
        for i in range(0, len(reembed_candidates), 16):
            piece = reembed_candidates[i:i + 16]
            try:
                d_out, s_out = embed_queries(embed_url, [x["content"] for x in piece], batch=16, include_sparse=True)
                pairs = list(zip(piece, d_out, s_out))
            except Exception:
                pairs = []
                for item in piece:
                    try:
                        d1, s1 = embed_queries(embed_url, [item["content"]], batch=1, include_sparse=True)
                        pairs.append((item, d1[0], s1[0]))
                    except Exception:
                        skipped += 1
            for item, fd, fs in pairs:
                re_cos.append(_vector_cosine(item["dense"], fd))
                if item["sparse_indices"]:
                    a = _sparse_top_tokens(item["sparse_indices"], item["sparse_values"])
                    b = _sparse_top_tokens([int(k) for k in fs], list(fs.values())) if fs else set()
                    re_ov.append(len(a & b) / max(1, min(20, len(b) or len(a))))
        re_summary = summarize_cosines(re_cos)
        min_ov = round(min(re_ov), 4) if re_ov else 1.0
        min_required_checked = max(1, int(0.8 * want_reembed))
        g4b_report = {
            "requested": want_reembed,
            "candidates": len(reembed_candidates),
            "checked": re_summary["count"],
            "skipped_oversized_or_err": skipped,
            "cosine": re_summary,
            "sparse_top20_overlap_min": min_ov,
        }
        if re_summary["count"] < min_required_checked:
            errors.append(
                f"G4b: checked only {re_summary['count']} points (< required floor {min_required_checked}, "
                f"candidates={len(reembed_candidates)}, skipped={skipped})"
            )
        elif re_summary["min"] < min_reembed_cosine:
            errors.append(f"G4b: live reembed min cosine {re_summary['min']:.6f} < {min_reembed_cosine}")
        if re_ov and min_ov < min_sparse_overlap:
            errors.append(f"G4b: live reembed min sparse overlap {min_ov:.4f} < {min_sparse_overlap}")

    return {
        "ok": not errors,
        "errors": errors,
        "g1_g2": g12,
        "g3_schema_match": s_sig == t_sig,
        "g3_filters": g3_checks,
        "g4a_quant_fidelity": {
            "requested": want_fidelity,
            "sampled": len(sample_ids),
            "missing": missing_pts,
            "payload_diffs": payload_diffs,
            "sparse_diffs": sparse_diffs,
            "cosine": g4a_cos,
            "min_threshold": min_quant_cosine,
        },
        "g4b_live_reembed": g4b_report,
    }


def _is_raw_dense_vector_file(rel_posix: str) -> bool:
    """True iff `rel_posix` is a raw dense vector data file under Qdrant v1.21.0 layout
    (`matrix.dat` for optimized f32/f16, `tq_vectors.dat` for optimized turbo8/4, or
    appendable chunk files under `vectors/` or `tq_vectors/`), excluding quantized files
    and small JSON/status metadata files (Neon P0 #1)."""
    low = rel_posix.lower()
    if "vector_storage-dense/" not in low or "quantized" in low:
        return False
    sub = low.split("vector_storage-dense/", 1)[1]
    fname = sub.rsplit("/", 1)[-1]
    if fname.endswith(".json") or fname == "status.dat":
        return False
    if sub in ("matrix.dat", "tq_vectors.dat"):
        return True
    if sub.startswith("vectors/") or sub.startswith("tq_vectors/"):
        return True
    return False


def drop_dense_raw_vectors_cache(storage_path: Path, collection: str) -> int:
    """Call posix_fadvise(DONTNEED) ONLY on raw dense vector data files (`matrix.dat`,
    `tq_vectors.dat`, `vectors/*`, `tq_vectors/*`), leaving `quantized*` warm in OS page
    cache to simulate `always_ram=True` (Opus G6, Neon P0 #1)."""
    root = storage_path / "collections" / collection
    if not root.exists():
        return 0
    advised = 0
    for f in root.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(root).as_posix()
        if not _is_raw_dense_vector_file(rel):
            continue
        if hasattr(os, "posix_fadvise"):
            try:
                fd = os.open(str(f), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    advised += 1
                finally:
                    os.close(fd)
            except OSError:
                continue
        else:
            advised += 1
    return advised


def run_shadow_gates(
    client: QdrantClient,
    source: str,
    target: str,
    *,
    query_file: Path,
    embed_url: str = "http://127.0.0.1:18080/api/embed",
    source_os: float = 2.0,
    target_os: float = 4.0,
    pool_os: float = 8.0,
    limit: int = 100,
    max_queries: int = 0,
    ci_floor: float = -0.005,
    cold_queries: int = 100,
    cold_p95_ratio_limit: float = 1.3,
    storage_path: Optional[Path] = None,
    qdrant_pid: Optional[int] = None,
) -> dict[str, Any]:
    """Opus Gates G5 (pooled-os8 unbiased multi-segment recall) and G6 (dense-only fadvise cold P95)."""
    _check_distinct_names(source, target)
    if cold_queries > 0 and storage_path is None:
        raise ValueError("G6 requires --storage-path when --cold-queries > 0 (pass --cold-queries 0 to opt out)")
    texts = json.loads(query_file.read_text(encoding="utf-8"))
    if max_queries > 0:
        texts = texts[:max_queries]
    q_dense = embed_queries(embed_url, texts, include_sparse=False)
    errors: list[str] = []

    src_params = models.SearchParams(quantization=models.QuantizationSearchParams(rescore=True, oversampling=source_os))
    tgt_params = models.SearchParams(quantization=models.QuantizationSearchParams(rescore=True, oversampling=target_os))
    pool_params = models.SearchParams(quantization=models.QuantizationSearchParams(rescore=True, oversampling=pool_os))

    def _q(col: str, qv: list[float], params: models.SearchParams) -> list[int]:
        pts = retry_qdrant_operation(
            f"query {col}",
            lambda: client.query_points(col, query=qv, using="dense", limit=limit,
                                        search_params=params, with_payload=False).points,
            max_attempts=RETRY_ATTEMPTS,
        )
        return [int(p.id) for p in pts]

    # Warmup quantized files into OS cache before G5/G6
    for qv in q_dense[:min(5, len(q_dense))]:
        _q(source, qv, src_params)
        _q(target, qv, tgt_params)

    # G5: pooled-os8 exact f32 GT from source
    src_r10: list[float] = []
    src_r100: list[float] = []
    tgt_r10: list[float] = []
    tgt_r100: list[float] = []
    for qv in q_dense:
        s_got = _q(source, qv, src_params)
        t_got = _q(target, qv, tgt_params)
        s_pool = _q(source, qv, pool_params)
        t_pool = _q(target, qv, pool_params)
        union_ids = sorted(set(s_got) | set(t_got) | set(s_pool) | set(t_pool))
        f32_pts = retry_qdrant_operation(
            f"g5 retrieve f32 {source}",
            lambda: client.retrieve(source, ids=union_ids, with_vectors=["dense"], with_payload=False, timeout=READ_TIMEOUT_S),
            max_attempts=RETRY_ATTEMPTS,
        )
        scored = sorted(
            ((_vector_cosine(qv, p.vector["dense"]), -int(p.id)) for p in f32_pts if p.vector and "dense" in p.vector),
            reverse=True,
        )
        gt = [-neg_pid for _, neg_pid in scored[:limit]]
        k10 = min(10, len(gt))
        k100 = max(1, len(gt))
        src_r10.append(len(set(s_got[:10]) & set(gt[:10])) / max(1, k10))
        src_r100.append(len(set(s_got) & set(gt)) / k100)
        tgt_r10.append(len(set(t_got[:10]) & set(gt[:10])) / max(1, k10))
        tgt_r100.append(len(set(t_got) & set(gt)) / k100)

    ci10 = paired_bootstrap_ci(src_r10, tgt_r10, ci_floor=ci_floor)
    ci100 = paired_bootstrap_ci(src_r100, tgt_r100, ci_floor=ci_floor)
    if not ci10["passed"]:
        errors.append(f"G5: R@10 failed CI ({ci10})")
    if not ci100["passed"]:
        errors.append(f"G5: R@100 failed CI ({ci100})")

    # G6: dense-only fadvise cold latency
    g6: dict[str, Any] = {}
    cold_n = min(cold_queries, len(q_dense))
    if cold_n > 0 and storage_path is not None:
        for role_label, col, params in (("source", source, src_params), ("target", target, tgt_params)):
            lats: list[float] = []
            reads: list[int] = []
            last_adv = 0
            for qi in range(cold_n):
                adv = drop_dense_raw_vectors_cache(storage_path, col)
                if adv == 0:
                    raise RuntimeError(f"G6: posix_fadvise advised 0 raw dense files under {storage_path / 'collections' / col}")
                last_adv = adv
                rb0 = read_proc_io_read_bytes(qdrant_pid) if qdrant_pid else None
                t0 = time.perf_counter()
                _q(col, q_dense[qi], params)
                lats.append(time.perf_counter() - t0)
                rb1 = read_proc_io_read_bytes(qdrant_pid) if qdrant_pid else None
                if rb0 is not None and rb1 is not None:
                    reads.append(max(0, rb1 - rb0))
            lats.sort()
            zero_reads = sum(1 for r in reads if r == 0) if reads else None
            g6[role_label] = {
                "collection": col,
                "queries": cold_n,
                "fadvise_files": last_adv,
                "zero_read_queries": zero_reads,
                "latency_p50_ms": round(lats[len(lats) // 2] * 1000, 2),
                "latency_p95_ms": round(lats[int(len(lats) * 0.95)] * 1000, 2),
                "mean_read_kb": round(statistics.fmean(reads) / 1024.0, 1) if reads else None,
            }
            if zero_reads is not None and zero_reads > 0:
                errors.append(f"G6: {role_label} ({col}) had {zero_reads}/{cold_n} zero-read queries (cache not evicted)")
        ratio = g6["target"]["latency_p95_ms"] / max(0.01, g6["source"]["latency_p95_ms"])
        g6["p95_ratio"] = round(ratio, 3)
        g6["p95_ratio_limit"] = cold_p95_ratio_limit
        if ratio > cold_p95_ratio_limit:
            errors.append(f"G6: target cold P95 ({g6['target']['latency_p95_ms']}ms) > {cold_p95_ratio_limit}x source ({g6['source']['latency_p95_ms']}ms)")

    return {
        "ok": not errors,
        "errors": errors,
        "queries": len(q_dense),
        "g5_recall": {
            "source_r10": round(statistics.fmean(src_r10), 4),
            "source_r100": round(statistics.fmean(src_r100), 4),
            "target_r10": round(statistics.fmean(tgt_r10), 4),
            "target_r100": round(statistics.fmean(tgt_r100), 4),
            "ci_r10": ci10,
            "ci_r100": ci100,
        },
        "g6_cold": g6,
    }


def _backend_is_reachable(url: str) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=3) as resp:
            return 200 <= resp.status < 500
    except urllib.error.HTTPError:
        return True
    except Exception:
        return False


def cutover_alias(
    client: QdrantClient,
    rest: Rest,
    source: str,
    target: str,
    *,
    confirm_cutover: bool,
    backend_health_urls: Sequence[str] = DEFAULT_BACKEND_HEALTH_URLS,
    tasks_db: Optional[Path] = None,
) -> dict[str, Any]:
    """Fail-closed alias cutover (Opus Stage-2): backend stopped (both doors) -> tasks idle ->
    payload_schema parity + G1+G2 -> DELETE old physical collection -> retried CREATE alias -> verify."""
    _check_distinct_names(source, target)
    if not confirm_cutover:
        raise SystemExit("refusing cutover without --confirm-cutover (deletes original float32 collection)")
    for url in backend_health_urls:
        if url and _backend_is_reachable(url):
            raise RuntimeError(f"refusing cutover: backend still reachable at {url}; stop backend first")
    if tasks_db is not None:
        active = find_active_tasks_sqlite(tasks_db)
        if active:
            raise RuntimeError(f"refusing cutover: SQLite tasks still running/pending: {active}")

    # Verify source is a physical collection (not already an alias) and target exists
    phys_before = {c["name"] for c in (rest.call("GET", "/collections").get("collections") or [])}
    if source not in phys_before:
        raise RuntimeError(f"source {source!r} is not a physical collection (physical={sorted(phys_before)})")
    if target not in phys_before:
        raise RuntimeError(f"target {target!r} does not exist (physical={sorted(phys_before)})")

    s_sig = _payload_schema_signature(client.get_collection(source))
    t_sig = _payload_schema_signature(client.get_collection(target))
    if s_sig != t_sig:
        raise RuntimeError(f"refusing cutover: payload_schema mismatch target={t_sig} vs source={s_sig}")

    g12 = check_g1_g2(client, source, target)
    if not g12["ok"]:
        raise RuntimeError(f"refusing cutover: final G1/G2 failed: {g12['errors']}")
    expected_count = g12["target_count"]
    if expected_count <= 0:
        raise RuntimeError(f"refusing cutover: expected_count={expected_count} must be > 0")

    # Irreversible step: delete physical source then immediately bind alias source -> target with retry
    retry_qdrant_operation(
        f"delete_collection {source}",
        lambda: client.delete_collection(source),
        max_attempts=RETRY_ATTEMPTS,
    )
    retry_qdrant_operation(
        f"create_alias {source}->{target}",
        lambda: client.update_collection_aliases(change_aliases_operations=[
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(collection_name=target, alias_name=source)
            )
        ]),
        max_attempts=RETRY_ATTEMPTS,
    )

    # Post-cutover assertions
    aliases = {
        a["alias_name"]: a["collection_name"]
        for a in (rest.call("GET", "/aliases").get("aliases") or [])
    }
    phys_after = {c["name"] for c in (rest.call("GET", "/collections").get("collections") or [])}
    if aliases.get(source) != target:
        raise RuntimeError(f"post-cutover alias check failed: expected {source}->{target}, got {aliases}")
    if source in phys_after:
        raise RuntimeError(f"post-cutover check failed: physical collection {source!r} still exists")
    alias_count = retry_qdrant_operation(
        f"count alias {source}",
        lambda: client.count(source, exact=True, timeout=READ_TIMEOUT_S),
        max_attempts=RETRY_ATTEMPTS,
    ).count
    if alias_count != expected_count:
        raise RuntimeError(f"post-cutover alias count {alias_count} != expected {expected_count}")

    res = {
        "cutover_ok": True,
        "alias": source,
        "target_collection": target,
        "count": alias_count,
        "aliases": aliases,
    }
    log("[cutover]", json.dumps(res))
    return res


def _telemetry_segment_uuids(rest: Rest, collection: str) -> set[str]:
    doc = rest.call("GET", "/telemetry?details_level=4")
    cols = ((doc.get("collections") or {}).get("collections")) or []
    uuids: set[str] = set()
    for col in cols:
        if col.get("id") != collection:
            continue
        for sh in col.get("shards") or []:
            for seg in (sh.get("local") or {}).get("segments") or []:
                info = seg.get("info") or {}
                if (info.get("num_points") or 0) > 0 and info.get("uuid"):
                    uuids.add(str(info["uuid"]))
    return uuids


def _on_disk_quant_always_ram(storage_path: Path, collection: str) -> list[Optional[bool]]:
    root = storage_path / "collections" / collection
    if not root.exists():
        return []
    vals: list[Optional[bool]] = []
    for cfg in root.rglob("quantized.config.json"):
        try:
            doc = json.loads(cfg.read_text(encoding="utf-8"))
            turbo = (doc.get("quantization_config") or {}).get("turbo") or {}
            if "always_ram" in turbo or "memory" in turbo:
                vals.append(bool(turbo.get("always_ram") is True or turbo.get("memory") == "pinned"))
        except (OSError, ValueError):
            vals.append(None)
    return vals


def pin_ram(
    client: QdrantClient,
    rest: Rest,
    target: str,
    *,
    storage_path: Optional[Path] = None,
    qdrant_cgroup: Optional[Path] = None,
    poll_s: float = 5.0,
    timeout_s: float = 28800.0,
) -> dict[str, Any]:
    """PATCH quantization `always_ram=True` on physical collection `<target>` (post-cutover, zero
    downtime) and wait until segment turnover / on-disk `quantized.config.json` confirms completion."""
    phys = {c["name"] for c in (rest.call("GET", "/collections").get("collections") or [])}
    if target not in phys:
        raise RuntimeError(
            f"pin-ram requires a physical collection name, not an alias (got {target!r}, physical={sorted(phys)})"
        )
    info = client.get_collection(target)
    qcfg = info.config.quantization_config
    if not isinstance(qcfg, models.TurboQuantization):
        raise RuntimeError(f"expected TurboQuantization on {target!r}, got {qcfg!r}")
    bits = qcfg.turbo.bits
    if qcfg.turbo.always_ram is True:
        out = {"target": target, "bits": bits.value, "always_ram": True, "already_pinned": True, "elapsed_seconds": 0.0}
        log("[pin-ram]", json.dumps(out))
        return out

    pre_uuids = retry_qdrant_operation(
        f"telemetry uuids {target}", lambda: _telemetry_segment_uuids(rest, target), max_attempts=RETRY_ATTEMPTS
    )
    started = time.monotonic()
    last_log = started
    saw_non_green = False
    retry_qdrant_operation(
        f"pin-ram patch {target}",
        lambda: client.update_collection(
            target,
            quantization_config=models.TurboQuantization(
                turbo=models.TurboQuantQuantizationConfig(bits=bits, always_ram=True)
            ),
        ),
        max_attempts=RETRY_ATTEMPTS,
    )
    while True:
        time.sleep(poll_s)
        elapsed = time.monotonic() - started
        cur = retry_qdrant_operation(f"status {target}", lambda: client.get_collection(target), max_attempts=RETRY_ATTEMPTS)
        opt_ok = (cur.optimizer_status == models.OptimizersStatusOneOf.OK
                  or str(cur.optimizer_status).lower() == "ok")
        if cur.status != models.CollectionStatus.GREEN or not opt_ok:
            saw_non_green = True

        # Prevent false-early GREEN before ConfigMismatchOptimizer wakes up (Helium/Neon P1):
        # require either all on-disk quantized configs show always_ram=True, OR segment UUIDs
        # actually rotated (for non-empty collections), OR optimizer transitioned out of GREEN.
        cur_uuids = retry_qdrant_operation(
            f"telemetry uuids {target}", lambda: _telemetry_segment_uuids(rest, target), max_attempts=RETRY_ATTEMPTS
        )
        disk_flags = _on_disk_quant_always_ram(storage_path, target) if storage_path else []
        disk_ok = bool(disk_flags) and all(f is True for f in disk_flags)
        uuids_rotated = (not pre_uuids) or (bool(cur_uuids) and cur_uuids.isdisjoint(pre_uuids))
        rebuild_confirmed = disk_ok if storage_path is not None else (uuids_rotated or saw_non_green)

        if cur.status == models.CollectionStatus.GREEN and opt_ok and cur.config.quantization_config.turbo.always_ram is True and rebuild_confirmed:
            out = {
                "target": target,
                "bits": bits.value,
                "always_ram": True,
                "elapsed_seconds": round(elapsed, 1),
                "pre_segments": len(pre_uuids),
                "post_segments": len(cur_uuids),
                "uuids_rotated": uuids_rotated,
                "disk_confirmed": disk_ok,
            }
            log("[pin-ram]", json.dumps(out))
            return out

        if elapsed - (last_log - started) >= 60.0:
            last_log = time.monotonic()
            extra = ""
            if qdrant_cgroup is not None:
                st = read_cgroup_memory_stat(qdrant_cgroup)
                psi = read_psi_some(qdrant_cgroup)
                extra = f" qdrant_anon={st.get('anon', 0) / (1024 ** 3):.2f}GiB psi={psi.get('avg10', -1):.2f}%"
            log(f"[pin-ram] elapsed={elapsed:.0f}s status={cur.status} opt={cur.optimizer_status} "
                f"rotated={len(cur_uuids - pre_uuids)}/{len(pre_uuids)}{extra}")
        if elapsed > timeout_s:
            raise TimeoutError(
                f"pin-ram on {target!r} did not finish within {timeout_s:.0f}s "
                f"(status={cur.status}, opt={cur.optimizer_status}, rotated={uuids_rotated}, disk_ok={disk_ok})"
            )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:16333")
    parser.add_argument("--grpc-port", type=int, default=16334)
    parser.add_argument("--target-url", default=None, help="optional separate target Qdrant HTTP URL (create/copy only)")
    parser.add_argument("--target-grpc-port", type=int, default=None, help="target Qdrant gRPC port (required with --target-url on copy)")
    sub = parser.add_subparsers(dest="command", required=True)

    cr = sub.add_parser("create", help="create turbo8+bits1 mirror of source")
    cr.add_argument("--source", required=True)
    cr.add_argument("--target", required=True)
    cr.add_argument("--datatype", default="turbo8")
    cr.add_argument("--bits", default="bits1", choices=["bits1", "bits1_5", "bits2"])
    cr.add_argument("--always-ram", action="store_true", help="pin TurboQuant index in RAM from creation (for offline build)")
    cr.add_argument("--max-segment-size-kb", type=int, default=None, help="override optimizer max_segment_size (KB)")
    cr.add_argument("--default-segment-number", type=int, default=None, help="override optimizer default_segment_number")

    cp = sub.add_parser("copy", help="resumable throttled id-range copy")
    cp.add_argument("--source", required=True)
    cp.add_argument("--target", required=True)
    cp.add_argument("--state", type=Path, required=True)
    cp.add_argument("--batch", type=int, default=256)
    cp.add_argument("--limit", type=int, default=None)
    cp.add_argument("--start-id", type=int, default=None)
    cp.add_argument("--end-id", type=int, default=None)
    cp.add_argument("--disk-path", type=Path, default=Path("/home/arc/retrival-4090-migration/retrival/data/indices"))
    cp.add_argument("--min-free-gib", type=float, default=80.0)
    cp.add_argument("--pause-s", type=float, default=0.0)
    cp.add_argument("--qdrant-cgroup", type=Path, default=DEFAULT_PROD_QDRANT_CGROUP)
    cp.add_argument("--max-qdrant-anon-gib", type=float, default=11.0)
    cp.add_argument("--max-qdrant-psi", type=float, default=5.0)
    cp.add_argument("--min-mem-avail-gib", type=float, default=1.5)
    cp.add_argument("--f16-sidecar", type=Path, default=None)
    cp.add_argument("--tasks-db", type=Path, default=Path("/home/arc/retrival-4090-migration/retrival/data/db/retrieval.db"))
    cp.add_argument("--probe-cmd", type=str, default=None, help='command prefix for remote cgroup/mem/tasks probe (e.g. "ssh 4090-88-lan"; "" runs local /bin/sh -c)')
    cp.add_argument("--probe-interval-s", type=float, default=None, help="minimum seconds between healthy headroom probes (default: 5.0 for remote --probe-cmd, 0.0 locally)")

    vf = sub.add_parser("verify", help="run pre-cutover gates G1-G4")
    vf.add_argument("--source", required=True)
    vf.add_argument("--target", required=True)
    vf.add_argument("--fidelity-sample", type=int, default=20000)
    vf.add_argument("--min-quant-cosine", type=float, default=DEFAULT_MIN_QUANT_COSINE)
    vf.add_argument("--reembed-sample", type=int, default=2000)
    vf.add_argument("--embed-url", default="http://127.0.0.1:18080/api/embed")
    vf.add_argument("--expected-datatype", default="turbo8")
    vf.add_argument("--expected-bits", default="bits1")
    vf.add_argument("--report", type=Path, default=None)

    gt = sub.add_parser("gate", help="run pre-cutover multi-segment gates G5 (recall) & G6 (cold latency)")
    gt.add_argument("--source", required=True)
    gt.add_argument("--target", required=True)
    gt.add_argument("--query-file", type=Path, required=True)
    gt.add_argument("--embed-url", default="http://127.0.0.1:18080/api/embed")
    gt.add_argument("--source-os", type=float, default=2.0)
    gt.add_argument("--target-os", type=float, default=4.0)
    gt.add_argument("--pool-os", type=float, default=8.0)
    gt.add_argument("--max-queries", type=int, default=0)
    gt.add_argument("--cold-queries", type=int, default=100)
    gt.add_argument("--storage-path", type=Path, default=Path("/home/arc/retrival-4090-migration/retrival/data/indices/qdrant_server"))
    gt.add_argument("--qdrant-pid", type=int, default=None)
    gt.add_argument("--report", type=Path, default=None)

    co = sub.add_parser("cutover", help="fail-closed alias cutover (requires stopped backend + --confirm-cutover)")
    co.add_argument("--source", required=True)
    co.add_argument("--target", required=True)
    co.add_argument("--backend-health-url", action="append", default=None)
    co.add_argument("--tasks-db", type=Path, default=Path("/home/arc/retrival-4090-migration/retrival/data/db/retrieval.db"))
    co.add_argument("--confirm-cutover", action="store_true")

    pr = sub.add_parser("pin-ram", help="PATCH always_ram=True post-cutover and wait green")
    pr.add_argument("--target", required=True)
    pr.add_argument("--storage-path", type=Path, default=Path("/home/arc/retrival-4090-migration/retrival/data/indices/qdrant_server"))
    pr.add_argument("--qdrant-cgroup", type=Path, default=DEFAULT_PROD_QDRANT_CGROUP)
    pr.add_argument("--timeout-s", type=float, default=28800.0)

    args = parser.parse_args(argv)
    target_url: Optional[str] = None
    if args.target_url is not None:
        target_url = args.target_url.strip()
        if not target_url:
            raise SystemExit("--target-url must be a non-empty URL when provided")
    target_grpc_port: Optional[int] = args.target_grpc_port
    if target_grpc_port is not None and target_grpc_port <= 0:
        raise SystemExit(f"--target-grpc-port must be > 0, got {target_grpc_port!r}")

    has_target_override = target_url is not None or target_grpc_port is not None
    if has_target_override and args.command not in ("create", "copy"):
        raise SystemExit(
            f"--target-url/--target-grpc-port is forbidden for {args.command!r} (single-instance .88 gate/cutover only)"
        )
    if target_grpc_port is not None and target_url is None:
        raise SystemExit("--target-grpc-port requires --target-url (refusing silent fallback to source --url)")
    if args.command == "copy" and target_url is not None and target_grpc_port is None:
        raise SystemExit("cross-instance copy requires BOTH --target-url and --target-grpc-port")

    rest = Rest(args.url)
    target_rest = Rest(target_url) if target_url is not None else rest
    client = _client(args.url, args.grpc_port)
    target_client = _client(target_url, target_grpc_port) if target_url is not None else client

    if args.command == "create":
        create_target_collection(
            rest, args.source, args.target,
            target_rest=target_rest,
            datatype=args.datatype, bits=args.bits,
            always_ram=args.always_ram,
            max_segment_size_kb=args.max_segment_size_kb,
            default_segment_number=args.default_segment_number,
        )
    elif args.command == "copy":
        probe_cmd = shlex.split(args.probe_cmd) if args.probe_cmd is not None else None
        probe_interval_s = (
            args.probe_interval_s
            if args.probe_interval_s is not None
            else (5.0 if probe_cmd else 0.0)
        )
        if not math.isfinite(probe_interval_s) or probe_interval_s < 0:
            raise SystemExit(f"--probe-interval-s must be finite and >= 0, got {probe_interval_s!r}")
        res = copy_collection_range(
            client, args.source, args.target,
            target_client=target_client,
            state_path=args.state, batch=args.batch,
            limit=args.limit, start_id=args.start_id, end_id=args.end_id,
            disk_path=args.disk_path, min_free_gib=args.min_free_gib, pause_s=args.pause_s,
            qdrant_cgroup=args.qdrant_cgroup,
            max_qdrant_anon_gib=args.max_qdrant_anon_gib, max_qdrant_psi_avg10=args.max_qdrant_psi,
            min_mem_available_gib=args.min_mem_avail_gib, f16_sidecar=args.f16_sidecar,
            tasks_db=args.tasks_db, probe_cmd=probe_cmd, probe_interval_s=probe_interval_s,
        )
        print(json.dumps(res, indent=2), flush=True)
        if res.get("stopped") or (args.limit is None and not res.get("done")):
            return 2
    elif args.command == "verify":
        res = verify_migration(
            client, args.source, args.target,
            fidelity_sample=args.fidelity_sample, min_quant_cosine=args.min_quant_cosine,
            reembed_sample=args.reembed_sample, embed_url=args.embed_url,
            expected_datatype=args.expected_datatype, expected_bits=args.expected_bits,
        )
        if args.report:
            write_text_atomic(args.report, json.dumps(res, indent=2))
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res["ok"] else 1
    elif args.command == "gate":
        res = run_shadow_gates(
            client, args.source, args.target, query_file=args.query_file,
            embed_url=args.embed_url, source_os=args.source_os, target_os=args.target_os,
            pool_os=args.pool_os, max_queries=args.max_queries, cold_queries=args.cold_queries,
            storage_path=args.storage_path, qdrant_pid=args.qdrant_pid,
        )
        if args.report:
            write_text_atomic(args.report, json.dumps(res, indent=2))
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res["ok"] else 1
    elif args.command == "cutover":
        urls = tuple(args.backend_health_url) if args.backend_health_url else DEFAULT_BACKEND_HEALTH_URLS
        cutover_alias(
            client, rest, args.source, args.target,
            confirm_cutover=args.confirm_cutover, backend_health_urls=urls,
            tasks_db=args.tasks_db,
        )
    elif args.command == "pin-ram":
        pin_ram(
            client, rest, args.target,
            storage_path=args.storage_path, qdrant_cgroup=args.qdrant_cgroup,
            timeout_s=args.timeout_s,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
