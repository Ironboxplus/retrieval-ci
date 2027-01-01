#!/usr/bin/env python3
"""Out-of-slice pre-flight guard and memory/PSI watchdog for isolated Qdrant trials on .88.

Runs OUTSIDE `qdrant-trial.slice` so systemd-oomd or cgroup throttling on the trial
slice never blinds the monitor. Enforces all Opus C5 thresholds:
- 60s continuous pre-flight gate before starting any trial work
- 2s polling loop that executes `systemctl --user stop <slice>` on any breach
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

DEFAULT_SLICE = "qdrant-trial.slice"
DEFAULT_USER_CGROUP = Path("/sys/fs/cgroup/user.slice/user-1001.slice/user@1001.service")
DEFAULT_APP_SLICE_CGROUP = DEFAULT_USER_CGROUP / "app.slice"
DEFAULT_PROD_QDRANT_CGROUP = DEFAULT_APP_SLICE_CGROUP / "arc-retrival-qdrant.service"


def slice_cgroup_path(user_cgroup: Path, slice_name: str) -> Path:
    """Resolve systemd hierarchical slice path per systemd.slice(5):
    `qdrant-trial.slice` lives under `qdrant.slice/qdrant-trial.slice`."""
    clean = slice_name.strip()
    if not clean.endswith(".slice"):
        clean = f"{clean}.slice"
    parts = clean[:-len(".slice")].split("-")
    cur = user_cgroup
    for i in range(len(parts)):
        cur = cur / f"{'-'.join(parts[:i + 1])}.slice"
    return cur


DEFAULT_TRIAL_SLICE_CGROUP = slice_cgroup_path(DEFAULT_USER_CGROUP, DEFAULT_SLICE)


def parse_memavailable_mib(meminfo_text: str) -> Optional[float]:
    for line in meminfo_text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1]) / 1024.0
    return None


def parse_vmstat_pswpin(vmstat_text: str) -> Optional[int]:
    for line in vmstat_text.splitlines():
        if line.startswith("pswpin "):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1])
    return None


def parse_psi_some(pressure_text: str, *, kind: str = "some") -> dict[str, float]:
    prefix = f"{kind} "
    out: dict[str, float] = {}
    for line in pressure_text.splitlines():
        if line.startswith(prefix):
            for tok in line.split()[1:]:
                k, _, v = tok.partition("=")
                if k in ("avg10", "avg60", "avg300"):
                    out[k] = float(v)
                elif k == "total":
                    out[k] = float(v)
    return out


def parse_cgroup_memory_stat(stat_text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in stat_text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in ("anon", "file", "kernel", "slab", "sock"):
            out[parts[0]] = int(parts[1])
    return out


def parse_cgroup_memory_events(events_text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in events_text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[parts[0]] = int(parts[1])
    return out


def read_memavailable_mib(path: Path = Path("/proc/meminfo")) -> Optional[float]:
    try:
        return parse_memavailable_mib(path.read_text(encoding="utf-8"))
    except OSError:
        return None


def read_vmstat_pswpin(path: Path = Path("/proc/vmstat")) -> Optional[int]:
    try:
        return parse_vmstat_pswpin(path.read_text(encoding="utf-8"))
    except OSError:
        return None


def read_psi_some(cgroup_dir: Path, *, kind: str = "some") -> dict[str, float]:
    try:
        return parse_psi_some((cgroup_dir / "memory.pressure").read_text(encoding="utf-8"), kind=kind)
    except OSError:
        return {}


def read_cgroup_memory_stat(cgroup_dir: Path) -> dict[str, int]:
    try:
        return parse_cgroup_memory_stat((cgroup_dir / "memory.stat").read_text(encoding="utf-8"))
    except OSError:
        return {}


def read_cgroup_memory_events(cgroup_dir: Path) -> dict[str, int]:
    try:
        return parse_cgroup_memory_events((cgroup_dir / "memory.events").read_text(encoding="utf-8"))
    except OSError:
        return {}


def read_child_cgroup_anon_mib(slice_cgroup: Path) -> dict[str, float]:
    """Read per-child-unit anon memory (MiB) directly under the trial slice for attribution."""
    out: dict[str, float] = {}
    try:
        entries = sorted(slice_cgroup.iterdir(), key=lambda p: p.name)
    except OSError:
        return out
    for child in entries:
        if not child.is_dir():
            continue
        stat = read_cgroup_memory_stat(child)
        if "anon" in stat:
            out[child.name] = round(stat["anon"] / (1024.0 ** 2), 1)
    return out


def is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex((host, port)) != 0


def find_active_ingest_tasks(api_base: str, *, opener=None) -> list[dict]:
    """Return tasks in running/pending whose active stage writes to Qdrant (`ingest` or `write`)."""
    http = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
    active: list[dict] = []
    seen_ids: set[int] = set()
    for status in ("running", "pending"):
        page = 1
        fetched = 0
        while True:
            url = f"{api_base.rstrip('/')}/api/tasks?status={status}&page={page}&page_size=100"
            with http.open(url, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            tasks = data if isinstance(data, list) else (data.get("tasks") or data.get("items") or [])
            total = data.get("total", len(tasks)) if isinstance(data, dict) else len(tasks)
            if not tasks:
                break
            for task in tasks:
                tid = task.get("id")
                if tid is None or tid in seen_ids:
                    continue
                seen_ids.add(tid)
                with http.open(f"{api_base.rstrip('/')}/api/tasks/{tid}/subtasks", timeout=10) as sr:
                    sdata = json.loads(sr.read().decode("utf-8"))
                subs = sdata if isinstance(sdata, list) else (sdata.get("subtasks") or sdata.get("items") or [])
                running_stages = [s.get("subtask_key") for s in subs if s.get("status") == "running"]
                if any(st in ("ingest", "write") for st in running_stages) or (
                    not subs and status == "running" and "ingest" in str(task.get("task_type") or "")
                ):
                    active.append({"task_id": tid, "status": status, "running_stages": running_stages})
            fetched += len(tasks)
            if fetched >= total or len(tasks) < 100:
                break
            page += 1
    return active


@dataclass(frozen=True)
class WatchdogThresholds:
    min_mem_available_mib: float = 750.0
    max_app_slice_avg10: float = 5.0
    max_prod_qdrant_avg10: float = 5.0
    max_trial_avg10: float = 20.0
    max_user_avg10: float = 25.0
    max_user_full_avg10: float = 25.0
    max_trial_anon_mib: float = 600.0
    min_pswpin_floor_pps: float = 256.0
    pswpin_multiplier: float = 3.0
    pswpin_sustain_seconds: float = 30.0


FATAL_MEMORY_EVENTS: tuple[str, ...] = ("max", "oom", "oom_kill", "oom_group_kill")


@dataclass(frozen=True)
class WatchdogSample:
    ts: float
    mem_available_mib: Optional[float]
    user_avg10: Optional[float]
    prod_qdrant_avg10: Optional[float]
    trial_avg10: float
    trial_anon_mib: float
    trial_events_high: int
    pswpin_pps: float
    app_slice_avg10: Optional[float] = 0.0
    user_full_avg10: Optional[float] = 0.0
    trial_file_mib: float = 0.0
    trial_child_anon_mib: dict[str, float] = field(default_factory=dict)
    trial_events_max: int = 0
    trial_events_oom: int = 0
    trial_events_oom_kill: int = 0
    trial_events_oom_group_kill: int = 0


class WatchdogEvaluator:
    """Pure stateful C5 breach evaluator (testable without systemd or /proc)."""

    def __init__(
        self,
        thresholds: WatchdogThresholds,
        *,
        baseline_pswpin_pps: float = 0.0,
        initial_trial_high_events: int = 0,
        initial_trial_events: Optional[dict[str, int]] = None,
    ):
        self.thresholds = thresholds
        self.baseline_pswpin_pps = max(0.0, float(baseline_pswpin_pps))
        init_ev = dict(initial_trial_events or {})
        self._high_baseline = int(init_ev.get("high", initial_trial_high_events))
        self.high_delta: int = 0
        self._fatal_baselines: dict[str, int] = {
            k: int(init_ev.get(k, 0)) for k in FATAL_MEMORY_EVENTS
        }
        self._pswpin_breach_since: Optional[float] = None

    def check(self, sample: WatchdogSample) -> Optional[str]:
        t = self.thresholds
        # Track cgroup v2 `high` delta for observability ONLY: MemoryHigh=1.25G
        # legitimately throttles/reclaims clean file page cache during large writes
        # and mmap eval reads; actual reclaim pain is guarded by trial_avg10 >= 20%.
        if sample.trial_events_high < self._high_baseline:
            self._high_baseline = sample.trial_events_high
        self.high_delta = sample.trial_events_high - self._high_baseline

        if sample.mem_available_mib is not None and sample.mem_available_mib < t.min_mem_available_mib:
            return f"MemAvailable {sample.mem_available_mib:.0f} MiB < {t.min_mem_available_mib:.0f} MiB"

        # Production protection signals FIRST (Opus PSI hierarchy fix): fail closed on
        # unreadable PSI files so a broken cgroup path can never silently disable guards.
        if sample.app_slice_avg10 is None:
            return "app.slice memory.pressure unreadable (fail-closed)"
        if sample.app_slice_avg10 >= t.max_app_slice_avg10:
            return f"app.slice memory.pressure some avg10={sample.app_slice_avg10:.2f}% >= {t.max_app_slice_avg10:.1f}%"
        if sample.prod_qdrant_avg10 is None:
            return "prod Qdrant memory.pressure unreadable (fail-closed)"
        if sample.prod_qdrant_avg10 >= t.max_prod_qdrant_avg10:
            return f"prod Qdrant memory.pressure some avg10={sample.prod_qdrant_avg10:.2f}% >= {t.max_prod_qdrant_avg10:.1f}%"
        if sample.user_avg10 is None or sample.user_full_avg10 is None:
            return "user@1001 memory.pressure unreadable (fail-closed)"
        if sample.user_avg10 >= t.max_user_avg10:
            return f"user@1001 memory.pressure some avg10={sample.user_avg10:.2f}% >= {t.max_user_avg10:.1f}%"
        if sample.user_full_avg10 >= t.max_user_full_avg10:
            return f"user@1001 memory.pressure full avg10={sample.user_full_avg10:.2f}% >= {t.max_user_full_avg10:.1f}%"

        if sample.trial_avg10 >= t.max_trial_avg10:
            return f"trial slice memory.pressure some avg10={sample.trial_avg10:.2f}% >= {t.max_trial_avg10:.1f}%"

        fatal_values = {
            "max": sample.trial_events_max,
            "oom": sample.trial_events_oom,
            "oom_kill": sample.trial_events_oom_kill,
            "oom_group_kill": sample.trial_events_oom_group_kill,
        }
        for key in FATAL_MEMORY_EVENTS:
            cur = int(fatal_values[key])
            prev = self._fatal_baselines[key]
            if cur < prev:
                # Slice was recreated/restarted; re-baseline so future increments are caught.
                self._fatal_baselines[key] = cur
            elif cur > prev:
                delta = cur - prev
                self._fatal_baselines[key] = cur
                return f"trial slice memory.events {key} increased by {delta} (now {cur})"

        if sample.trial_anon_mib > t.max_trial_anon_mib:
            return f"trial slice anon {sample.trial_anon_mib:.1f} MiB > {t.max_trial_anon_mib:.0f} MiB"

        pswpin_limit = max(t.pswpin_multiplier * self.baseline_pswpin_pps, t.min_pswpin_floor_pps)
        if sample.pswpin_pps > pswpin_limit:
            if self._pswpin_breach_since is None:
                self._pswpin_breach_since = sample.ts
            elif sample.ts - self._pswpin_breach_since >= t.pswpin_sustain_seconds:
                return (f"pswpin {sample.pswpin_pps:.1f} pages/s > {pswpin_limit:.1f} pages/s "
                        f"for {sample.ts - self._pswpin_breach_since:.1f}s")
        else:
            self._pswpin_breach_since = None
        return None


def run_preflight(
    *,
    duration_s: float = 60.0,
    interval_s: float = 2.0,
    min_mem_available_mib: float = 1536.0,
    min_free_disk_gib: float = 150.0,
    disk_path: Path = Path("/home/arc/retrival-4090-migration/retrival/data/indices"),
    ports: tuple[int, ...] = (16335, 16336),
    api_base: Optional[str] = "http://127.0.0.1:18080",
    allow_active_ingest: bool = False,
    user_cgroup: Path = DEFAULT_USER_CGROUP,
    app_slice_cgroup: Path = DEFAULT_APP_SLICE_CGROUP,
    prod_qdrant_cgroup: Path = DEFAULT_PROD_QDRANT_CGROUP,
) -> dict:
    errors: list[str] = []
    free_gib = shutil.disk_usage(disk_path).free / (1024 ** 3)
    if free_gib < min_free_disk_gib:
        errors.append(f"disk free {free_gib:.1f} GiB < {min_free_disk_gib:.0f} GiB")

    busy_ports = [p for p in ports if not is_port_free(p)]
    if busy_ports:
        errors.append(f"ports already in use: {busy_ports}")

    active_ingest: list[dict] = []
    if api_base:
        try:
            active_ingest = find_active_ingest_tasks(api_base)
            if active_ingest and not allow_active_ingest:
                errors.append(f"active ingest stage running: {active_ingest}")
        except Exception as exc:
            errors.append(f"failed to query {api_base}/api/tasks: {exc}")

    min_avail = float("inf")
    max_user_avg10 = 0.0
    max_user_avg60 = 0.0
    max_app_avg10 = 0.0
    max_app_avg60 = 0.0
    max_prod_avg10 = 0.0
    user_psi_seen = False
    app_psi_seen = False
    prod_psi_seen = False
    pswpin_start = read_vmstat_pswpin()
    t0 = time.monotonic()
    samples = 0
    while True:
        avail = read_memavailable_mib()
        if avail is not None:
            min_avail = min(min_avail, avail)
        u_psi = read_psi_some(user_cgroup)
        a_psi = read_psi_some(app_slice_cgroup)
        p_psi = read_psi_some(prod_qdrant_cgroup)
        if u_psi:
            user_psi_seen = True
            max_user_avg10 = max(max_user_avg10, u_psi.get("avg10", 0.0))
            max_user_avg60 = max(max_user_avg60, u_psi.get("avg60", 0.0))
        if a_psi:
            app_psi_seen = True
            max_app_avg10 = max(max_app_avg10, a_psi.get("avg10", 0.0))
            max_app_avg60 = max(max_app_avg60, a_psi.get("avg60", 0.0))
        if p_psi:
            prod_psi_seen = True
            max_prod_avg10 = max(max_prod_avg10, p_psi.get("avg10", 0.0))
        samples += 1
        elapsed = time.monotonic() - t0
        if elapsed >= duration_s:
            break
        time.sleep(min(interval_s, max(0.1, duration_s - elapsed)))
    elapsed = max(time.monotonic() - t0, 1e-6)
    pswpin_end = read_vmstat_pswpin()
    baseline_pswpin_pps = (
        max(0.0, (pswpin_end - pswpin_start) / elapsed)
        if pswpin_start is not None and pswpin_end is not None else 0.0
    )

    if min_avail == float("inf") or min_avail < min_mem_available_mib:
        errors.append(f"MemAvailable min {min_avail:.0f} MiB < {min_mem_available_mib:.0f} MiB")
    if not user_psi_seen:
        errors.append(f"unreadable user cgroup PSI at {user_cgroup / 'memory.pressure'}")
    elif max_user_avg10 >= 5.0 or max_user_avg60 >= 2.0:
        errors.append(f"user@1001 PSI too high: avg10={max_user_avg10:.2f}%, avg60={max_user_avg60:.2f}%")
    if not app_psi_seen:
        errors.append(f"unreadable app.slice cgroup PSI at {app_slice_cgroup / 'memory.pressure'}")
    elif max_app_avg10 >= 5.0 or max_app_avg60 >= 2.0:
        errors.append(f"app.slice PSI too high: avg10={max_app_avg10:.2f}%, avg60={max_app_avg60:.2f}%")
    if not prod_psi_seen:
        errors.append(f"unreadable prod Qdrant cgroup PSI at {prod_qdrant_cgroup / 'memory.pressure'}")
    elif max_prod_avg10 > 0.0:
        errors.append(f"prod Qdrant PSI non-zero: avg10={max_prod_avg10:.2f}%")

    return {
        "ok": not errors,
        "errors": errors,
        "samples": samples,
        "duration_s": round(elapsed, 1),
        "min_mem_available_mib": round(min_avail, 1) if min_avail != float("inf") else None,
        "free_disk_gib": round(free_gib, 1),
        "max_user_avg10": round(max_user_avg10, 3),
        "max_user_avg60": round(max_user_avg60, 3),
        "max_app_slice_avg10": round(max_app_avg10, 3),
        "max_app_slice_avg60": round(max_app_avg60, 3),
        "max_prod_qdrant_avg10": round(max_prod_avg10, 3),
        "baseline_pswpin_pps": round(baseline_pswpin_pps, 2),
        "active_ingest": active_ingest,
    }


def stop_trial_slice(slice_name: str = DEFAULT_SLICE) -> tuple[int, str]:
    try:
        res = subprocess.run(
            ["systemctl", "--user", "stop", slice_name],
            capture_output=True, text=True, timeout=30,
        )
        return res.returncode, (res.stderr or res.stdout or "").strip()[:300]
    except subprocess.TimeoutExpired:
        return 124, f"systemctl stop {slice_name} timed out after 30s"


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_watch_loop(
    *,
    slice_name: str = DEFAULT_SLICE,
    thresholds: WatchdogThresholds,
    baseline_pswpin_pps: float = 0.0,
    interval_s: float = 2.0,
    heartbeat_s: float = 30.0,
    max_duration_s: float = 0.0,
    user_cgroup: Path = DEFAULT_USER_CGROUP,
    app_slice_cgroup: Path = DEFAULT_APP_SLICE_CGROUP,
    prod_qdrant_cgroup: Path = DEFAULT_PROD_QDRANT_CGROUP,
    trial_cgroup: Optional[Path] = None,
    stop_fn: Callable[[str], tuple[int, str] | int] = stop_trial_slice,
    receipt_path: Optional[Path] = None,
) -> int:
    resolved_trial_cgroup = trial_cgroup or slice_cgroup_path(user_cgroup, slice_name)
    # Clear any stale receipt from an earlier aborted run so a clean run never leaves a false alarm (Neon P2 #3).
    if receipt_path:
        receipt_path.unlink(missing_ok=True)
    init_events = read_cgroup_memory_events(resolved_trial_cgroup)
    evaluator = WatchdogEvaluator(
        thresholds, baseline_pswpin_pps=baseline_pswpin_pps, initial_trial_events=init_events
    )
    prev_pswpin = read_vmstat_pswpin()
    prev_ts = time.monotonic()
    started = prev_ts
    last_hb = prev_ts
    max_trial_anon = 0.0
    max_child_anon: dict[str, float] = {}

    while True:
        time.sleep(interval_s)
        now = time.monotonic()
        cur_pswpin = read_vmstat_pswpin()
        dt = max(now - prev_ts, 1e-6)
        pps = (
            max(0.0, (cur_pswpin - prev_pswpin) / dt)
            if cur_pswpin is not None and prev_pswpin is not None else 0.0
        )
        prev_pswpin, prev_ts = cur_pswpin, now

        t_stat = read_cgroup_memory_stat(resolved_trial_cgroup)
        t_anon_mib = t_stat.get("anon", 0) / (1024.0 ** 2)
        t_file_mib = t_stat.get("file", 0) / (1024.0 ** 2)
        t_events = read_cgroup_memory_events(resolved_trial_cgroup)
        child_anon = read_child_cgroup_anon_mib(resolved_trial_cgroup)
        max_trial_anon = max(max_trial_anon, t_anon_mib)
        # Track 2s peak per child unit (and aggregated across transient client *.scope units)
        # so short merge spikes between heartbeats are captured for Opus Q2 R9 extrapolation.
        for cname, cmib in child_anon.items():
            max_child_anon[cname] = max(max_child_anon.get(cname, 0.0), cmib)
            if cname.endswith(".scope"):
                max_child_anon["client_scope_peak"] = max(max_child_anon.get("client_scope_peak", 0.0), cmib)
        u_some = read_psi_some(user_cgroup, kind="some")
        u_full = read_psi_some(user_cgroup, kind="full")
        a_some = read_psi_some(app_slice_cgroup, kind="some")
        p_some = read_psi_some(prod_qdrant_cgroup, kind="some")
        sample = WatchdogSample(
            ts=now,
            mem_available_mib=read_memavailable_mib(),
            user_avg10=u_some.get("avg10"),
            user_full_avg10=u_full.get("avg10"),
            app_slice_avg10=a_some.get("avg10"),
            prod_qdrant_avg10=p_some.get("avg10"),
            trial_avg10=read_psi_some(resolved_trial_cgroup, kind="some").get("avg10", 0.0),
            trial_anon_mib=t_anon_mib,
            trial_events_high=t_events.get("high", 0),
            pswpin_pps=pps,
            trial_file_mib=round(t_file_mib, 1),
            trial_child_anon_mib=child_anon,
            trial_events_max=t_events.get("max", 0),
            trial_events_oom=t_events.get("oom", 0),
            trial_events_oom_kill=t_events.get("oom_kill", 0),
            trial_events_oom_group_kill=t_events.get("oom_group_kill", 0),
        )
        reason = evaluator.check(sample)
        if reason is not None:
            # Persist and flush BEFORE stopping the slice: stopping the slice terminates
            # foreground clients and can trigger a parent driver's EXIT trap immediately.
            payload = {
                "triggered": True,
                "stop_status": "stopping",
                "reason": reason,
                "slice": slice_name,
                "trial_cgroup": str(resolved_trial_cgroup),
                "stop_rc": None,
                "stop_detail": "",
                "sample": asdict(sample),
                "trial_events_high_delta": evaluator.high_delta,
                "max_trial_anon_mib": round(max_trial_anon, 1),
                "max_trial_child_anon_mib": dict(max_child_anon),
            }
            if receipt_path:
                _write_json_atomic(receipt_path, payload)
            print(json.dumps(payload), flush=True)
            stop_res = stop_fn(slice_name)
            rc, err_msg = stop_res if isinstance(stop_res, tuple) else (int(stop_res), "")
            payload["stop_status"] = "stopped"
            payload["stop_rc"] = rc
            payload["stop_detail"] = err_msg
            if receipt_path:
                _write_json_atomic(receipt_path, payload)
            print(json.dumps(payload), flush=True)
            return 2
        if heartbeat_s > 0 and (now - last_hb) >= heartbeat_s:
            last_hb = now
            print(json.dumps({
                "heartbeat": True,
                "elapsed_s": round(now - started, 1),
                "mem_available_mib": round(sample.mem_available_mib, 1) if sample.mem_available_mib is not None else None,
                "trial_anon_mib": round(sample.trial_anon_mib, 1),
                "max_trial_anon_mib": round(max_trial_anon, 1),
                "trial_file_mib": sample.trial_file_mib,
                "trial_child_anon_mib": sample.trial_child_anon_mib,
                "max_trial_child_anon_mib": dict(max_child_anon),
                "app_slice_avg10": round(sample.app_slice_avg10, 2) if sample.app_slice_avg10 is not None else None,
                "prod_qdrant_avg10": round(sample.prod_qdrant_avg10, 2) if sample.prod_qdrant_avg10 is not None else None,
                "user_avg10": round(sample.user_avg10, 2) if sample.user_avg10 is not None else None,
                "user_full_avg10": round(sample.user_full_avg10, 2) if sample.user_full_avg10 is not None else None,
                "trial_avg10": round(sample.trial_avg10, 2),
                "trial_events_high": sample.trial_events_high,
                "trial_events_high_delta": evaluator.high_delta,
                "trial_events_fatal": {
                    "max": sample.trial_events_max,
                    "oom": sample.trial_events_oom,
                    "oom_kill": sample.trial_events_oom_kill,
                    "oom_group_kill": sample.trial_events_oom_group_kill,
                },
                "pswpin_pps": round(sample.pswpin_pps, 1),
            }), flush=True)
        if max_duration_s > 0 and (now - started) >= max_duration_s:
            payload = {
                "triggered": False,
                "trial_cgroup": str(resolved_trial_cgroup),
                "max_trial_anon_mib": round(max_trial_anon, 1),
                "max_trial_child_anon_mib": dict(max_child_anon),
                "trial_events_high_delta": evaluator.high_delta,
            }
            if receipt_path:
                _write_json_atomic(receipt_path, payload)
            print(json.dumps(payload), flush=True)
            return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pf = sub.add_parser("preflight", help="run 60s pre-flight C5 check")
    pf.add_argument("--duration", type=float, default=60.0)
    pf.add_argument("--min-mem-avail-mib", type=float, default=1536.0)
    pf.add_argument("--min-free-disk-gib", type=float, default=150.0)
    pf.add_argument("--disk-path", type=Path, default=Path("/home/arc/retrival-4090-migration/retrival/data/indices"))
    pf.add_argument("--api-base", default="http://127.0.0.1:18080")
    pf.add_argument("--allow-active-ingest", action="store_true")
    pf.add_argument("--out", type=Path, default=None)

    w = sub.add_parser("watch", help="watch trial slice outside cgroup and stop on C5 breach")
    w.add_argument("--slice", default=DEFAULT_SLICE)
    w.add_argument("--trial-cgroup", type=Path, default=None)
    w.add_argument("--baseline-pswpin-pps", type=float, default=0.0)
    w.add_argument("--max-trial-anon-mib", type=float, default=600.0)
    w.add_argument("--min-mem-avail-mib", type=float, default=750.0)
    w.add_argument("--interval", type=float, default=2.0)
    w.add_argument("--heartbeat", type=float, default=30.0)
    w.add_argument("--max-duration", type=float, default=0.0)
    w.add_argument("--receipt", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "preflight":
        res = run_preflight(
            duration_s=args.duration,
            min_mem_available_mib=args.min_mem_avail_mib,
            min_free_disk_gib=args.min_free_disk_gib,
            disk_path=args.disk_path,
            api_base=args.api_base or None,
            allow_active_ingest=args.allow_active_ingest,
        )
        if args.out:
            _write_json_atomic(args.out, res)
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res["ok"] else 1

    thresholds = WatchdogThresholds(
        min_mem_available_mib=args.min_mem_avail_mib,
        max_trial_anon_mib=args.max_trial_anon_mib,
    )
    return run_watch_loop(
        slice_name=args.slice,
        thresholds=thresholds,
        baseline_pswpin_pps=args.baseline_pswpin_pps,
        interval_s=args.interval,
        heartbeat_s=args.heartbeat,
        max_duration_s=args.max_duration,
        trial_cgroup=args.trial_cgroup,
        receipt_path=args.receipt,
    )


if __name__ == "__main__":
    sys.exit(main())
