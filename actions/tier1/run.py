"""tier1-to-115: download the papers of actions/tier1/remaining.json on a GitHub
runner and put them, as they arrive, into one Cfs volume on the shared 115 account.

One OpenList node (cluster member, receives the 115 pair), one Cfs storage
(volume /115/papers-cfs/tier1), several scripts/download_subset.py processes (one
per conference, ECCV one per year) and a feeder that moves every finished PDF
into the volume with PUT /api/fs/put and deletes the local copy.

Resume: at start the volume is listed (the Cfs index, no 115 call) and every paper
already in it is dropped from the manifest, so a rerun continues where the last
one stopped. A killed job loses only the files staged but not yet flushed; the
rerun downloads them again.

Shutdown: when every download process has ended, or at --deadline-seconds
(SIGINT to all of them), the feeder drains, the volume is drained with Cfs
"maintain" and StagedFiles / StagedDamaged must both be 0.

Layout inside the volume: <conference lower>/<year>/<sanitized paper_id>.pdf with
<paper_id>.provenance.json beside it, the same as on .88.

The node-driving code is actions/cfs_upload/openlist.py. The admin password is
read from OPENLIST_ADMIN_PASSWORD and is never printed.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "actions" / "cfs_upload"))
import openlist as ol  # noqa: E402
from pipeline.paper_crawler.ccf_a_main_corpus import sanitize_file_component  # noqa: E402

FAILED_RE = re.compile(r"Failed to download (\S+): (.*)")


def stamp() -> str:
    return time.strftime("%H:%M:%S")


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_progress(path: Path | None, doc: dict) -> None:
    """Replace ``path`` with ``doc`` as JSON in one rename, so a reader (the job entry, over ssh) sees the
    old file or the new one, never half of one. No path, no file."""
    if path is None:
        return
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    os.replace(part, path)


def rel_pdf(rec: dict) -> str:
    """Where the downloader puts a record's PDF below its --pdf-root."""
    return f"{rec['conference'].lower()}/{rec['year']}/{sanitize_file_component(rec['paper_id'])}.pdf"


def group_key(rec: dict) -> str:
    """One download process per conference; ECCV one per year (two hosts, two processes)."""
    name = re.sub(r"[^a-z0-9]+", "-", rec["conference"].lower()).strip("-")
    return f"{name}-{rec['year']}" if rec["conference"] == "ECCV" else name


class Feeder:
    """Moves finished PDFs from the download roots into the Cfs mount."""

    GIVE_UP_AFTER = 8  # failed puts of one file
    # Files beside a PDF (same stem) that go into the volume before it.
    COMPANIONS = (".provenance.json",)
    # Called with the PDF before its companions are looked for: it may make one.
    prepare = None

    def __init__(self, api: ol.Api, mount: str, roots: list[Path], uploaded_jsonl: Path, *,
                 concurrency: int, settle: float, max_consecutive_failures: int):
        self.api, self.mount, self.roots = api, mount, roots
        self.jsonl = open(uploaded_jsonl, "a", encoding="utf-8")
        self.settle = settle
        self.max_consec = max_consecutive_failures
        self.pool = ThreadPoolExecutor(concurrency)
        self.capacity = concurrency * 2
        self.lock = threading.Lock()
        self.inflight: set[Path] = set()
        self.attempts: collections.Counter = collections.Counter()
        self.retry_at: dict[Path, float] = {}
        self.given_up: dict[Path, str] = {}
        self.consecutive_failures = 0
        self.fatal = ""
        self.uploaded = 0
        self.uploaded_bytes = 0
        self.by_slice: collections.Counter = collections.Counter()
        self.bytes_by_slice: collections.Counter = collections.Counter()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _pdfs(self):
        for root in self.roots:
            for p in root.rglob("*.pdf"):
                if ".write_in_progress" not in p.name and p not in self.given_up:
                    yield root, p

    def pending(self) -> int:
        """PDFs on disk that still have to go (waiting to settle, in flight, in backoff)."""
        return sum(1 for _ in self._pdfs())

    def _eligible(self):
        now = time.time()
        for root, p in self._pdfs():
            with self.lock:
                if p in self.inflight or self.retry_at.get(p, 0) > now:
                    continue
            try:
                if now - p.stat().st_mtime < self.settle:
                    continue
            except OSError:
                continue
            yield root, p

    def _loop(self):
        while not self.stop.is_set():
            for root, p in self._eligible():
                with self.lock:
                    if len(self.inflight) >= self.capacity or self.fatal:
                        break
                    self.inflight.add(p)
                self.pool.submit(self._upload, root, p)
            self.stop.wait(5)

    def _upload(self, root: Path, pdf: Path):
        try:
            rel = pdf.relative_to(root).as_posix()
            size = pdf.stat().st_size
            sha = ol.sha256_file(pdf)
            prov, meta = pdf.with_suffix(".provenance.json"), {}
            start = time.time()
            if prov.exists():
                try:
                    meta = json.loads(prov.read_text(encoding="utf-8"))
                except ValueError:
                    meta = {}
            if self.prepare:
                self.prepare(pdf)
            # Companions first: a PDF in the volume then always has its record.
            companions = [c for c in (pdf.with_suffix(s) for s in self.COMPANIONS) if c.exists()]
            for c in companions:
                ol.put_file(self.api, self.mount, c.relative_to(root).as_posix(), c)
            ol.put_file(self.api, self.mount, rel, pdf)
            pdf.unlink()
            for c in companions:
                c.unlink()
            parts = rel.split("/")
            line = {"paper_id": meta.get("paper_id") or pdf.stem, "rel": rel, "conference": parts[0],
                    "year": parts[1], "bytes": size, "sha256": sha, "provenance": bool(meta),
                    "companions": [c.relative_to(root).as_posix() for c in companions],
                    "put_seconds": round(time.time() - start, 2)}
            with self.lock:
                self.jsonl.write(json.dumps(line) + "\n")
                self.jsonl.flush()
                self.uploaded += 1
                self.uploaded_bytes += size
                self.by_slice[(parts[0], parts[1])] += 1
                self.bytes_by_slice[(parts[0], parts[1])] += size
                self.consecutive_failures = 0
                self.attempts.pop(pdf, None)
        except Exception as exc:  # noqa: BLE001 - counted, retried, finally given up
            self._failed(pdf, exc)
        finally:
            with self.lock:
                self.inflight.discard(pdf)

    def _failed(self, path: Path, exc: Exception):
        msg = str(exc)[:300]
        with self.lock:
            self.attempts[path] += 1
            n = self.attempts[path]
            self.consecutive_failures += 1
            self.retry_at[path] = time.time() + min(300, 15 * 2 ** n)
            if n >= self.GIVE_UP_AFTER:
                self.given_up[path] = msg
            if self.consecutive_failures >= self.max_consec and not self.fatal:
                self.fatal = f"{self.consecutive_failures} puts in a row failed, last: {msg}"
        print(f"[{stamp()}] put of {path.name} failed ({n}): {msg}", flush=True)

    def busy(self) -> bool:
        with self.lock:
            return bool(self.inflight)

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=True)
        self.jsonl.close()


class RecordFeeder(Feeder):
    """Identity-rejection records (``<id>.json``, written by the downloader) go into the volume with the refused
    copy beside one (``<id>.pdf``), which then leaves the disk. The record stays: the downloader reads it to skip a
    URL already refused. A record is put again only when it changed since its last put in this run, so every run
    also sends the records earlier runs left; .88 counts them as settled papers in the download gate."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.put_mtime: dict[Path, float] = {}

    def _pdfs(self):  # here: the records whose current version is not in the volume yet
        for root in self.roots:
            for record in root.rglob("*.json"):
                try:
                    mtime = record.stat().st_mtime
                except OSError:
                    continue
                if self.put_mtime.get(record) != mtime and record not in self.given_up:
                    yield root, record

    def _upload(self, root: Path, record: Path):
        try:
            mtime = record.stat().st_mtime
            copy = record.with_suffix(".pdf")
            sent = []
            if copy.exists():  # the copy first: a record in the volume then has its copy, when there was one
                ol.put_file(self.api, self.mount, copy.relative_to(root).as_posix(), copy)
                sent.append(copy.relative_to(root).as_posix())
            rel = record.relative_to(root).as_posix()
            ol.put_file(self.api, self.mount, rel, record)
            sent.append(rel)
            copy.unlink(missing_ok=True)
            parts = rel.split("/")
            with self.lock:
                self.put_mtime[record] = mtime
                self.jsonl.write(json.dumps({"rel": rel, "sent": sent}) + "\n")
                self.jsonl.flush()
                self.uploaded += 1
                self.by_slice[(parts[0], parts[1])] += 1
                self.consecutive_failures = 0
                self.attempts.pop(record, None)
        except Exception as exc:  # noqa: BLE001 - counted, retried, finally given up
            self._failed(record, exc)
        finally:
            with self.lock:
                self.inflight.discard(record)


ATTEMPTS_KEPT = 10


def write_attempt_records(root: Path, failures: list[dict], records_by_id: dict[str, dict], when: str) -> int:
    """One record per paper this run tried and could not get: ``<root>/<conf lower>/<year>/<id>.json`` with the
    last ATTEMPTS_KEPT attempts (time, error). The volume gets it through a RecordFeeder; .88 reads it as "tried,
    still missing" (the slice may go on to ingest, the paper stays on the refill list)."""
    n = 0
    for f in failures:
        rec = records_by_id.get(f["paper_id"])
        if rec is None:
            continue
        path = root / Path(rel_pdf(rec)).with_suffix(".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
        attempts = (doc.get("attempts") or [])[-(ATTEMPTS_KEPT - 1):] + [{"at": when, "error": f["error"]}]
        doc = {"paper_id": rec["paper_id"], "conference": rec["conference"], "year": rec["year"],
               "attempts": attempts}
        tmp = path.with_name(path.name + ".part")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)
        n += 1
    return n


def slice_counts(paths) -> collections.Counter:
    c: collections.Counter = collections.Counter()
    for rel in paths:
        parts = rel.split("/")
        if len(parts) == 3 and rel.endswith(".pdf"):
            c[(parts[0], parts[1])] += 1
    return c


def collect_failures(logs: dict[str, Path]) -> list[dict]:
    out, seen = [], set()
    for key, path in logs.items():
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in FAILED_RE.finditer(text):
            pid, err = m.group(1), m.group(2).strip()[:300]
            if pid not in seen:
                seen.add(pid)
                out.append({"paper_id": pid, "group": key, "error": err})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--work-root", required=True, help="big disk: data dir, Cfs index, PDFs, corpus copies, logs")
    ap.add_argument("--out", required=True, help="summary, uploaded.jsonl, failures; never the data dir")
    ap.add_argument("--manifest", default=str(ROOT / "actions" / "tier1" / "remaining.json"))
    ap.add_argument("--limit", type=int, default=0, help="records per download process (0 = all)")
    ap.add_argument("--deadline-seconds", type=float, default=5 * 3600,
                    help="SIGINT to the downloaders after this long")
    ap.add_argument("--min-interval-seconds", type=float, default=3)
    ap.add_argument("--concurrency", type=int, default=4, help="parallel PUTs")
    ap.add_argument("--single-downloader", action="store_true",
                    help="one download process for all records instead of one per conference")
    ap.add_argument("--settle-seconds", type=float, default=10,
                    help="a PDF is moved only when its mtime is this old (its provenance is written by then)")
    ap.add_argument("--max-put-failures", type=int, default=25, help="consecutive failed PUTs that end the job")
    ap.add_argument("--backend", choices=["local", "115"], default="115")
    ap.add_argument("--backend-dir", default="", help="local backend: directory")
    ap.add_argument("--backend-mount", default="/115")
    ap.add_argument("--volume-subdir", default="papers-cfs/tier1")
    ap.add_argument("--cfs-mount", default="/cfs-papers")
    ap.add_argument("--threshold", default="64MiB")
    ap.add_argument("--transfers", type=int, default=4)
    ap.add_argument("--lease-ttl", default="5m")
    ap.add_argument("--stage-max", default="2GiB")
    ap.add_argument("--backend-wait", type=float, default=300)
    ap.add_argument("--cluster-config", action="store_true")
    ap.add_argument("--cluster-label", default="gha-papers")
    ap.add_argument("--cluster-seed", action="append", default=[])
    ap.add_argument("--cluster-wait", type=float, default=120)
    ap.add_argument("--progress-file", default="",
                    help="a JSON file replaced with the job's phase and counters as it runs (none: not written)")
    args = ap.parse_args()

    password = os.environ.get("OPENLIST_ADMIN_PASSWORD", "")
    if not password:
        print("OPENLIST_ADMIN_PASSWORD is not set", file=sys.stderr)
        return 2
    t_start = time.time()
    binary, work, out = Path(args.binary), Path(args.work_root), Path(args.out)
    data, logs_dir = work / "data", work / "logs"
    for d in (out, data, logs_dir):
        d.mkdir(parents=True, exist_ok=True)
    stats_file = out / "cfs-stats.json"
    server_log = work / "server.log"
    uploaded_jsonl = out / "uploaded.jsonl"
    summary: list[str] = ["## tier1-to-115", ""]
    procs: dict[str, subprocess.Popen] = {}
    proc_logs: dict[str, Path] = {}
    feeder: Feeder | None = None
    rejected: Feeder | None = None
    attempts: Feeder | None = None
    srv = None
    ok = False
    secrets = ol.secrets_of(password)
    fatal = ""
    progress_path = Path(args.progress_file) if args.progress_file else None
    progress: dict = {"started_at": utc_now()}

    def report(phase: str, **fields) -> None:
        """Publish the job's state; a progress file that cannot be written must not stop the job."""
        progress.update(phase=phase, updated_at=utc_now(), **fields)
        try:
            write_progress(progress_path, progress)
        except OSError as exc:
            print(f"progress file not written: {exc}", file=sys.stderr, flush=True)

    try:
        version = ol.binary_version(binary)
        summary.append(f"- binary: `{version}`")
        records = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        print(f"manifest: {len(records)} records", flush=True)
        report("starting", manifest_records=len(records))

        if args.cluster_config:
            ol.write_cluster_files(data, args.cluster_seed, args.cluster_label)
            print("cluster config and identity written", flush=True)
        srv = ol.start_server(binary, data, stats_file, server_log)
        api = ol.Api(password)
        ol.wait_ready(api, srv)
        api.login()
        node = ol.setup_backend(api, args.backend, args.backend_mount, backend_dir=args.backend_dir,
                                wait=args.backend_wait, cluster=args.cluster_config, cluster_wait=args.cluster_wait)
        if node:
            summary.append(f"- cluster node id: `{node}`")
        backend_path = f"{args.backend_mount}/{args.volume_subdir}"
        ol.create_cfs(api, args.cfs_mount, backend_path, str(work / "cfs-state"), threshold=args.threshold,
                      transfers=args.transfers, lease_ttl=args.lease_ttl, stage_max=args.stage_max)

        # Resume: what the volume already holds (the Cfs index, no 115 call).
        t0 = time.time()
        try:
            existing = ol.list_files(api, args.cfs_mount)
        except ol.ApiError as exc:  # an empty volume may answer "not found" for its root
            print(f"listing the volume failed, taking it as empty: {exc}", flush=True)
            existing = {}
        have = {rel for rel in existing if rel.endswith(".pdf")}
        print(f"volume lists {len(have)} papers already ({time.time() - t0:.1f}s)", flush=True)
        todo = [r for r in records if r.get("pdf_url") and rel_pdf(r) not in have]
        groups: dict[str, list[dict]] = collections.defaultdict(list)
        for r in todo:
            # One process takes host turns across every conference; a small host (cfscan, 1 GB RAM) runs only that.
            groups["all" if args.single_downloader else group_key(r)].append(r)
        if args.limit:
            groups = {k: v[:args.limit] for k, v in groups.items()}
        planned = [r for v in groups.values() for r in v]
        planned_ids = {rel_pdf(r) for r in planned}
        summary += [f"- manifest records: {len(records)}; already in the volume: {len(have)}; "
                    f"planned this run: {len(planned)} in {len(groups)} download processes"
                    + (f" (limit {args.limit} per process)" if args.limit else ""), ""]
        print(f"planned {len(planned)} records in {len(groups)} groups: "
              f"{ {k: len(v) for k, v in groups.items()} }", flush=True)
        report("downloading", manifest_records=len(records), in_volume_before=len(have), planned=len(planned),
               uploaded=0, uploaded_bytes=0, on_disk=0, failed=0)

        pdf_roots: list[Path] = []
        for key, recs in groups.items():
            corpus, pdf_root = work / "corpus" / key, work / "pdf" / key
            (corpus / "manifests").mkdir(parents=True, exist_ok=True)
            pdf_root.mkdir(parents=True, exist_ok=True)
            (corpus / "manifests" / "paper_manifest.json").write_text(
                json.dumps(recs, ensure_ascii=False), encoding="utf-8")
            pdf_roots.append(pdf_root)
            targets = sorted({(r["conference"], r["year"]) for r in recs})
            cmd = [sys.executable, "scripts/download_subset.py", "--corpus-root", str(corpus),
                   "--pdf-root", str(pdf_root), "--host-turns", "--concurrency", "1",
                   "--min-interval-seconds", str(args.min_interval_seconds),
                   *[a for c, y in targets for a in ("--target", f"{c}:{y}")]]
            proc_logs[key] = logs_dir / f"{key}.log"
            procs[key] = subprocess.Popen(cmd, cwd=ROOT, stdout=open(proc_logs[key], "wb"),
                                          stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        feeder = Feeder(api, args.cfs_mount, pdf_roots, uploaded_jsonl, concurrency=args.concurrency,
                        settle=args.settle_seconds, max_consecutive_failures=args.max_put_failures)
        feeder.thread.start()
        # Identity-rejection records of this and earlier runs (every corpus dir of the work root) go to the
        # volume's rejected_identity/, refused copies with them (RecordFeeder).
        for key in groups:
            (work / "corpus" / key / "rejected_identity").mkdir(parents=True, exist_ok=True)
        rejected_roots = sorted(p for p in (work / "corpus").glob("*/rejected_identity") if p.is_dir())
        rejected = RecordFeeder(api, f"{args.cfs_mount}/rejected_identity", rejected_roots,
                                out / "rejected_uploaded.jsonl", concurrency=1, settle=args.settle_seconds,
                                max_consecutive_failures=args.max_put_failures)
        rejected.thread.start()
        # Attempt records (this run's are written when the downloaders end) go to the volume's attempts/.
        attempts_root = work / "attempts"
        attempts_root.mkdir(parents=True, exist_ok=True)
        attempts = RecordFeeder(api, f"{args.cfs_mount}/attempts", [attempts_root], out / "attempts_uploaded.jsonl",
                                concurrency=1, settle=0, max_consecutive_failures=args.max_put_failures)
        attempts.thread.start()
        print(f"[{stamp()}] started {len(procs)} downloaders and the feeders", flush=True)

        deadline_hit = False
        last_report = 0.0
        last_progress = 0.0
        last_failed_count = 0.0
        failed_now = 0
        while True:
            running = [k for k, p in procs.items() if p.poll() is None]
            if not running:
                break
            if feeder.fatal or rejected.fatal or attempts.fatal:
                fatal = feeder.fatal or rejected.fatal or attempts.fatal
                break
            if time.time() - t_start > args.deadline_seconds:
                deadline_hit = True
                break
            if time.time() - last_progress >= 10:
                last_progress = time.time()
                if time.time() - last_failed_count >= 30:  # reads every downloader log: not on every write
                    last_failed_count = time.time()
                    failed_now = len(collect_failures(proc_logs))
                report("downloading", uploaded=feeder.uploaded, uploaded_bytes=feeder.uploaded_bytes,
                       on_disk=feeder.pending(), failed=failed_now)
            if time.time() - last_report > 60:
                last_report = time.time()
                try:
                    st = ol.read_stats(stats_file)
                    staged = f"staged {st.get('StagedFiles')} files {st.get('StagedBytes', 0)/1e6:.0f} MB"
                except (OSError, ValueError):
                    staged = "staged ?"
                free = shutil.disk_usage(work).free / 1e9
                print(f"[{stamp()}] running {len(running)}/{len(procs)} uploaded {feeder.uploaded} "
                      f"({feeder.uploaded_bytes/1e6:.0f} MB) on disk {feeder.pending()} {staged} free {free:.0f} GB",
                      flush=True)
            time.sleep(5)
        if deadline_hit or fatal:
            why = f"deadline {args.deadline_seconds:.0f}s" if deadline_hit else fatal
            print(f"[{stamp()}] stopping the downloaders: {why}", flush=True)
            for p in procs.values():
                if p.poll() is None:
                    p.send_signal(signal.SIGINT)
            stop_by = time.time() + 120
            for p in procs.values():
                try:
                    p.wait(max(1, stop_by - time.time()))
                except subprocess.TimeoutExpired:
                    p.kill()
            summary.append(f"- downloads stopped: {why}")
        print(f"[{stamp()}] downloaders ended: { {k: p.returncode for k, p in procs.items()} }", flush=True)
        by_id = {r["paper_id"]: r for r in planned}
        tried = write_attempt_records(attempts_root, collect_failures(proc_logs), by_id,
                                      time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        print(f"[{stamp()}] attempt records written for {tried} papers not obtained", flush=True)
        report("draining", uploaded=feeder.uploaded, uploaded_bytes=feeder.uploaded_bytes,
               on_disk=feeder.pending(), failed=len(collect_failures(proc_logs)), attempt_records=tried)

        # Drain the feeder: nothing is being written any more, so no settle time.
        feeders = (feeder, rejected, attempts)
        for f in feeders:
            f.settle = 0
        drain_by = time.time() + 1200
        while (any(f.pending() or f.busy() for f in feeders)
               and not any(f.fatal for f in feeders) and time.time() < drain_by):
            time.sleep(3)
        if any(f.fatal for f in feeders) and not fatal:
            fatal = next(f.fatal for f in feeders if f.fatal)
        for f in feeders:
            f.stop.set()
            f.close()
        print(f"[{stamp()}] attempt records put into the volume: {attempts.uploaded}, "
              f"not put {attempts.pending()}", flush=True)
        left = feeder.pending()
        print(f"[{stamp()}] rejection records put into the volume: {rejected.uploaded}, "
              f"not put {rejected.pending()}", flush=True)
        print(f"[{stamp()}] feeder drained, {left} PDFs left on disk, uploaded {feeder.uploaded}", flush=True)

        report("maintaining", uploaded=feeder.uploaded, uploaded_bytes=feeder.uploaded_bytes,
               on_disk=feeder.pending())
        t0 = time.time()
        res, maintain_s = ol.maintain(api, args.cfs_mount, timeout=3600)
        print(f"[{stamp()}] maintain: {maintain_s:.1f}s {res}", flush=True)
        time.sleep(1)
        stats = ol.read_stats(stats_file)
        (out / "cfs-stats-after-maintain.json").write_text(json.dumps(stats, indent=1))
        staged_ok = stats.get("StagedFiles") == 0 and stats.get("StagedDamaged") == 0

        failures = collect_failures(proc_logs)
        for p, msg in feeder.given_up.items():
            failures.append({"paper_id": p.stem, "group": "upload", "error": msg})
        (out / "failures.jsonl").write_text("".join(json.dumps(f) + "\n" for f in failures), encoding="utf-8")
        uploaded_rels = {json.loads(ln)["rel"] for ln in uploaded_jsonl.read_text().splitlines() if ln}
        remaining = sorted(planned_ids - uploaded_rels)
        (out / "remaining_ids.txt").write_text("\n".join(remaining) + "\n", encoding="utf-8")
        before = slice_counts(have)
        errs = collections.Counter(re.sub(r"\d+", "N", f["error"])[:90] for f in failures)

        summary += [
            f"- uploaded this run: {feeder.uploaded} papers, {feeder.uploaded_bytes/1e6:.1f} MB "
            f"(in the volume now: {len(have) + feeder.uploaded})",
            f"- not uploaded of this run's plan: {len(remaining)} (ids in remaining_ids.txt); PDFs left on disk: {left}",
            f"- downloader failures recorded: {len(failures)} (failures.jsonl)",
            f"- maintain: {maintain_s:.1f}s, answer `{json.dumps(res)}`",
            f"- stats after maintain: StagedFiles={stats.get('StagedFiles')} StagedBytes={stats.get('StagedBytes')} "
            f"StagedDamaged={stats.get('StagedDamaged')} -> {'ok' if staged_ok else 'NOT drained'}",
            f"- wall time: {(time.time() - t_start)/60:.0f} min",
            f"- exit codes: { {k: p.returncode for k, p in procs.items()} }",
        ]
        if fatal:
            summary.append(f"- **stopped early: {fatal}**")
        summary += ["", "| conference | year | in volume before | uploaded now | MB now |", "|---|---|---:|---:|---:|"]
        for (c, y) in sorted(set(before) | set(feeder.by_slice)):
            summary.append(f"| {c} | {y} | {before.get((c, y), 0)} | {feeder.by_slice.get((c, y), 0)} | "
                           f"{feeder.bytes_by_slice.get((c, y), 0)/1e6:.1f} |")
        if errs:
            summary += ["", "failure kinds:", ""] + [f"- {n} x {e}" for e, n in errs.most_common(15)]
        ok = staged_ok and not fatal
        if not ok:
            progress["error"] = ol.redact(fatal or "the volume still holds staged files after maintain", *secrets)
    except Exception as exc:  # noqa: BLE001 - reported in the summary, then fail
        progress["error"] = ol.redact(str(exc), *secrets)
        summary += ["", f"**FAILED:** {ol.redact(str(exc), *secrets)}"]
        print("FAILED:", ol.redact(str(exc), *secrets), file=sys.stderr)
        print("--- server log tail ---\n" + ol.server_log_tail(server_log, *secrets), file=sys.stderr)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for f in (feeder, rejected, attempts):
            if f is not None:
                f.stop.set()
        ol.stop_server(srv)
    print("--- server log excerpt ---\n" + ol.server_log_excerpt(server_log, ol.LOG_EXCERPT_PATTERNS, *secrets))
    for key, path in proc_logs.items():
        try:
            tail = path.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]
        except OSError:
            continue
        print(f"--- {key}: " + " | ".join(t[:160] for t in tail))
    summary += ["", f"**result: {'PASS' if ok else 'FAIL'}**"]
    (out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    # After the summary: a reader that sees "done" finds the verdict beside it.
    report("done", ok=ok)
    print("\n".join(summary))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
