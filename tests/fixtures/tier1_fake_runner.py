"""Stand-in for actions/tier1/run.py in the job-entry and fetch-stage tests.

The real runner needs an OpenList node with a 115 account and the internet; this one speaks the same
protocol toward its caller: it takes run.py's placement arguments (--manifest --out --deadline-seconds
--progress-file), walks the same phases (starting, downloading, draining, maintaining, done) writing the
progress file by replacement, and ends with out/summary.md carrying ``**result: PASS|FAIL**``. Where run.py
puts each PDF into the 115 volume, this one writes a small PDF into --volume-dir at the same layout
(<conference lower>/<year>/<sanitized paper_id>.pdf), so a node serving that directory shows what a real
run would have uploaded.

Test controls: --step (seconds per paper), --hold-after N with --hold-file F (stop after N papers until
F exists), --fail (end the way a failed run ends), --fail-start (die before any progress file).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path


def sanitize(paper_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", paper_id)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--progress-file", required=True)
    ap.add_argument("--deadline-seconds", default="0")
    ap.add_argument("--volume-dir", default="")
    ap.add_argument("--step", type=float, default=0.0)
    ap.add_argument("--hold-after", type=int, default=-1)
    ap.add_argument("--hold-file", default="")
    ap.add_argument("--fail", action="store_true")
    ap.add_argument("--fail-start", action="store_true")
    args = ap.parse_args()
    if args.fail_start:
        print("fake runner: dying before any progress", file=sys.stderr)
        return 3
    progress_path, out = Path(args.progress_file), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    state: dict = {"started_at": utc_now()}

    def report(phase: str, **fields) -> None:
        state.update(phase=phase, updated_at=utc_now(), **fields)
        part = progress_path.with_name(progress_path.name + ".part")
        part.write_text(json.dumps(state), encoding="utf-8")
        os.replace(part, progress_path)

    report("starting", manifest_records=len(records))
    report("downloading", manifest_records=len(records), in_volume_before=0, planned=len(records),
           uploaded=0, uploaded_bytes=0, on_disk=0, failed=0)
    uploaded = size = 0
    for rec in records:
        if args.hold_file and uploaded == args.hold_after:
            while not Path(args.hold_file).exists():
                time.sleep(0.05)
        time.sleep(args.step)
        if args.fail:
            break
        if args.volume_dir:
            target = Path(args.volume_dir) / rec["conference"].lower() / str(rec["year"])
            target.mkdir(parents=True, exist_ok=True)
            body = f"%PDF-1.4\n% fake {rec['paper_id']}\n%%EOF\n".encode()
            (target / f"{sanitize(rec['paper_id'])}.pdf").write_bytes(body)
            size += len(body)
        uploaded += 1
        report("downloading", uploaded=uploaded, uploaded_bytes=size)
    report("draining", attempt_records=0)
    report("maintaining")
    ok = not args.fail
    if not ok:
        state["error"] = "fake runner was told to fail"
    (out / "summary.md").write_text(f"## fake\n\n**result: {'PASS' if ok else 'FAIL'}**\n", encoding="utf-8")
    report("done", ok=ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
