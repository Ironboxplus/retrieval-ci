#!/usr/bin/env python3
"""Start, watch and cancel one tier1-to-115 job on the downloading host (cfscan).

The .88 backend reaches this through an ssh key whose ``authorized_keys`` entry forces this script
(``command="... job.py"``): the key opens no shell, the client's wanted command arrives in
SSH_ORIGINAL_COMMAND and only ``start|status|cancel <job>`` (and ``start``'s ``--deadline-seconds N``) is
honoured. Run by hand, the same words are the arguments, plus the options that place the job
(``--root``, ``--launcher``, ``--runner-cmd``), which the forced path refuses.

    job.py [--root R] [--launcher systemd|direct] [--runner-cmd CMD] <start|status|cancel> <job>

A job is ``R/jobs/<job>/``: manifest.json (the records to fetch, read from stdin by ``start``),
progress.json (written by actions/tier1/run.py --progress-file), out/ (its summary), run.log. ``start`` on
a job that is running changes nothing and prints its status, which is how a restarted backend re-attaches.
Every command prints one JSON line (the job's status) and exits 0, or says why on stderr and exits non-zero
(2: the request itself is refused).
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_ROOT = "/root/tier1dl"
JOB_RE = re.compile(r"^t\d{1,10}$")
MAX_MANIFEST_BYTES = 20 * 1024 * 1024
DEADLINE_RANGE = (60, 43200)
DEFAULT_DEADLINE = 14400
SUBCOMMANDS = ("start", "status", "cancel")
RESULT_RE = re.compile(r"\*\*result: (PASS|FAIL)\*\*")
LOG_TAIL_LINES = 5
LOG_TAIL_CHARS = 300
QUEUED_DETAIL = "waiting for the cfscan node lock"
# The arguments the daily refill unit gives run.py besides the ones that place the job (--manifest, --out,
# --deadline-seconds, --progress-file): binary, work root, cluster and sizing flags. One shell-quoted line in
# this file under the root, so a job runs with exactly what the unit runs with.
RUNNER_ARGS_FILE = "refill.args"
UNIT_PREFIX = "tier1dl-job-"
TERMINATE_WAIT_S = 10.0


class Refused(Exception):
    """The request is not honoured (exit 2)."""


# ------------------------------------------------------------------- the request
def check_job(job: str) -> str:
    if not JOB_RE.match(job or ""):
        raise Refused(f"job must look like t<task number>, got {job!r}")
    return job


def check_deadline(value: str) -> int:
    try:
        seconds = int(value)
    except (TypeError, ValueError):
        raise Refused(f"--deadline-seconds must be an integer, got {value!r}") from None
    if not DEADLINE_RANGE[0] <= seconds <= DEADLINE_RANGE[1]:
        raise Refused(f"--deadline-seconds must be within {DEADLINE_RANGE[0]}..{DEADLINE_RANGE[1]}, got {seconds}")
    return seconds


def parse_ssh_command(text: str) -> tuple[str, str, int | None]:
    """What a forced-command client asked for: (subcommand, job, deadline or None). Nothing else passes."""
    try:
        words = shlex.split(text)
    except ValueError as exc:
        raise Refused(f"cannot parse the command: {exc}") from None
    if len(words) < 2 or words[0] not in SUBCOMMANDS:
        raise Refused("allowed: start|status|cancel <job>  (start also takes --deadline-seconds N)")
    sub, job, rest = words[0], check_job(words[1]), words[2:]
    deadline = None
    if rest:
        if sub != "start" or len(rest) != 2 or rest[0] != "--deadline-seconds":
            raise Refused(f"unexpected arguments for {sub}: {' '.join(rest)}")
        deadline = check_deadline(rest[1])
    return sub, job, deadline


def parse_records(raw: bytes) -> list[dict]:
    """The manifest ``start`` was given on stdin, or Refused. Nothing is touched before this passes."""
    if len(raw) > MAX_MANIFEST_BYTES:
        raise Refused(f"the records are larger than {MAX_MANIFEST_BYTES} bytes")
    try:
        records = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise Refused(f"the records are not JSON: {exc}") from None
    if not isinstance(records, list) or not records:
        raise Refused("the records must be a non-empty JSON list")
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise Refused(f"record {i} is not an object")
        for key in ("conference", "paper_id", "pdf_url"):
            if not isinstance(rec.get(key), str) or not rec[key]:
                raise Refused(f"record {i} has no {key}")
        if not isinstance(rec.get("year"), int) or isinstance(rec.get("year"), bool):
            raise Refused(f"record {i} has no integer year")
    return records


# ----------------------------------------------------------------------- the job
class Job:
    def __init__(self, root: Path, name: str, launcher: str, runner_cmd: list[str]):
        self.root, self.name, self.launcher, self.runner_cmd = root, name, launcher, runner_cmd
        self.dir = root / "jobs" / name
        self.manifest = self.dir / "manifest.json"
        self.progress = self.dir / "progress.json"
        self.out = self.dir / "out"
        self.log = self.dir / "run.log"
        self.pid_file = self.dir / "pid"
        self.exit_file = self.dir / "exit_code"
        self.cancelled = self.dir / "cancelled"
        self.unit = UNIT_PREFIX + name

    # ---- process
    def running(self) -> bool:
        if self.launcher == "systemd":
            state = subprocess.run(["systemctl", "is-active", self.unit], capture_output=True, text=True).stdout.strip()
            return state in ("active", "activating", "deactivating")
        pid = self._pid()
        if pid is None or self.exit_file.exists():
            return False
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
            return True
        return stat.rsplit(")", 1)[1].split()[0] != "Z"  # a zombie has ended

    def _pid(self) -> int | None:
        try:
            return int(self.pid_file.read_text().strip())
        except (OSError, ValueError):
            return None

    # ---- status
    def read_progress(self) -> dict | None:
        try:
            doc = json.loads(self.progress.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return doc if isinstance(doc, dict) else None

    def read_result(self) -> str | None:
        try:
            found = RESULT_RE.findall((self.out / "summary.md").read_text(encoding="utf-8", errors="replace"))
        except OSError:
            return None
        return found[-1] if found else None

    def read_exit_code(self) -> int | None:
        try:
            return int(self.exit_file.read_text().strip())
        except (OSError, ValueError):
            return None

    def log_tail(self) -> list[str]:
        try:
            with open(self.log, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - 16384))
                lines = fh.read().decode("utf-8", errors="replace").splitlines()
        except OSError:
            return []
        return [line[:LOG_TAIL_CHARS] for line in lines[-LOG_TAIL_LINES:]]

    def status(self) -> dict:
        progress, detail = self.read_progress(), None
        if not self.manifest.exists():
            state = "absent"
        elif self.running():
            state = "running" if progress is not None else "queued"
            detail = QUEUED_DETAIL if state == "queued" else None
        elif self.cancelled.exists():
            state = "cancelled"
        elif progress is not None and progress.get("phase") == "done":
            state = "done"
        else:
            state = "failed"
            detail = "the runner ended without reaching its last phase"
        return {"job": self.name, "state": state, "progress": progress, "result": self.read_result(),
                "exit_code": self.read_exit_code(), "log_tail": self.log_tail(), "detail": detail}

    # ---- start
    def runner_args(self, deadline: int) -> list[str]:
        place = ["--manifest", str(self.manifest), "--out", str(self.out),
                 "--deadline-seconds", str(deadline), "--progress-file", str(self.progress)]
        if self.runner_cmd:
            return place
        try:
            fixed = shlex.split((self.root / RUNNER_ARGS_FILE).read_text(encoding="utf-8"))
        except OSError as exc:
            raise RuntimeError(f"{self.root / RUNNER_ARGS_FILE} cannot be read (the runner arguments of the refill "
                               f"unit): {exc}") from None
        return fixed + place

    def systemd_command(self, runner_args: list[str]) -> list[str]:
        r = str(self.root)
        return [
            "systemd-run", f"--unit={self.unit}", "--collect",
            "-p", "MemoryMax=450M", "-p", "MemorySwapMax=700M",
            "-p", f"WorkingDirectory={r}/repo", "-p", f"EnvironmentFile={r}/secrets.env",
            "-p", f"StandardOutput=append:{self.log}", "-p", f"StandardError=append:{self.log}",
            "/usr/bin/flock", f"{r}/node.lock", f"{r}/venv/bin/python", "actions/tier1/run.py",
            *runner_args,
        ]

    def start(self, records: list[dict], deadline: int) -> None:
        r = str(self.root)
        runner_args = self.runner_args(deadline)  # before anything is cleared: a missing argument file starts nothing
        self.dir.mkdir(parents=True, exist_ok=True)
        for stale in (self.progress, self.progress.with_name("progress.json.part"), self.pid_file,
                      self.exit_file, self.cancelled):
            stale.unlink(missing_ok=True)
        shutil.rmtree(self.out, ignore_errors=True)
        self.out.mkdir()
        self.log.write_bytes(b"")
        self.manifest.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        if self.launcher == "systemd":
            subprocess.run(["systemctl", "reset-failed", self.unit], capture_output=True)
            done = subprocess.run(self.systemd_command(runner_args), capture_output=True, text=True)
            if done.returncode != 0:
                raise RuntimeError(f"systemd-run failed ({done.returncode}): {done.stderr.strip()[-300:]}")
            return
        if self.runner_cmd:
            argv, cwd = self.runner_cmd + runner_args, self.dir
        else:
            argv = [f"{r}/venv/bin/python", "actions/tier1/run.py", *runner_args]
            cwd = self.root / "repo"
        # The shell waits for the lock, runs the runner and leaves its exit code: the group leader is the job.
        wrapper = 'lock=$1; code=$2; shift 2; flock "$lock" "$@"; echo $? > "$code"'
        log = open(self.log, "ab")
        proc = subprocess.Popen(
            ["/bin/sh", "-c", wrapper, "sh", f"{r}/node.lock", str(self.exit_file), *argv],
            cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        log.close()
        self.pid_file.write_text(str(proc.pid))

    # ---- cancel
    def cancel(self) -> None:
        if not self.dir.exists():
            return
        if self.launcher == "systemd":
            subprocess.run(["systemctl", "stop", self.unit], capture_output=True)
        else:
            pid = self._pid()
            if pid is not None and self.running():
                self._signal_group(pid, signal.SIGTERM)
                end = time.monotonic() + TERMINATE_WAIT_S
                while self.running() and time.monotonic() < end:
                    time.sleep(0.1)
                if self.running():
                    self._signal_group(pid, signal.SIGKILL)
        self.cancelled.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    @staticmethod
    def _signal_group(pid: int, sig: int) -> None:
        try:
            os.killpg(pid, sig)
        except OSError as exc:
            if exc.errno != errno.ESRCH:
                raise


# ------------------------------------------------------------------------- main
def run(root: Path, launcher: str, runner_cmd: list[str], sub: str, name: str, deadline: int | None) -> dict:
    job = Job(root, name, launcher, runner_cmd)
    if sub == "start":
        (root / "jobs").mkdir(parents=True, exist_ok=True)
        # Two starts of one job must not both launch.
        with open(root / "jobs" / f"{name}.start.lock", "w") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            if not job.running():
                records = parse_records(sys.stdin.buffer.read(MAX_MANIFEST_BYTES + 1))
                job.start(records, deadline or DEFAULT_DEADLINE)
    elif sub == "cancel":
        job.cancel()
    return job.status()


def main(argv: list[str]) -> int:
    forced = os.environ.get("SSH_ORIGINAL_COMMAND")
    try:
        if forced is not None:
            if argv:  # the forced command line carries nothing; the client's words are the request
                raise Refused("arguments are not accepted on the forced command")
            sub, name, deadline = parse_ssh_command(forced)
            root, launcher, runner_cmd = Path(DEFAULT_ROOT), "systemd", []
        else:
            ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
            ap.add_argument("--root", default=DEFAULT_ROOT)
            ap.add_argument("--launcher", choices=["systemd", "direct"], default="systemd")
            ap.add_argument("--runner-cmd", default="", help="direct launcher: the runner command (default run.py)")
            ap.add_argument("sub", choices=SUBCOMMANDS)
            ap.add_argument("job")
            ap.add_argument("--deadline-seconds", default=None)
            args = ap.parse_args(argv)
            name = check_job(args.job)
            deadline = check_deadline(args.deadline_seconds) if args.deadline_seconds is not None else None
            if deadline is not None and args.sub != "start":
                raise Refused("--deadline-seconds belongs to start")
            sub, root, launcher = args.sub, Path(args.root), args.launcher
            runner_cmd = shlex.split(args.runner_cmd)
        print(json.dumps(run(root, launcher, runner_cmd, sub, name, deadline), ensure_ascii=False))
        return 0
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    except (OSError, RuntimeError) as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
