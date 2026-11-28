"""The cfscan job entry (actions/tier1/job.py) with real processes.

The runner is tests/fixtures/tier1_fake_runner.py: the real one needs an OpenList node on a 115 account and
the internet, so it is replaced by a script that takes the same arguments, writes the same progress file and
summary, and ends the same ways. Everything else is real: the launcher starts a process group under
``flock node.lock``, the status reads real files, cancel signals the real group, and the ssh-forced request
parsing runs in a real subprocess with SSH_ORIGINAL_COMMAND set.
"""
from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="cfscan is Linux: flock(1), /proc")

REPO = Path(__file__).resolve().parents[1]
JOB = REPO / "actions" / "tier1" / "job.py"
FAKE = REPO / "tests" / "fixtures" / "tier1_fake_runner.py"


def records(n: int) -> list[dict]:
    return [{"conference": "OSDI", "year": 2022, "paper_id": f"osdi22-{i}", "pdf_url": f"https://x/{i}.pdf"}
            for i in range(n)]


def job_cmd(root: Path, runner_args: str = "") -> list[str]:
    return [sys.executable, str(JOB), "--root", str(root), "--launcher", "direct",
            "--runner-cmd", f"{sys.executable} {FAKE} {runner_args}"]


def call(root: Path, sub: str, job: str, *, runner_args: str = "", stdin: bytes | str = b"", extra=()):
    data = stdin.encode() if isinstance(stdin, str) else stdin
    return subprocess.run([*job_cmd(root, runner_args), sub, job, *extra], input=data, capture_output=True,
                          timeout=60)


def status(root: Path, job: str) -> dict:
    done = call(root, "status", job)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def start(root: Path, job: str, recs: list[dict], runner_args: str = "") -> dict:
    done = call(root, "start", job, runner_args=runner_args, stdin=json.dumps(recs))
    assert done.returncode == 0, done.stderr.decode()
    return json.loads(done.stdout)


def wait_for(root: Path, job: str, predicate, what: str, timeout: float = 30.0) -> dict:
    end, last = time.monotonic() + timeout, None
    while time.monotonic() < end:
        last = status(root, job)
        if predicate(last):
            return last
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {what}; last status: {last}")


def group_members(pgid: int) -> list[int]:
    """Live (not zombie) processes of a process group, read from /proc."""
    live = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if fields[0] != "Z" and int(fields[2]) == pgid:
            live.append(int(entry.name))
    return live


@pytest.fixture()
def root(tmp_path):
    root = tmp_path / "tier1dl"
    root.mkdir()
    return root


@pytest.fixture(autouse=True)
def stop_leftovers(root):
    """A failed assertion must not leave a held fake runner behind."""
    yield
    for pid_file in (root / "jobs").glob("*/pid") if (root / "jobs").exists() else []:
        try:
            os.killpg(int(pid_file.read_text()), 9)
        except (OSError, ValueError):
            pass


# ------------------------------------------------------------------- lifecycle
def test_start_shows_running_progress_and_ends_done_with_the_verdict(root, tmp_path):
    hold = tmp_path / "hold"
    first = start(root, "t11", records(3), f"--hold-after 1 --hold-file {hold}")
    assert first["state"] in ("queued", "running") and first["job"] == "t11"

    running = wait_for(root, "t11", lambda s: (s["progress"] or {}).get("uploaded") == 1, "one paper uploaded")
    assert running["state"] == "running" and running["result"] is None
    assert running["progress"]["phase"] == "downloading" and running["progress"]["planned"] == 3
    assert (root / "jobs" / "t11" / "manifest.json").exists()

    hold.write_text("go")
    done = wait_for(root, "t11", lambda s: s["state"] == "done", "the job to end")
    assert done["result"] == "PASS" and done["exit_code"] == 0
    assert done["progress"]["phase"] == "done" and done["progress"]["ok"] is True
    assert done["progress"]["uploaded"] == 3 and done["detail"] is None
    assert not list((root / "jobs" / "t11").glob("progress.json.part"))


def test_a_second_start_while_running_attaches_instead_of_launching_again(root, tmp_path):
    hold = tmp_path / "hold"
    start(root, "t12", records(3), f"--hold-after 1 --hold-file {hold}")
    wait_for(root, "t12", lambda s: (s["progress"] or {}).get("uploaded") == 1, "one paper uploaded")
    pid = (root / "jobs" / "t12" / "pid").read_text()
    manifest = (root / "jobs" / "t12" / "manifest.json").read_text()

    again = call(root, "start", "t12", runner_args=f"--hold-after 1 --hold-file {hold}",
                 stdin=json.dumps(records(7)))
    assert again.returncode == 0, again.stderr
    attached = json.loads(again.stdout)

    assert attached["state"] == "running" and attached["progress"]["uploaded"] == 1  # not reset
    assert (root / "jobs" / "t12" / "pid").read_text() == pid
    assert (root / "jobs" / "t12" / "manifest.json").read_text() == manifest  # the new records were not taken
    assert len(group_members(int(pid))) >= 1
    hold.write_text("go")
    wait_for(root, "t12", lambda s: s["state"] == "done", "the job to end")


def test_a_job_waiting_for_the_node_lock_is_queued_and_runs_when_it_is_free(root):
    lock = open(root / "node.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        first = start(root, "t13", records(2))
        time.sleep(1.0)  # long enough for a runner that was not blocked to have written its progress
        waiting = status(root, "t13")
        assert first["state"] == "queued"
        assert waiting["state"] == "queued" and waiting["progress"] is None
        assert waiting["detail"] == "waiting for the cfscan node lock"
        assert not (root / "jobs" / "t13" / "progress.json").exists()
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    done = wait_for(root, "t13", lambda s: s["state"] == "done", "the job to run once the lock is free")
    assert done["result"] == "PASS"


def test_cancel_stops_the_whole_process_group_and_a_new_start_clears_the_mark(root, tmp_path):
    hold = tmp_path / "never"
    start(root, "t14", records(3), f"--hold-after 1 --hold-file {hold}")
    wait_for(root, "t14", lambda s: (s["progress"] or {}).get("uploaded") == 1, "one paper uploaded")
    pgid = int((root / "jobs" / "t14" / "pid").read_text())
    assert len(group_members(pgid)) >= 2  # the shell wrapper and the runner

    done = call(root, "cancel", "t14")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["state"] == "cancelled"
    end = time.monotonic() + 10
    while group_members(pgid) and time.monotonic() < end:
        time.sleep(0.1)
    assert group_members(pgid) == []
    assert status(root, "t14")["state"] == "cancelled"

    start(root, "t14", records(1))  # an earlier cancel does not follow the job into its next run
    assert wait_for(root, "t14", lambda s: s["state"] == "done", "the new run to end")["progress"]["planned"] == 1


def test_cancelling_a_job_that_never_existed_succeeds(root):
    done = call(root, "cancel", "t15")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["state"] == "absent"
    assert status(root, "t15")["state"] == "absent"


def test_a_failed_run_is_done_with_a_fail_verdict_and_its_error(root):
    start(root, "t16", records(2), "--fail")
    done = wait_for(root, "t16", lambda s: s["state"] == "done", "the job to end")
    assert done["result"] == "FAIL" and done["exit_code"] == 1
    assert done["progress"]["ok"] is False and "told to fail" in done["progress"]["error"]


def test_a_runner_that_dies_before_any_progress_is_failed_with_its_log(root):
    start(root, "t17", records(1), "--fail-start")
    failed = wait_for(root, "t17", lambda s: s["state"] == "failed", "the job to fail")
    assert failed["progress"] is None and failed["exit_code"] == 3
    assert any("dying before any progress" in line for line in failed["log_tail"]), failed["log_tail"]
    assert failed["detail"]


# --------------------------------------------------------------- the ssh request
def forced(command: str, *argv: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, SSH_ORIGINAL_COMMAND=command)
    return subprocess.run([sys.executable, str(JOB), *argv], input=b"", capture_output=True, env=env, timeout=30)


@pytest.mark.parametrize("command", [
    "start ../etc",                          # not a job name
    "start t1x",
    "start T1",
    "start t12345678901",                    # more than 10 digits
    "start t1 --root /tmp/x",
    "start t1 --launcher direct",
    "start t1 --runner-cmd /bin/sh",
    "stop t1",                               # unknown subcommand
    "start",                                 # no job
    "start t1 --deadline-seconds 59",        # below the range
    "start t1 --deadline-seconds 43201",     # above it
    "start t1 --deadline-seconds ten",
    "status t1 --deadline-seconds 100",      # only start takes it
    "start t1; id",
    "start t1 && id",
    "start t1 'unterminated",
])
def test_the_forced_command_refuses_what_it_does_not_allow(command):
    done = forced(command)
    assert done.returncode == 2, (done.stdout, done.stderr)
    assert done.stdout == b"" and b"refused" in done.stderr


def test_the_forced_command_takes_no_arguments_of_its_own():
    done = forced("status t1", "--root", "/tmp/x")
    assert done.returncode == 2 and done.stdout == b""


def test_a_job_name_outside_the_pattern_is_refused_on_the_command_line_too(root):
    done = call(root, "start", "t1x", stdin=json.dumps(records(1)))
    assert done.returncode == 2
    assert not (root / "jobs").exists()


def test_the_forced_command_accepts_the_three_subcommands_and_a_deadline():
    spec = importlib.util.spec_from_file_location("tier1_job_under_test", JOB)
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    assert job.parse_ssh_command("start t12 --deadline-seconds 3600") == ("start", "t12", 3600)
    assert job.parse_ssh_command("start t12") == ("start", "t12", None)
    assert job.parse_ssh_command("status t5") == ("status", "t5", None)
    assert job.parse_ssh_command("cancel t5") == ("cancel", "t5", None)
    assert job.parse_ssh_command("start t1 --deadline-seconds 60")[2] == 60
    assert job.parse_ssh_command("start t1 --deadline-seconds 43200")[2] == 43200


# ------------------------------------------------------------- the records on stdin
def _big() -> bytes:
    return b'[{"conference":"X","year":1,"paper_id":"p","pdf_url":"' + b"a" * (21 * 1024 * 1024) + b'"}]'


@pytest.mark.parametrize("payload", [
    json.dumps([{"conference": "OSDI", "year": 2022, "pdf_url": "u"}]),                     # no paper_id
    json.dumps([{"conference": "OSDI", "year": "2022", "paper_id": "p", "pdf_url": "u"}]),  # year not int
    json.dumps([{"conference": "OSDI", "year": True, "paper_id": "p", "pdf_url": "u"}]),    # bool is not a year
    json.dumps([{"conference": "", "year": 2022, "paper_id": "p", "pdf_url": "u"}]),        # empty string
    json.dumps([{"conference": "OSDI", "year": 2022, "paper_id": "p", "pdf_url": 7}]),      # not a string
    json.dumps([["OSDI", 2022]]),                                                           # not an object
    json.dumps({"conference": "OSDI"}),                                                     # not a list
    "[]",
    "not json at all",
    "",
])
def test_records_with_a_missing_field_are_refused_and_nothing_starts(root, payload):
    done = call(root, "start", "t18", stdin=payload)
    assert done.returncode == 2, done.stderr
    assert not (root / "jobs" / "t18" / "manifest.json").exists()
    assert not (root / "jobs" / "t18" / "pid").exists()
    assert status(root, "t18")["state"] == "absent"


def test_records_over_twenty_megabytes_are_refused(root):
    done = call(root, "start", "t19", stdin=_big())
    assert done.returncode == 2 and b"larger" in done.stderr
    assert status(root, "t19")["state"] == "absent"


def test_refused_records_leave_a_running_job_alone_only_because_it_is_running(root, tmp_path):
    """Bad records for a job that is idle are refused before its old files are touched."""
    start(root, "t20", records(1))
    wait_for(root, "t20", lambda s: s["state"] == "done", "the job to end")
    before = (root / "jobs" / "t20" / "progress.json").read_text()
    done = call(root, "start", "t20", stdin="[]")
    assert done.returncode == 2
    assert (root / "jobs" / "t20" / "progress.json").read_text() == before


# --------------------------------------------------------- the systemd launcher
def _load_job_module():
    spec = importlib.util.spec_from_file_location("tier1_job_builder", JOB)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_systemd_command_runs_the_runner_under_the_node_lock_with_the_refill_arguments(tmp_path):
    job = _load_job_module()
    root = tmp_path / "tier1dl"
    root.mkdir()
    (root / "refill.args").write_text("--binary /opt/ol --work-root '/data/work dir' --single-downloader\n")
    unit = job.Job(root, "t42", "systemd", [])
    command = unit.systemd_command(unit.runner_args(7200))

    assert command[:3] == ["systemd-run", "--unit=tier1dl-job-t42", "--collect"]
    for prop in ("MemoryMax=450M", "MemorySwapMax=700M", f"WorkingDirectory={root}/repo",
                 f"EnvironmentFile={root}/secrets.env",
                 f"StandardOutput=append:{root}/jobs/t42/run.log", f"StandardError=append:{root}/jobs/t42/run.log"):
        assert command[command.index(prop) - 1] == "-p", prop
    tail = command[command.index("/usr/bin/flock"):]
    assert tail[:5] == ["/usr/bin/flock", f"{root}/node.lock", f"{root}/venv/bin/python", "actions/tier1/run.py",
                        "--binary"]
    assert "/data/work dir" in tail and "--single-downloader" in tail
    for flag, value in (("--manifest", f"{root}/jobs/t42/manifest.json"), ("--out", f"{root}/jobs/t42/out"),
                        ("--deadline-seconds", "7200"), ("--progress-file", f"{root}/jobs/t42/progress.json")):
        assert tail[tail.index(flag) + 1] == value, flag


def test_without_the_refill_argument_file_a_default_run_starts_nothing(root):
    done = subprocess.run([sys.executable, str(JOB), "--root", str(root), "--launcher", "direct", "start", "t43"],
                          input=json.dumps(records(1)).encode(), capture_output=True, timeout=30)
    assert done.returncode == 1 and b"refill.args" in done.stderr
    assert not (root / "jobs" / "t43" / "manifest.json").exists()
