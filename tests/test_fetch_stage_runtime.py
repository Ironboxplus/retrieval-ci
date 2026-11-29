"""The fetch stage: a conference slice's missing PDFs are downloaded on cfscan into the 115 volume.

Real parts: the OpenList node serving the volume (the fixtures of test_volume_receive_runtime), the real
VolumeReader, the real job entry (actions/tier1/job.py, direct launcher, real processes under flock), the real
orchestrator and TaskStore on SQLite. The one stand-in is the cfscan downloader itself
(tests/fixtures/tier1_fake_runner.py): it speaks run.py's protocol (progress file, summary) and "uploads" by
writing the PDF into the directory the node serves as the volume.
"""
from __future__ import annotations

import dataclasses
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from app.services.pipeline import orchestrator as orch
from app.services.pipeline import stages as st
from app.services.pipeline.orchestrator import PipelineOrchestrator
from core.db.models import TaskEvent
from tests.test_volume_receive_runtime import (  # noqa: F401 - fixtures and helpers shared with the volume tests
    PDF, VOLUME, make_ctx, node, paper, reader, reader_env, run_stage, store, volume,
)

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="cfscan is Linux: flock(1), /proc")

REPO = Path(__file__).resolve().parents[1]
JOB = REPO / "actions" / "tier1" / "job.py"
FAKE = REPO / "tests" / "fixtures" / "tier1_fake_runner.py"
FAST = {"fetch_poll_seconds": 0.2, "fetch_event_seconds": 0}


@pytest.fixture()
def cfscan_root(tmp_path):
    root = tmp_path / "cfscan-root"
    root.mkdir()
    return root


@pytest.fixture(autouse=True)
def leave_nothing_running(cfscan_root):
    yield
    orch._shutdown.clear()
    for pid_file in list((cfscan_root / "jobs").glob("*/pid")) if (cfscan_root / "jobs").exists() else []:
        try:
            os.killpg(int(pid_file.read_text()), 9)
        except (OSError, ValueError):
            pass


def use_cfscan(monkeypatch, root: Path, volume_dir: Path, runner_args: str = "") -> None:
    """CFSCAN_JOB_COMMAND = the real job entry, launching the protocol stand-in that fills ``volume_dir``."""
    runner = shlex.join([sys.executable, str(FAKE), "--volume-dir", str(volume_dir), *shlex.split(runner_args)])
    monkeypatch.setenv(st.CFSCAN_JOB_COMMAND_ENV, shlex.join(
        [sys.executable, str(JOB), "--root", str(root), "--launcher", "direct", "--runner-cmd", runner]))


def job_status(root: Path, ctx) -> dict:
    done = subprocess.run([sys.executable, str(JOB), "--root", str(root), "--launcher", "direct", "status",
                           st.fetch_job_name(ctx)], capture_output=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def sent_manifest(root: Path, ctx) -> set[str]:
    path = root / "jobs" / st.fetch_job_name(ctx) / "manifest.json"
    return {r["paper_id"] for r in json.loads(path.read_text(encoding="utf-8"))}


def put_volume_record(volume_dir: Path, kind: str, n: int, body: dict) -> None:
    directory = volume_dir / kind / "vldb" / "2022"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{paper(n)}.json").write_text(json.dumps(body), encoding="utf-8")


def wait_until(predicate, what: str, timeout: float = 40.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = predicate()
        if value:
            return value
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {what}")


class InThread:
    """An orchestrator over the given stages, driven in a thread the way the pipeline runner drives it."""

    def __init__(self, specs, ctx, store):
        self.outcome: list[str] = []
        self.orchestrator = PipelineOrchestrator(ctx.task_id, specs, ctx, store, abort=ctx.abort)
        self.thread = threading.Thread(target=lambda: self.outcome.append(self.orchestrator.run()), daemon=True)
        self.thread.start()

    def join(self, timeout: float = 60.0) -> str:
        self.thread.join(timeout)
        assert not self.thread.is_alive(), "the pipeline did not end"
        return self.outcome[0]


def fast_spec(ctx, reader):
    return dataclasses.replace(st.make_fetch_stage(ctx, reader=reader), poll_interval_s=0.2)


def subtask(store, ctx):
    return store.get_subtask(ctx.task_id, "fetch")


# ------------------------------------------------------------------------ nothing to fetch
def test_a_slice_the_volume_already_holds_never_calls_cfscan(node, volume, reader, store, tmp_path, monkeypatch):
    monkeypatch.setenv(st.CFSCAN_JOB_COMMAND_ENV, "/nonexistent/cfscan-job-command-that-must-not-run")
    ctx = make_ctx(tmp_path, store, **FAST)  # papers 1 and 2: both are in the volume
    spec = st.make_fetch_stage(ctx, reader=reader)
    assert spec.key == "fetch" and spec.resource_key == "cfscan" and spec.skip_when_satisfied is False
    assert spec.title == "Fetch VLDB 2022 PDFs on cfscan into the volume" and spec.poll_interval_s == 15

    lines = run_stage(spec, ctx)

    assert any("nothing to fetch: 2/2 in the volume, 0 tried earlier and still missing" in line for line in lines), lines
    assert spec.gate(ctx).ok
    assert spec.probe(ctx).total == 0  # no remote job: progress unknown, not "complete"


def test_missing_papers_cfscan_already_tried_are_not_sent_again(node, volume, reader, store, tmp_path,
                                                                 cfscan_root, monkeypatch):
    put_volume_record(volume, "attempts", 3, {"paper_id": paper(3), "attempts": [{"at": "t", "error": "403"}]})
    put_volume_record(volume, "rejected_identity", 4, {"paper_id": paper(4), "rejections": [{"why": "title"}]})
    use_cfscan(monkeypatch, cfscan_root, volume)
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 3, 4, 5), **FAST)  # 3 tried, 4 refused, 5 never tried

    lines = run_stage(st.make_fetch_stage(ctx, reader=reader), ctx)

    assert sent_manifest(cfscan_root, ctx) == {paper(5)}
    assert any("asking cfscan to fetch 1 of 5 PDFs (2 already in the volume" in line for line in lines), lines


def test_fetch_retry_tried_sends_the_tried_ones_too(node, volume, reader, store, tmp_path, cfscan_root, monkeypatch):
    put_volume_record(volume, "attempts", 3, {"paper_id": paper(3), "attempts": [{"at": "t", "error": "403"}]})
    put_volume_record(volume, "rejected_identity", 4, {"paper_id": paper(4), "rejections": [{"why": "title"}]})
    use_cfscan(monkeypatch, cfscan_root, volume)
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 3, 4, 5), fetch_retry_tried=True, **FAST)

    run_stage(st.make_fetch_stage(ctx, reader=reader), ctx)

    assert sent_manifest(cfscan_root, ctx) == {paper(3), paper(4), paper(5)}


def put_host_pdf(ctx, n: int) -> None:
    """A PDF downloaded on this host before downloads moved to cfscan: in pdf_dir, never in the volume."""
    ctx.pdf_dir.mkdir(parents=True, exist_ok=True)
    (ctx.pdf_dir / f"{paper(n)}.pdf").write_bytes(PDF)


def test_papers_already_on_this_host_are_not_sent_to_cfscan(node, volume, reader, store, tmp_path,
                                                            cfscan_root, monkeypatch):
    """2026-11-29: IEEE S&P 2026 had 88 PDFs on .88 and 4 in the volume; the stage asked cfscan for 96."""
    use_cfscan(monkeypatch, cfscan_root, volume)
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 5, 6), **FAST)  # 1, 2 in the volume; 5 here; 6 nowhere
    put_host_pdf(ctx, 5)

    lines = run_stage(st.make_fetch_stage(ctx, reader=reader), ctx)

    assert sent_manifest(cfscan_root, ctx) == {paper(6)}
    assert any("asking cfscan to fetch 1 of 4 PDFs (2 already in the volume, 1 already on this host" in line
               for line in lines), lines


def test_a_slice_held_partly_here_and_partly_in_the_volume_never_calls_cfscan(node, volume, reader, store, tmp_path,
                                                                             monkeypatch):
    monkeypatch.setenv(st.CFSCAN_JOB_COMMAND_ENV, "/nonexistent/cfscan-job-command-that-must-not-run")
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 5), **FAST)
    put_host_pdf(ctx, 5)

    lines = run_stage(st.make_fetch_stage(ctx, reader=reader), ctx)

    assert any("nothing to fetch: 2/3 in the volume" in line and "1 already on this host" in line
               for line in lines), lines


def test_only_tried_papers_missing_ends_the_stage_without_a_job(node, volume, reader, store, tmp_path, monkeypatch):
    monkeypatch.setenv(st.CFSCAN_JOB_COMMAND_ENV, "/nonexistent/cfscan-job-command-that-must-not-run")
    put_volume_record(volume, "attempts", 3, {"paper_id": paper(3), "attempts": [{"at": "t", "error": "403"}]})
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 3), **FAST)

    lines = run_stage(st.make_fetch_stage(ctx, reader=reader), ctx)

    assert any("2/3 in the volume, 1 tried earlier and still missing (refill list)" in line for line in lines), lines


# ----------------------------------------------------------------------- a running job
def test_the_subtask_follows_the_cfscan_jobs_progress_to_completion(node, volume, reader, store, tmp_path,
                                                                    cfscan_root, monkeypatch):
    hold = tmp_path / "hold"
    use_cfscan(monkeypatch, cfscan_root, volume, f"--hold-after 1 --hold-file {hold}")
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 3, 4, 5), **FAST)  # 3, 4 and 5 are missing
    running = InThread([fast_spec(ctx, reader)], ctx, store)

    wait_until(lambda: (subtask(store, ctx) or {}).get("progress") == 1 and subtask(store, ctx)["total"] == 3,
               "the stage to show 1 of 3")
    assert subtask(store, ctx)["status"] == "running"
    assert job_status(cfscan_root, ctx)["progress"]["uploaded"] == 1  # the page shows what cfscan reports
    hold.write_text("go")

    assert running.join() == "completed"
    done = subtask(store, ctx)
    assert (done["status"], done["progress"], done["total"]) == ("completed", 3, 3)
    assert store.get_task(ctx.task_id)["status"] == "completed"
    with store._sf() as session:
        messages = [e.message for e in session.query(TaskEvent).filter_by(task_id=ctx.task_id, stage="fetch")]
    assert any("cfscan: downloading - uploaded 1/3" in m for m in messages), messages


def test_a_failed_job_fails_the_stage_with_the_error_and_the_gate_stays_shut(node, volume, reader, store, tmp_path,
                                                                             cfscan_root, monkeypatch):
    use_cfscan(monkeypatch, cfscan_root, volume, "--fail")
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 3), **FAST)
    spec = st.make_fetch_stage(ctx, reader=reader)

    with pytest.raises(RuntimeError, match=r"cfscan job t\d+ done: fake runner was told to fail"):
        run_stage(spec, ctx)
    assert not spec.gate(ctx).ok


def test_cancelling_the_task_cancels_the_job_on_cfscan(node, volume, reader, store, tmp_path, cfscan_root,
                                                       monkeypatch):
    use_cfscan(monkeypatch, cfscan_root, volume, f"--hold-after 1 --hold-file {tmp_path / 'never'}")
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 3, 4), **FAST)
    running = InThread([fast_spec(ctx, reader)], ctx, store)
    wait_until(lambda: (subtask(store, ctx) or {}).get("progress") == 1, "the stage to show progress")
    pgid = int((cfscan_root / "jobs" / st.fetch_job_name(ctx) / "pid").read_text())

    ctx.abort.set()  # what PipelineRunner.cancel does

    assert running.join() == "cancelled"
    assert job_status(cfscan_root, ctx)["state"] == "cancelled"
    wait_until(lambda: not [p for p in Path("/proc").iterdir() if p.name.isdigit() and _in_group(p, pgid)],
               "the job's processes to end")
    assert store.get_task(ctx.task_id)["status"] == "cancelled"


def _in_group(proc: Path, pgid: int) -> bool:
    try:
        fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return False
    return fields[0] != "Z" and int(fields[2]) == pgid


def test_a_backend_shutdown_leaves_the_job_and_the_next_run_attaches_to_it(node, volume, reader, store, tmp_path,
                                                                           cfscan_root, monkeypatch):
    hold = tmp_path / "hold"
    use_cfscan(monkeypatch, cfscan_root, volume, f"--hold-after 1 --hold-file {hold}")
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 3, 4), **FAST)
    pid_file = cfscan_root / "jobs" / st.fetch_job_name(ctx) / "pid"
    first = InThread([fast_spec(ctx, reader)], ctx, store)
    wait_until(lambda: (subtask(store, ctx) or {}).get("progress") == 1, "the stage to show progress")
    pid = pid_file.read_text()
    first_state = st._fetch_state(ctx.task_id)

    orch.request_shutdown()
    assert first.join() == "interrupted"
    status = job_status(cfscan_root, ctx)
    assert status["state"] == "running" and status["progress"]["uploaded"] == 1  # not cancelled
    assert store.get_task(ctx.task_id)["status"] == "running"  # resumes at the next start
    orch._shutdown.clear()

    again = dataclasses.replace(ctx, abort=threading.Event())  # the resumed run: same task, new abort Event
    second = InThread([fast_spec(again, reader)], again, store)
    wait_until(lambda: st._fetch_state(ctx.task_id) is not first_state and st._fetch_state(ctx.task_id).status,
               "the resumed stage to hear from the job again")
    assert st._fetch_state(ctx.task_id).status["state"] == "running"
    assert pid_file.read_text() == pid  # attached, not started again
    hold.write_text("go")

    assert second.join() == "completed"
    assert subtask(store, ctx)["status"] == "completed"
    assert job_status(cfscan_root, ctx)["result"] == "PASS"


# --------------------------------------------------------------------------- reaching cfscan
def test_five_unreachable_calls_in_a_row_fail_the_stage(node, volume, reader, store, tmp_path, monkeypatch):
    monkeypatch.setenv(st.CFSCAN_JOB_COMMAND_ENV, shlex.join([sys.executable, "-c", "import sys; sys.exit(255)"]))
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 3), **FAST)
    lines: list[tuple[str, str]] = []

    with pytest.raises(RuntimeError, match="cfscan unreachable 5 times in a row"):
        st.make_fetch_stage(ctx, reader=reader).run(ctx, lambda m, level="info": lines.append((level, m)))

    assert [level for level, _ in lines].count("warning") == 4  # each single failure is a warning


def test_a_few_unreachable_calls_are_survived(node, volume, reader, store, tmp_path, cfscan_root, monkeypatch):
    counter = tmp_path / "calls"
    flaky = tmp_path / "flaky_ssh.py"
    flaky.write_text(
        "import os, subprocess, sys\n"
        f"counter = {str(counter)!r}\n"
        "n = int(open(counter).read()) + 1 if os.path.exists(counter) else 1\n"
        "open(counter, 'w').write(str(n))\n"
        "if n <= 3:\n"
        "    sys.exit(255)\n"
        f"sys.exit(subprocess.run([{sys.executable!r}, {str(JOB)!r}, '--root', {str(cfscan_root)!r}, "
        f"'--launcher', 'direct', '--runner-cmd', {shlex.join([sys.executable, str(FAKE), '--volume-dir', str(volume)])!r}, "
        "*sys.argv[1:]]).returncode)\n", encoding="utf-8")
    monkeypatch.setenv(st.CFSCAN_JOB_COMMAND_ENV, shlex.join([sys.executable, str(flaky)]))
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 3), **FAST)
    spec = st.make_fetch_stage(ctx, reader=reader)

    run_stage(spec, ctx)

    assert spec.gate(ctx).ok and int(counter.read_text()) > 3


def test_without_the_job_command_a_slice_that_needs_cfscan_fails_and_says_what_to_set(
        node, volume, reader, store, tmp_path, monkeypatch):
    monkeypatch.delenv(st.CFSCAN_JOB_COMMAND_ENV, raising=False)
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 3), **FAST)
    with pytest.raises(RuntimeError, match="CFSCAN_JOB_COMMAND is not set"):
        run_stage(st.make_fetch_stage(ctx, reader=reader), ctx)


# ------------------------------------------------------------------- fetch, then download
def test_what_cfscan_put_in_the_volume_is_copied_to_this_host_and_passes_the_download_gate(
        node, volume, reader, reader_env, store, tmp_path, cfscan_root, monkeypatch):
    for key, value in reader_env.items():
        monkeypatch.setenv(key, value)
    use_cfscan(monkeypatch, cfscan_root, volume)
    ctx = make_ctx(tmp_path, store, papers=(1, 2, 3, 4), **FAST)  # 3 and 4 only exist after the fetch
    fetch, download = fast_spec(ctx, reader), st.make_download_stage(ctx)
    assert not (ctx.pdf_dir / f"{paper(3)}.pdf").exists()

    assert InThread([fetch], ctx, store).join() == "completed"
    # The "upload" went behind the node's back (the stand-in writes the directory it serves), so the node's
    # directory cache is refreshed the way a real write through the volume would refresh its index.
    node.api("POST", "/api/fs/list", {"path": f"{VOLUME}/vldb/2022", "page": 1, "per_page": 0, "refresh": True})
    run_stage(download, ctx)

    for n in (1, 2, 3, 4):
        assert (ctx.pdf_dir / f"{paper(n)}.pdf").is_file(), n
    assert (ctx.pdf_dir / f"{paper(3)}.pdf").read_bytes().startswith(b"%PDF-1.4")
    assert download.gate(ctx).ok
    assert st.download_probe(ctx).done >= 4
