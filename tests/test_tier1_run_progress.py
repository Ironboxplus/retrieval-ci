"""The progress file of actions/tier1/run.py: written whole, replaced atomically, ending in "done"."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "actions" / "tier1" / "run.py"


@pytest.fixture(scope="module")
def run_module():
    spec = importlib.util.spec_from_file_location("tier1_run_under_test", RUN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_write_progress_writes_the_whole_document_and_leaves_no_part_file(run_module, tmp_path):
    path = tmp_path / "progress.json"
    doc = {"phase": "downloading", "planned": 346, "uploaded": 120, "error": "ünïcode ok"}
    run_module.write_progress(path, doc)
    assert json.loads(path.read_text(encoding="utf-8")) == doc
    assert not list(tmp_path.glob("*.part"))

    run_module.write_progress(path, {**doc, "uploaded": 121})  # replaces, never appends
    assert json.loads(path.read_text(encoding="utf-8"))["uploaded"] == 121
    assert sorted(p.name for p in tmp_path.iterdir()) == ["progress.json"]


def test_without_a_path_nothing_is_written(run_module, tmp_path):
    run_module.write_progress(None, {"phase": "starting"})
    assert list(tmp_path.iterdir()) == []


def test_a_reader_never_sees_half_a_document_while_it_is_replaced(run_module, tmp_path):
    path = tmp_path / "progress.json"
    run_module.write_progress(path, {"phase": "starting", "pad": ""})
    stop = threading.Event()
    seen: list[str] = []
    bad: list[str] = []

    def reader() -> None:
        while not stop.is_set():
            try:
                text = path.read_text(encoding="utf-8")
            except FileNotFoundError:
                bad.append("the file was missing during a replacement")
                continue
            try:
                seen.append(json.loads(text)["phase"])
            except ValueError:
                bad.append(text[:60])

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        for i in range(1500):  # a few hundred KB each: a non-atomic write would show a torn file
            run_module.write_progress(path, {"phase": f"p{i}", "pad": "x" * 200_000})
    finally:
        stop.set()
        thread.join()
    assert bad == [] and len(seen) > 0


def test_a_run_that_fails_early_still_ends_with_done_not_ok_and_a_redacted_error(tmp_path):
    secret = "s3cretpw"
    binary = tmp_path / f"{secret}-no-such-binary"  # the error text names it: the progress file must not
    manifest = tmp_path / "manifest.json"
    manifest.write_text("[]", encoding="utf-8")
    progress, out = tmp_path / "progress.json", tmp_path / "out"
    done = subprocess.run(
        [sys.executable, str(RUN), "--binary", str(binary), "--work-root", str(tmp_path / "work"),
         "--out", str(out), "--manifest", str(manifest), "--progress-file", str(progress)],
        capture_output=True, text=True, timeout=120, cwd=REPO,
        env=dict(os.environ, OPENLIST_ADMIN_PASSWORD=secret))
    assert done.returncode == 1, (done.stdout, done.stderr)
    doc = json.loads(progress.read_text(encoding="utf-8"))
    assert doc["phase"] == "done" and doc["ok"] is False
    assert doc["started_at"] and doc["updated_at"]
    assert "no-such-binary" in doc["error"] and secret not in doc["error"] and "***" in doc["error"]
    assert "**result: FAIL**" in (out / "summary.md").read_text(encoding="utf-8")
    assert not list(tmp_path.glob("*.part"))
