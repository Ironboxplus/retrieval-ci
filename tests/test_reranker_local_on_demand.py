"""On-demand local reranking service (PLAN-2026-11-30-rerank-local-on-demand.md).

The "systemd unit" is a real child process: ``start_cmd`` runs a helper script that spawns a detached
HTTP server (``/v1/models`` + ``/rerank``) after a delay and returns, ``stop_cmd`` kills that process
tree. The hosted reranker is the real threaded ``FakeRerankServer`` of the online-first tests. The
client under test is the real ``VllmReranker`` / ``LocalServiceLauncher`` over real httpx and real
``subprocess``; nothing is mocked. Every wait is bounded and every child is killed in teardown.
"""
from __future__ import annotations

import socket
import sys
import textwrap
import threading
import time
from pathlib import Path

import psutil
import pytest

import core.retrieval.reranker as reranker_module
from core.retrieval.reranker import (
    BACKEND_LOCAL, BACKEND_ONLINE, LocalServiceLauncher, RerankerServiceError, VllmReranker,
)
from tests.test_reranker_online_first import FakeRerankServer, ONLINE_BASE, TEXTS, _config

LOCAL_BASE = 0.10      # local score of document i is LOCAL_BASE + i / 1000
START_DELAY_S = 1.0    # the fake unit answers this long after it was started

_HELPER = textwrap.dedent('''
    import json, os, subprocess, sys, time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import psutil

    LOCAL_BASE = 0.10


    def launch(port, delay, pidfile, sleep_s, startfile):
        with open(startfile, "a") as handle:
            handle.write("start\\n")
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = 0x00000008 | 0x00000200
        else:
            kwargs["start_new_session"] = True
        child = subprocess.Popen(
            [sys.executable, __file__, "serve", port, delay, sleep_s],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs)
        with open(pidfile, "w") as handle:
            handle.write(str(child.pid))


    def stop(pidfile, stopfile):
        with open(stopfile, "a") as handle:
            handle.write("stop\\n")
        try:
            root = psutil.Process(int(open(pidfile).read()))
            victims = root.children(recursive=True) + [root]
        except (OSError, ValueError, psutil.Error):
            return
        for proc in victims:
            try:
                proc.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(victims, timeout=5)


    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        sleep_s = 0.0

        def log_message(self, *args):
            pass

        def _send(self, payload):
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send({"data": [{"id": "bge-reranker-v2-m3"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            time.sleep(Handler.sleep_s)
            docs = body["documents"]
            self._send({"results": [{"index": i, "relevance_score": LOCAL_BASE + i / 1000}
                                    for i in range(len(docs))]})


    def serve(port, delay, sleep_s):
        Handler.sleep_s = float(sleep_s)
        time.sleep(float(delay))
        ThreadingHTTPServer(("127.0.0.1", int(port)), Handler).serve_forever()


    if sys.argv[1] == "launch":
        launch(*sys.argv[2:])
    elif sys.argv[1] == "stop":
        stop(*sys.argv[2:])
    else:
        serve(*sys.argv[2:])
''')


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait(predicate, timeout_s: float = 15.0, step_s: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step_s)
    return predicate()


class FakeUnit:
    """A stand-in for ``arc-vllm-rerank.service``: real commands, real detached server process."""

    def __init__(self, tmp_path: Path, delay_s: float, sleep_s: float):
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.pidfile = tmp_path / "unit.pid"
        self.startfile = tmp_path / "starts.txt"
        self.stopfile = tmp_path / "stops.txt"
        helper = tmp_path / "fake_unit.py"
        helper.write_text(_HELPER, encoding="utf-8")
        self.start_cmd = [sys.executable, str(helper), "launch", str(self.port), str(delay_s),
                          str(self.pidfile), str(sleep_s), str(self.startfile)]
        self.stop_cmd = [sys.executable, str(helper), "stop", str(self.pidfile), str(self.stopfile)]
        self.launchers: list[LocalServiceLauncher] = []

    @staticmethod
    def _lines(path: Path) -> int:
        return len(path.read_text().split()) if path.exists() else 0

    @property
    def starts(self) -> int:
        return self._lines(self.startfile)

    @property
    def stops(self) -> int:
        return self._lines(self.stopfile)

    def pid(self) -> int | None:
        try:
            return int(self.pidfile.read_text())
        except (OSError, ValueError):
            return None

    def alive(self) -> bool:
        pid = self.pid()
        if pid is None or not psutil.pid_exists(pid):
            return False
        try:
            return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except psutil.Error:
            return False

    def launcher(self, *, start_wait_s: float = 30.0, idle_stop_s: float = 0.0,
                 idle_check_s: float = 0.2) -> LocalServiceLauncher:
        launcher = LocalServiceLauncher(
            start_cmd=self.start_cmd, stop_cmd=self.stop_cmd, probe_url=f"{self.url}/v1/models",
            start_wait_s=start_wait_s, idle_stop_s=idle_stop_s, poll_s=0.1, idle_check_s=idle_check_s)
        self.launchers.append(launcher)
        return launcher

    def reranker(self, launcher: LocalServiceLauncher | None, online=False) -> VllmReranker:
        return VllmReranker(base_url=self.url, online=online, in_flight=1, launcher=launcher)

    def kill(self) -> None:
        for launcher in self.launchers:
            launcher.close()
        pid = self.pid()
        if pid is None:
            return
        try:
            root = psutil.Process(pid)
            victims = root.children(recursive=True) + [root]
        except psutil.Error:
            return
        for proc in victims:
            try:
                proc.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(victims, timeout=5)


@pytest.fixture()
def make_unit(tmp_path):
    units: list[FakeUnit] = []

    def make(delay_s: float = START_DELAY_S, sleep_s: float = 0.0) -> FakeUnit:
        unit = FakeUnit(tmp_path, delay_s, sleep_s)
        units.append(unit)
        return unit

    yield make
    for unit in units:
        unit.kill()


@pytest.fixture()
def online_down():
    """A hosted reranker that answers 500 to everything: every request falls back to local."""
    with FakeRerankServer(ONLINE_BASE) as server:
        server.mode = "500"
        yield server


def _local(count: int) -> list:
    return [pytest.approx(LOCAL_BASE + i / 1000) for i in range(count)]


# ------------------------------------------------------------------ 1. a down service is started
def test_a_failed_online_request_starts_the_local_service_and_waits_for_it(make_unit, online_down):
    unit = make_unit()
    reranker = VllmReranker(base_url=unit.url, online=_config(online_down), in_flight=1,
                            launcher=unit.launcher())

    started = time.monotonic()
    scores = reranker.score_pairs("a query", TEXTS)
    elapsed = time.monotonic() - started

    assert scores == _local(3)
    assert unit.starts == 1
    assert elapsed >= START_DELAY_S
    assert online_down.count == 1
    assert reranker.last_backend() == BACKEND_LOCAL


# ------------------------------------------------------------------ 2. one start for N requests
def test_concurrent_requests_while_the_service_is_down_share_one_start(make_unit, online_down):
    unit = make_unit()
    reranker = VllmReranker(base_url=unit.url, online=_config(online_down), in_flight=1,
                            launcher=unit.launcher())
    results: list = [None] * 4

    def work(i: int) -> None:
        try:
            results[i] = reranker.score_pairs("a query", TEXTS)
        except Exception as exc:  # noqa: BLE001 -- surfaced by the assertion below
            results[i] = exc

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert not any(thread.is_alive() for thread in threads)
    assert results == [_local(3)] * 4
    assert unit.starts == 1


# ------------------------------------------------------------------ 3. a start that never answers
def test_a_service_that_does_not_come_up_in_time_fails_with_not_up(make_unit):
    unit = make_unit(delay_s=60.0)
    reranker = unit.reranker(unit.launcher(start_wait_s=2.0))

    started = time.monotonic()
    with pytest.raises(RerankerServiceError, match="not up after 2s"):
        reranker.score_pairs("a query", TEXTS)

    assert time.monotonic() - started < 20.0
    assert unit.starts == 1


def test_a_start_command_that_fails_reports_its_exit(make_unit):
    unit = make_unit()
    launcher = LocalServiceLauncher(
        start_cmd=[sys.executable, "-c", "import sys; sys.stderr.write('no such unit'); sys.exit(5)"],
        stop_cmd=unit.stop_cmd, probe_url=f"{unit.url}/v1/models", start_wait_s=5.0, idle_stop_s=0.0)

    with pytest.raises(RerankerServiceError, match="exited 5: no such unit"):
        unit.reranker(launcher).score_pairs("a query", TEXTS)


# ------------------------------------------------------------------ 4. idle stop
def test_an_idle_service_is_stopped_and_a_request_in_flight_is_not(make_unit):
    unit = make_unit(delay_s=0.0, sleep_s=1.5)
    launcher = unit.launcher(idle_stop_s=1.0, idle_check_s=0.2)
    reranker = unit.reranker(launcher)
    launcher.ensure_up()
    assert unit.alive()

    outcome: list = []
    worker = threading.Thread(target=lambda: outcome.append(reranker.score_pairs("a query", TEXTS)),
                              daemon=True)
    worker.start()
    time.sleep(1.2)                       # past idle_stop_s, still inside the 1.5 s request
    assert worker.is_alive()
    assert unit.stops == 0 and unit.alive()
    worker.join(timeout=30)
    finished = time.monotonic()

    assert outcome == [_local(3)]
    assert _wait(lambda: unit.stops == 1)
    assert time.monotonic() - finished >= 0.8       # stopped after the idle time, not at once
    assert _wait(lambda: not unit.alive())
    assert unit.starts == 1


# ------------------------------------------------------------------ 5. restart after an idle stop
def test_a_request_after_the_idle_stop_starts_the_service_again(make_unit):
    unit = make_unit(delay_s=0.0)
    reranker = unit.reranker(unit.launcher(idle_stop_s=1.0, idle_check_s=0.2))

    assert reranker.score_pairs("a query", TEXTS) == _local(3)
    assert unit.starts == 1
    assert _wait(lambda: unit.stops == 1)
    assert _wait(lambda: not unit.alive())

    assert reranker.score_pairs("a query", TEXTS) == _local(3)
    assert unit.starts == 2


# ------------------------------------------------------------------ 6. regressions
def test_without_a_launcher_a_down_local_service_is_unreachable_as_before(make_unit):
    unit = make_unit()
    reranker = unit.reranker(None)

    with pytest.raises(RerankerServiceError, match="unreachable"):
        reranker.score_pairs("a query", TEXTS)

    assert unit.starts == 0


def test_a_healthy_online_service_never_touches_the_launcher(make_unit):
    unit = make_unit()
    with FakeRerankServer(ONLINE_BASE) as online:
        reranker = VllmReranker(base_url=unit.url, online=_config(online), in_flight=1,
                                launcher=unit.launcher(idle_stop_s=0.0))

        scores = reranker.score_pairs("a query", TEXTS)

    assert scores == [pytest.approx(ONLINE_BASE + i / 1000) for i in range(3)]
    assert reranker.last_backend() == BACKEND_ONLINE
    assert unit.starts == 0 and unit.stops == 0


# ------------------------------------------------------------------ 7. settings
def test_local_unit_setting_builds_the_systemctl_commands(monkeypatch):
    from config import Settings

    assert Settings().reranker.local_unit == ""
    assert Settings().reranker.local_start_wait_s == 300.0
    assert Settings().reranker.local_idle_stop_s == 1800.0

    monkeypatch.setenv("RERANKER__LOCAL_UNIT", "arc-vllm-rerank.service")
    monkeypatch.setenv("RERANKER__LOCAL_START_WAIT_S", "12")
    monkeypatch.setenv("RERANKER__LOCAL_IDLE_STOP_S", "0")      # no idle thread in this test
    monkeypatch.setattr(reranker_module, "settings", Settings())

    launcher = LocalServiceLauncher.from_settings("http://127.0.0.1:18201/")
    assert launcher._start_cmd == ["systemctl", "--user", "start", "arc-vllm-rerank.service"]
    assert launcher._stop_cmd == ["systemctl", "--user", "stop", "arc-vllm-rerank.service"]
    assert launcher._probe_url == "http://127.0.0.1:18201/v1/models"
    assert launcher._start_wait_s == 12.0
    assert launcher._thread is None

    assert VllmReranker(base_url="http://127.0.0.1:18201", online=False)._launcher is not None
    monkeypatch.setenv("RERANKER__LOCAL_UNIT", "")
    monkeypatch.setattr(reranker_module, "settings", Settings())
    assert VllmReranker(base_url="http://127.0.0.1:18201", online=False)._launcher is None
