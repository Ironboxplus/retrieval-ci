"""TDD suite for temporary LAN split-offload extraction (.88 vLLM GPU + .99 mounted CPU/layout).

Verifies:
1. Default tasks (no `options.extract_offload_host`) NEVER touch .99 and emit the exact
   existing local `pvl_worker.py` command.
2. Per-task opt-in `options.extract_offload_host="arc99"` builds the `split_extract.py`
   command referencing the host registry entry, keeping `gpu-local` lock and local paths.
3. `pvl_worker.py` supports `--fallback-url` (ExternalServer) and `VllmServer(host=...)`:
   when both `--server-url` and `--fallback-url` are external, neither vLLM server is
   stopped or restarted during `_deferred_phase`.
4. `wsl_worker.py --wsl-raw-paths` passes relative/Linux `--input` / `--output` verbatim
   without `windows_to_wsl` conversion while preserving `--wsl-stop-on-eof` + `stdin_guard.py`.
5. `mounted_worker.py` mounts, translates relative `--input`/`--output` inside the mount,
   runs the worker, and ALWAYS unmounts + removes the empty mountpoint (even on worker error).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from app.services.pipeline import stages
from app.services.pipeline.arxiv_stages import ArxivStageContext
from app.services.pipeline.store import TaskStore
from scripts.remote_pvl import pvl_worker, wsl_worker
from tests.sqlite_task_db import make_session_factory

REPO = Path(__file__).resolve().parents[1]


def test_default_extract_local_cmd_never_offloads_and_opt_in_uses_split_extract(tmp_path, monkeypatch):
    local_cfg = tmp_path / "local_extractor.json"
    local_cfg.write_text(json.dumps({
        "python": "/venv/bin/python",
        "worker": "scripts/remote_pvl/pvl_worker.py",
        "args": [
            "--server-config", "deploy/compute88/pvl_vllm.yaml",
            "--server-command", "/srv/vllm serve PVL --config {config} --port {port}",
            "--fallback-config", "deploy/compute88/mineru_vllm.yaml",
            "--fallback-command", "/srv/vllm serve MINERU --config {config} --port {port}",
            "--fallback-model", "MinerU2.5-Pro-2605-1.2B",
            "--max-concurrency", "64",
        ],
        "extract_min_free_mb": 6657,
    }), encoding="utf-8")
    hosts_cfg = tmp_path / "embed_hosts.json"
    hosts_cfg.write_text(json.dumps({
        "arc99": {
            "ssh_target": "arc99",
            "python": "C:/Py/python.exe",
            "worker": "C:/host/embed_worker.py",
            "model_dir": "C:/model",
            "workdir": "work",
            "marker": {
                "python": "C:/Py/python.exe",
                "worker": "C:/host/wsl_worker.py",
                "env": {"PADDLE_PDX_CACHE_HOME": "/cache/paddlex", "WSLENV": "PADDLE_PDX_CACHE_HOME/u"},
                "args": [
                    "--wsl-distro", "Ubuntu-24.04",
                    "--wsl-cwd", "/home/arc/retrival",
                    "--wsl-python", "/home/arc/.venvs/pvl/bin/python",
                    "--wsl-worker", "scripts/remote_pvl/pvl_worker.py",
                    "--wsl-stop-on-eof",
                ],
                "extract_min_free_mb": 14336,
            },
        }
    }), encoding="utf-8")
    monkeypatch.setenv("PIPELINE_LOCAL_EXTRACTOR", str(local_cfg))
    monkeypatch.setenv("PIPELINE_EMBED_HOSTS", str(hosts_cfg))

    store = TaskStore(make_session_factory(tmp_path / "app.db"))
    base_ctx = ArxivStageContext(
        venue="arXiv", year=202603, store=store, task_id=1,
        project_root=REPO, corpus_root=tmp_path / "corpus", harvest_root=tmp_path / "harvest",
        options={"pdf_fallback": True},
    )
    default_cmd = stages.build_extract_local_cmd(base_ctx, gpu=0, rank=0, world_size=1)
    assert default_cmd[0:2] == ["/venv/bin/python", "scripts/remote_pvl/pvl_worker.py"]
    assert "arc99" not in default_cmd

    offload_ctx = ArxivStageContext(
        venue="arXiv", year=202603, store=store, task_id=2,
        project_root=REPO, corpus_root=tmp_path / "corpus", harvest_root=tmp_path / "harvest",
        options={"pdf_fallback": True, "extract_offload_host": "arc99", "extract_lan_host": "192.168.20.198"},
    )
    split_cmd = stages.build_extract_local_cmd(offload_ctx, gpu=0, rank=0, world_size=1)
    assert split_cmd[1] == "scripts/remote_pvl/split_extract.py"
    assert "--vllm-on-offload" in split_cmd
    assert "--offload-host" in split_cmd and split_cmd[split_cmd.index("--offload-host") + 1] == "arc99"
    assert "--lan-host" in split_cmd and split_cmd[split_cmd.index("--lan-host") + 1] == "192.168.20.198"
    assert "--mount-src" in split_cmd and split_cmd[split_cmd.index("--mount-src") + 1] == str(tmp_path / "corpus")
    assert "--input" in split_cmd and split_cmd[split_cmd.index("--input") + 1] == str(offload_ctx.pdf_dir)
    assert "--output" in split_cmd and split_cmd[split_cmd.index("--output") + 1] == str(offload_ctx.local_md_dir)
    assert split_cmd[split_cmd.index("--batch-pdfs") + 1] == "10"
    assert split_cmd[split_cmd.index("--defer-flush-papers") + 1] == "80"
    assert split_cmd[split_cmd.index("--pvl-util") + 1] == "0.28"
    assert split_cmd[split_cmd.index("--max-concurrency") + 1] == "64"
    assert split_cmd[split_cmd.index("--min-avail-ram-mib") + 1] == "2048"
    assert "--mineru-on-demand" in split_cmd
    pipe_cfg = json.loads(split_cmd[split_cmd.index("--pipeline-config") + 1])
    assert pipe_cfg["layout_prep_cpu_workers"] == 4
    assert stages.make_extract_stage_local(offload_ctx).resource_key == "gpu-arc99"
    assert stages.make_extract_stage_local(base_ctx).resource_key == "gpu-local"

    # Unknown offload host fails closed.
    bad_ctx = ArxivStageContext(
        venue="arXiv", year=202603, store=store, task_id=3,
        project_root=REPO, corpus_root=tmp_path / "corpus", harvest_root=tmp_path / "harvest",
        options={"pdf_fallback": True, "extract_offload_host": "no-such-host"},
    )
    with pytest.raises(ValueError, match="no-such-host"):
        stages.build_extract_local_cmd(bad_ctx, gpu=0, rank=0, world_size=1)


def test_vllm_server_supports_lan_host_and_external_fallback_url(tmp_path):
    srv = pvl_worker.VllmServer(
        gpu=0, config=tmp_path / "cfg.yaml", prefix=[], port=19999,
        log_path=tmp_path / "srv.log", command=["echo"], host="192.168.20.198",
    )
    assert srv.url == "http://192.168.20.198:19999/v1"

    # External fallback URL in _fallback_phase never launches or stops a local VllmServer.
    called: list[str] = []

    class _FakeExtractor:
        def redo_failed_pages(self, batches, reader):
            called.append(f"{reader.server_url}|{reader.model_name}")

    class _Args:
        fallback_url = "http://192.168.20.198:19998/v1"
        fallback_command = None
        fallback_config = None
        fallback_model = "MinerU2.5-Pro-2605-1.2B"
        max_concurrency = 32
        stall_seconds = 60.0
        rank = 0

    class _Report:
        failed_pages = [0]

    class _Batch:
        reports = {Path("a.pdf"): _Report()}

    live: list = []
    pvl_worker._fallback_phase(_Args(), _FakeExtractor(), [(_Batch(), {Path("a.pdf")})], 0, tmp_path, live)
    assert called == ["http://192.168.20.198:19998/v1|MinerU2.5-Pro-2605-1.2B"]
    assert live == []


def test_wsl_worker_raw_paths_preserves_relative_paths_and_stop_on_eof():
    cmd = wsl_worker.build_command([
        "--wsl-distro", "Ubuntu-24.04",
        "--wsl-cwd", "/home/arc/retrival",
        "--wsl-python", "/home/arc/.venvs/pvl/bin/python",
        "--wsl-worker", "scripts/remote_pvl/mounted_worker.py",
        "--wsl-stop-on-eof",
        "--wsl-raw-paths",
        "--input", "pdf/arxiv/202603",
        "--output", "markdown/arxiv_pdf/202603",
        "--gpu", "0",
        "--mount-remote", "arc@192.168.20.198",
    ])
    assert "--input" in cmd and cmd[cmd.index("--input") + 1] == "pdf/arxiv/202603"
    assert "--output" in cmd and cmd[cmd.index("--output") + 1] == "markdown/arxiv_pdf/202603"
    assert any("stdin_guard.py" in tok for tok in cmd)


def test_mounted_worker_mounts_runs_and_always_unmounts(tmp_path):
    from scripts.remote_pvl import mounted_worker

    events: list[tuple[str, list[str]]] = []
    fake_mount_dir = tmp_path / "mnt_live"

    def fake_mount(mount_cmd: list[str], mountpoint: Path) -> None:
        events.append(("mount", list(mount_cmd)))
        (mountpoint / "pdf" / "202603").mkdir(parents=True, exist_ok=True)
        (mountpoint / "md" / "202603").mkdir(parents=True, exist_ok=True)

    def fake_unmount(mountpoint: Path) -> None:
        events.append(("unmount", [str(mountpoint)]))
        import shutil
        shutil.rmtree(mountpoint / "pdf", ignore_errors=True)
        shutil.rmtree(mountpoint / "md", ignore_errors=True)

    def fake_run(worker_cmd: list[str]) -> int:
        events.append(("run", list(worker_cmd)))
        return 7  # simulate non-zero worker exit: mount MUST still be cleaned up!

    rc = mounted_worker.run_mounted(
        mount_remote="arc@192.168.20.198",
        mount_src="/srv/corpus",
        mount_ssh_key="/root/.ssh/id_88_mount",
        rel_input="pdf/202603",
        rel_output="md/202603",
        worker_python=sys.executable,
        worker_script="scripts/remote_pvl/pvl_worker.py",
        worker_args=["--server-url", "http://192.168.20.198:19001/v1", "--gpu", "0"],
        mount_base=tmp_path,
        mount_fn=fake_mount,
        unmount_fn=fake_unmount,
        run_fn=fake_run,
    )
    assert rc == 7
    assert [e[0] for e in events] == ["mount", "run", "unmount"]
    mount_cmd = events[0][1]
    assert "workaround=rename" in " ".join(mount_cmd)
    run_cmd = events[1][1]
    mnt_path = Path(events[2][1][0])
    assert run_cmd[run_cmd.index("--input") + 1] == str(mnt_path / "pdf/202603")
    assert run_cmd[run_cmd.index("--output") + 1] == str(mnt_path / "md/202603")
    assert not mnt_path.exists()  # temporary mountpoint removed cleanly


def test_split_extract_remote_cmd_has_no_inner_double_quotes():
    from scripts.remote_pvl import split_extract

    cmd = split_extract._build_remote_python_cmd(
        offload_python="C:/Py/python.exe",
        offload_worker="C:/host/wsl_worker.py",
        offload_env={"A": "1"},
        wsl_args=["--wsl-distro", "Ubuntu-24.04"],
        rel_input="pdf/arxiv/202604",
        rel_output="markdown/arxiv_pdf/202604",
        mount_remote="arc@192.168.20.198",
        mount_src="/srv/corpus",
        mount_ssh_key="/root/.ssh/id_88_mount",
        pvl_url=None,
        fallback_url=None,
        fallback_model="MinerU2.5-Pro-2605-1.2B",
        local_vllm_args=[],
        worker_args=["--pipeline-config", '{"layout_prep_cpu_workers":4}'],
    )
    assert cmd.count('"') == 2  # only the outer -c "..." quotes; JSON double quotes are base64-safe


def test_ocr_device_options_defaults_cpu_and_supports_gpu(monkeypatch):
    from pipeline.paper_crawler.converters.verify import ocr

    monkeypatch.delenv("RETRIEVAL_OCR_DEVICE", raising=False)
    monkeypatch.setenv("RETRIEVAL_OCR_CPU_THREADS", "6")
    assert ocr._ocr_device_options() == {"device": "cpu", "cpu_threads": 6}

    monkeypatch.setenv("RETRIEVAL_OCR_DEVICE", "gpu:0")
    assert ocr._ocr_device_options() == {"device": "gpu:0"}


def test_mounted_worker_unmounts_on_system_exit(tmp_path):
    from scripts.remote_pvl import mounted_worker

    events: list[str] = []

    def fake_mount(_cmd, mountpoint: Path) -> None:
        events.append("mount")

    def fake_unmount(mountpoint: Path) -> None:
        events.append("unmount")

    def fake_run(_cmd) -> int:
        raise SystemExit(143)

    with pytest.raises(SystemExit) as exc:
        mounted_worker.run_mounted(
            mount_remote="arc@192.168.20.198",
            mount_src="/srv/corpus",
            mount_ssh_key="/root/.ssh/id_88_mount",
            rel_input="pdf/202603",
            rel_output="md/202603",
            worker_python=sys.executable,
            worker_script="scripts/remote_pvl/pvl_worker.py",
            worker_args=[],
            mount_base=tmp_path,
            mount_fn=fake_mount,
            unmount_fn=fake_unmount,
            run_fn=fake_run,
        )
    assert exc.value.code == 143
    assert events == ["mount", "unmount"]


def test_katex_renderer_is_thread_safe():
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pipeline.paper_crawler.converters.verify.katex import FormulaRender, KatexRenderer

    renderer = KatexRenderer(node="unused")
    in_flight = 0
    overlap_detected = False

    def fake_ask(tex: str, display: bool = False) -> FormulaRender:
        nonlocal in_flight, overlap_detected
        in_flight += 1
        if in_flight > 1:
            overlap_detected = True
        time.sleep(0.01)
        in_flight -= 1
        return FormulaRender(True, chars=tex)

    renderer._ask = fake_ask  # type: ignore[method-assign]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda i: renderer.render(f"x_{i}", False), range(12)))
    assert not overlap_detected
    assert [r.chars for r in results] == [f"x_{i}" for i in range(12)]


def test_extract_pdf_references_opens_pdf_once_and_matches_page_reference(tmp_path, monkeypatch):
    import pymupdf
    from pipeline.paper_crawler.converters.verify import textlayer

    pdf = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    for i in range(3):
        page = doc.new_page()
        page.insert_textbox((72, 72, 520, 750), " ".join(f"word{i}_{j}" for j in range(45)))
    doc.save(pdf)
    doc.close()

    opens = 0
    real_open = pymupdf.open

    def counting_open(*a, **kw):
        nonlocal opens
        opens += 1
        return real_open(*a, **kw)

    monkeypatch.setattr(pymupdf, "open", counting_open)
    refs = textlayer.extract_pdf_references(pdf)
    assert opens == 1
    assert sorted(refs.keys()) == [0, 1, 2]
    for i in range(3):
        single = textlayer.page_reference(pdf, i)
        assert refs[i].compact == single.compact
        assert refs[i].usable is True


def test_paddleocr_vl_stream_overlaps_verdict_with_predict_iter(tmp_path):
    import threading
    import time
    from pipeline.paper_crawler.converters.extractors.paddleocr_vl import PaddleOCRVLExtractor
    from pipeline.paper_crawler.converters.verify.checks import PageVerdict
    from pipeline.paper_crawler.converters.verify.katex import KatexRenderer, KatexUnavailable

    pdf = tmp_path / "doc.pdf"
    import pymupdf
    doc = pymupdf.open()
    for i in range(4):
        doc.new_page().insert_text((72, 72), "hello world " * 20)
    doc.save(pdf)
    doc.close()

    yielded_all = threading.Event()
    verdict_saw_parallel = threading.Event()

    class _Page:
        def __init__(self, idx: int):
            self.json = {"res": {
                "input_path": str(pdf), "page_count": 4, "page_index": idx,
                "width": 595, "height": 842, "parsing_res_list": [],
            }}

        def _to_markdown(self, pretty=False):
            return {"markdown_texts": "hello"}

    class _Pipeline:
        def predict_iter(self, paths, **_kw):
            for idx in range(4):
                yield _Page(idx)
            yielded_all.set()

    extractor = PaddleOCRVLExtractor("http://127.0.0.1:1/v1", katex=KatexRenderer(node="unused"),
                                     pipeline=_Pipeline(), verify_workers=4)

    def slow_verdict(_pdf, number, _data, peer=None):
        if yielded_all.wait(timeout=0.5):
            verdict_saw_parallel.set()
        time.sleep(0.05)
        return PageVerdict(page_no=number, status="pass")

    extractor._verdict = slow_verdict  # type: ignore[method-assign]
    try:
        batch = extractor.convert([pdf])
    finally:
        extractor.close()

    assert verdict_saw_parallel.is_set(), "predict_iter should finish yielding while slow _verdict runs asynchronously"
    assert batch.reports[pdf].failed_pages == []
    assert len(batch.reports[pdf].attempts) == 4

    # KatexUnavailable raised inside async verdict must still propagate fail-closed.
    bad_extractor = PaddleOCRVLExtractor("http://127.0.0.1:1/v1", katex=KatexRenderer(node="unused"),
                                         pipeline=_Pipeline(), verify_workers=2)

    def broken_verdict(_pdf, _number, _data, peer=None):
        raise KatexUnavailable("katex dead")

    bad_extractor._verdict = broken_verdict  # type: ignore[method-assign]
    with pytest.raises(KatexUnavailable, match="katex dead"):
        try:
            bad_extractor.convert([pdf])
        finally:
            bad_extractor.close()


def test_vllm_server_config_overrides_and_mounted_worker_on_demand_mineru(tmp_path):
    from scripts.remote_pvl import mounted_worker

    cfg = tmp_path / "pvl.yaml"
    cfg.write_text("max-num-seqs: 64\nmax-num-batched-tokens: 16384\ngpu-memory-utilization: 0.34\n", encoding="utf-8")
    srv = pvl_worker.VllmServer(
        gpu=0, config=cfg, prefix=[], port=19991, log_path=tmp_path / "pvl.log",
        command=["echo"], host="127.0.0.1", util_cap=0.34,
        config_overrides={"max-num-seqs": 128, "max-num-batched-tokens": 32768},
    )
    assert srv.config_overrides == {"max-num-seqs": 128, "max-num-batched-tokens": 32768}

    # mounted_worker with local_mineru_on_demand=True forwards --fallback-command/--fallback-config/--fallback-util
    # directly to pvl_worker instead of pre-starting MinerU.
    captured_cmd: list[str] = []

    def fake_mount(_cmd, mountpoint: Path) -> None:
        (mountpoint / "pdf").mkdir(parents=True, exist_ok=True)
        (mountpoint / "md").mkdir(parents=True, exist_ok=True)

    rc = mounted_worker.run_mounted(
        mount_remote="arc@192.168.20.198",
        mount_src="/srv/corpus",
        mount_ssh_key="/root/.ssh/id_88_mount",
        rel_input="pdf",
        rel_output="md",
        worker_python=sys.executable,
        worker_script="scripts/remote_pvl/pvl_worker.py",
        worker_args=["--gpu", "0"],
        local_pvl_config=Path("deploy/compute88/pvl_vllm.yaml"),
        local_pvl_command="/srv/vllm serve PVL --config {config} --port {port}",
        local_pvl_util=0.28,
        local_mineru_config=Path("deploy/compute88/mineru_vllm.yaml"),
        local_mineru_command="/srv/vllm serve MINERU --config {config} --port {port}",
        local_mineru_util=0.24,
        local_mineru_on_demand=True,
        mount_base=tmp_path,
        mount_fn=fake_mount,
        unmount_fn=lambda _p: None,
        run_fn=lambda cmd: (captured_cmd.extend(cmd), 0)[1],
    )
    assert rc == 0
    # In on-demand mode, pvl_worker itself owns PVL (stopping it before PP-FormulaNet & MinerU)
    # so PVL + MinerU NEVER co-reside in 12 GB WSL RAM.
    assert "--server-command" in captured_cmd
    assert "--server-util" in captured_cmd and captured_cmd[captured_cmd.index("--server-util") + 1] == "0.28"
    assert "--server-url" not in captured_cmd
    assert "--fallback-command" in captured_cmd
    assert "--fallback-config" in captured_cmd
    assert "--fallback-util" in captured_cmd and captured_cmd[captured_cmd.index("--fallback-util") + 1] == "0.24"
    assert "--fallback-reserve-mib" in captured_cmd and captured_cmd[captured_cmd.index("--fallback-reserve-mib") + 1] == "0"
    assert "--fallback-url" not in captured_cmd


def test_convert_evicts_ref_futures_and_batch_prune_except_frees_completed(tmp_path):
    import pymupdf
    from pipeline.paper_crawler.converters.extractors.paddleocr_vl import Batch, PaddleOCRVLExtractor
    from pipeline.paper_crawler.converters.verify.checks import PageVerdict
    from pipeline.paper_crawler.converters.verify.katex import KatexRenderer
    from pipeline.paper_crawler.converters.verify.report import PaperReport

    pdfs = []
    for i in range(2):
        p = tmp_path / f"p{i}.pdf"
        doc = pymupdf.open()
        doc.new_page().insert_textbox((72, 72, 520, 750), "hello world " * 40)
        doc.save(p)
        doc.close()
        pdfs.append(p)

    class _Page:
        def __init__(self, pdf: Path):
            self.json = {"res": {
                "input_path": str(pdf), "page_count": 1, "page_index": 0,
                "width": 595, "height": 842, "parsing_res_list": [],
            }}

        def _to_markdown(self, pretty=False):
            return {"markdown_texts": "hello"}

    class _Pipeline:
        def predict_iter(self, paths, **_kw):
            for path in paths:
                yield _Page(Path(path))

    extractor = PaddleOCRVLExtractor("http://127.0.0.1:1/v1", katex=KatexRenderer(node="unused"),
                                     pipeline=_Pipeline(), verify_workers=2)
    # Fail p1 so it becomes unresolved/held, pass p0.
    extractor._verdict = lambda pdf, n, _d, peer=None: PageVerdict(  # type: ignore[method-assign]
        page_no=n, status="fail" if pdf == pdfs[1] else "pass",
        reasons=["omission"] if pdf == pdfs[1] else [],
    )
    try:
        batch = extractor.convert(pdfs)
        # Even though p1 is unresolved/held, convert() MUST evict _ref_futures for this batch
        # so PageRef objects never accumulate across held batches.
        assert pdfs[0] not in extractor._ref_futures
        assert pdfs[1] not in extractor._ref_futures
    finally:
        extractor.close()

    # Batch.prune_except keeps only waiting papers and drops passed papers' pages/markdown/results.
    batch.prune_except({pdfs[1]})
    assert list(batch.pages.keys()) == [pdfs[1]]
    assert list(batch.markdown_pages.keys()) == [pdfs[1]]
    assert list(batch.reports.keys()) == [pdfs[1]]
    assert batch.todo == [pdfs[1]]


def test_katex_cache_is_bounded():
    from pipeline.paper_crawler.converters.verify.katex import FormulaRender, KatexRenderer

    renderer = KatexRenderer(node="unused", max_cache=4)
    renderer._ask = lambda tex, display=False: FormulaRender(True, chars=tex)  # type: ignore[method-assign]
    for i in range(10):
        renderer.render(f"x_{i}", False)
    assert len(renderer._cache) <= 4


def test_available_host_memory_mib_parses_meminfo(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       12248956 kB\nMemFree:          138000 kB\nMemAvailable:    1800000 kB\n",
                       encoding="utf-8")
    assert pvl_worker.available_host_memory_mib(meminfo) == 1757
    # Hysteresis: low RAM must NOT thrash MinerU restarts when only a few papers are held (< min_flush_held).
    assert pvl_worker.should_flush_held(
        held_count=3, defer_flush_papers=80, min_avail_ram_mib=2048, avail_ram_mib=1500, min_flush_held=15
    ) is False
    assert pvl_worker.should_flush_held(
        held_count=15, defer_flush_papers=80, min_avail_ram_mib=2048, avail_ram_mib=1500, min_flush_held=15
    ) is True
    assert pvl_worker.should_flush_held(
        held_count=15, defer_flush_papers=80, min_avail_ram_mib=2048, avail_ram_mib=3500, min_flush_held=15
    ) is False
    assert pvl_worker.should_flush_held(
        held_count=80, defer_flush_papers=80, min_avail_ram_mib=2048, avail_ram_mib=5000, min_flush_held=15
    ) is True


def test_deferred_phase_releases_pipeline_and_ocr_before_formula_witness(tmp_path, monkeypatch):
    from pipeline.paper_crawler.converters.verify.ocr import OcrReference

    events: list[str] = []
    ocr = OcrReference()
    ocr._ocr = object()

    class _FakeExtractor:
        formula_reader = None

        def release_pipeline(self):
            events.append("release_pipeline")
            ocr.release()
            assert ocr._ocr is None

        def assemble(self, _batch, only=None):
            return {}

    class _FakeServer:
        url = "http://127.0.0.1:1/v1"

        def stop(self):
            events.append("pvl_stop")

        def start(self):
            events.append("pvl_start")

    class _Args:
        no_formula_witness = False
        fallback_command = None
        fallback_url = None

    monkeypatch.setattr(pvl_worker, "_formula_witness", lambda *_a, **_kw: events.append("formula_witness"))
    monkeypatch.setattr(pvl_worker, "release_gpu_cache", lambda: events.append("release_gpu_cache"))
    ok = pvl_worker._deferred_phase(
        _Args(), _FakeExtractor(), _FakeServer(), [], 0, tmp_path, lambda *_: None, [], resume=False
    )
    assert ok is True
    assert events.index("pvl_stop") < events.index("release_pipeline") < events.index("formula_witness")


def test_retry_failed_pages_propagates_katex_unavailable_and_close_is_safe(tmp_path):
    import pymupdf
    from pipeline.paper_crawler.converters.extractors.paddleocr_vl import PaddleOCRVLExtractor
    from pipeline.paper_crawler.converters.verify.checks import PageVerdict
    from pipeline.paper_crawler.converters.verify.katex import KatexRenderer, KatexUnavailable

    pdf = tmp_path / "doc.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_textbox((72, 72, 520, 750), "hello world " * 40)
    doc.save(pdf)
    doc.close()

    class _Page:
        def __init__(self, path: str):
            self.json = {"res": {
                "input_path": path, "page_count": 1, "page_index": 0,
                "width": 595, "height": 842, "parsing_res_list": [],
            }}

        def _to_markdown(self, pretty=False):
            return {"markdown_texts": "hello"}

    class _Pipeline:
        def predict_iter(self, paths, **_kw):
            for p in paths:
                yield _Page(p)

    extractor = PaddleOCRVLExtractor("http://127.0.0.1:1/v1", katex=KatexRenderer(node="unused"),
                                     pipeline=_Pipeline(), verify_workers=2)
    calls = 0

    def fail_then_katex(_pdf, n, _d, peer=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            return PageVerdict(page_no=n, status="fail", reasons=["omission"])
        raise KatexUnavailable("katex died during retry")

    extractor._verdict = fail_then_katex  # type: ignore[method-assign]
    with pytest.raises(KatexUnavailable, match="katex died during retry"):
        extractor.convert([pdf])

    # Calling prefetch_references after close() must be a safe no-op (no RuntimeError or leaked pool).
    extractor.close()
    extractor.prefetch_references([pdf])
    assert extractor._ref_pool is None
