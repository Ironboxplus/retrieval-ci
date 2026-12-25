#!/usr/bin/env python3
"""Temporary burst split-offload coordinator run on the compute host (.88).

Only invoked when a task explicitly opts in via `options.extract_offload_host` (e.g.
"arc99"). Normal everyday tasks stay 100% local on .88.

Lifecycle (zero resident load on the offload host, zero intermediate files there):
1. Check if any PDFs in --input still need Markdown in --output; if none, exit 0 at once.
2. Start PaddleOCR-VL-1.6 (and MinerU2.5-Pro when configured) vLLM servers on THIS host's
   GPU bound to the physical LAN IP (--lan-host), with reserve_mib=0 since Paddle runs on
   the offload host. Both VLM servers stay up for the whole slice (no 60-paper restarts).
3. Launch mounted_worker.py on the offload host over SSH (stdin held open for --wsl-stop-on-eof):
   the offload host mounts --mount-src via sshfs, runs CPU rendering/verify/OCR + fast
   PP-DocLayoutV3 against our LAN vLLM URLs, writes .md / _quality / _pages directly onto
   this host (live WebUI progress), and unmounts cleanly on exit or SIGTERM.
4. Always stop both local vLLM servers in `finally` / on SIGTERM.
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "remote_marker"))
sys.path.insert(0, str(ROOT / "scripts" / "remote_pvl"))

from marker_worker import _gather_pdfs, _load_done, _mirror_output, _shard  # noqa: E402
from pvl_worker import VllmServer  # noqa: E402

log = logging.getLogger("split_extract")


def _build_remote_python_cmd(
    *,
    offload_python: str,
    offload_worker: str,
    offload_env: dict[str, str],
    wsl_args: list[str],
    rel_input: str,
    rel_output: str,
    mount_remote: str,
    mount_src: str,
    mount_ssh_key: str,
    pvl_url: Optional[str],
    fallback_url: Optional[str],
    fallback_model: Optional[str],
    local_vllm_args: list[str],
    worker_args: list[str],
) -> str:
    argv = [
        offload_python,
        offload_worker,
        *wsl_args,
        "--wsl-raw-paths",
        "--input", rel_input,
        "--output", rel_output,
        "--mount-remote", mount_remote,
        "--mount-src", mount_src,
        "--mount-ssh-key", mount_ssh_key,
        *local_vllm_args,
    ]
    if pvl_url:
        argv += ["--server-url", pvl_url]
    if fallback_url:
        argv += ["--fallback-url", fallback_url]
    if fallback_model:
        argv += ["--fallback-model", fallback_model]
    argv += worker_args
    env_clean = {str(k): str(v) for k, v in (offload_env or {}).items()}
    # Base64-encode env+argv so Windows OpenSSH/cmd.exe never strips inner double quotes
    # from JSON arguments such as --pipeline-config.
    payload = base64.b64encode(
        json.dumps({"env": env_clean, "argv": argv}, ensure_ascii=False).encode("utf-8")
    ).decode("ascii")
    code = (
        f"import base64,json,os,subprocess,sys; "
        f"d=json.loads(base64.b64decode('{payload}')); "
        f"os.environ.update(d['env']); sys.exit(subprocess.call(d['argv']))"
    )
    return f'{offload_python} -c "{code}"'


def _relative_under(path: Path, root: Path, label: str) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"{label} ({path}) must be inside --mount-src ({root})") from exc


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mount-src", required=True, type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--server-config", required=True, type=Path)
    parser.add_argument("--server-command", required=True)
    parser.add_argument("--fallback-config", type=Path, default=None)
    parser.add_argument("--fallback-command", default=None)
    parser.add_argument("--fallback-model", default=None)
    parser.add_argument("--server-prefix", default="")
    parser.add_argument("--lan-host", required=True, help="LAN IP on this compute host for vLLM bind")
    parser.add_argument("--mount-remote", required=True, help="user@lan-ip for offload host's sshfs")
    parser.add_argument("--mount-ssh-key", default="/root/.ssh/id_88_mount")
    parser.add_argument("--pvl-util", type=float, default=0.28)
    parser.add_argument("--mineru-util", type=float, default=0.24)
    parser.add_argument("--pvl-max-num-seqs", type=int, default=64)
    parser.add_argument("--pvl-max-batched-tokens", type=int, default=16384)
    parser.add_argument("--mineru-on-demand", action="store_true",
                        help="start MinerU on demand during deferred flush instead of keeping it resident")
    parser.add_argument("--vllm-on-offload", action="store_true",
                        help="start PaddleOCR-VL and MinerU vLLM servers on the offload host's own GPU "
                             "(zero compute-host GPU usage; all four models share offload host's 24GB VRAM)")
    parser.add_argument("--offload-host", required=True, help="SSH alias for offload host (e.g. arc99)")
    parser.add_argument("--offload-python", required=True)
    parser.add_argument("--offload-worker", required=True)
    parser.add_argument("--offload-env-json", default="{}")
    parser.add_argument("--offload-wsl-args-json", default="[]")
    parser.add_argument("--offload-gpu", type=int, default=0)
    parser.add_argument("--max-concurrency", type=int, default=64)
    parser.add_argument("--batch-pdfs", type=int, default=10)
    parser.add_argument("--defer-flush-papers", type=int, default=80)
    parser.add_argument("--min-avail-ram-mib", type=int, default=0)
    parser.add_argument("--stall-seconds", type=float, default=360.0)
    parser.add_argument("--pipeline-config", default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s %(levelname)s rank{args.rank} %(name)s %(message)s")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    args.output.mkdir(parents=True, exist_ok=True)
    shard = _shard(_gather_pdfs(args.input, args.recursive), args.rank, args.world_size)
    done = _load_done(args.output / f"done.rank{args.rank}.txt")
    todo = [p for p in shard if str(p) not in done and not _mirror_output(p, args.input, args.output).exists()]
    if not todo:
        log.info("split_extract.done nothing to extract (%d skipped)", len(shard))
        return 0

    rel_in = _relative_under(args.input, args.mount_src, "--input")
    rel_out = _relative_under(args.output, args.mount_src, "--output")
    quality = args.output / "_quality"
    quality.mkdir(parents=True, exist_ok=True)
    prefix = shlex.split(args.server_prefix)

    live: list[VllmServer] = []
    ssh_proc: Optional[subprocess.Popen] = None

    def _shutdown(*_):
        if ssh_proc is not None and ssh_proc.poll() is None:
            try:
                if ssh_proc.stdin:
                    ssh_proc.stdin.close()
            except OSError:
                pass
            try:
                ssh_proc.wait(timeout=7)
            except subprocess.TimeoutExpired:
                ssh_proc.terminate()
        for srv in reversed(live):
            srv.stop(grace_s=5.0)
        os._exit(143)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        pvl_url: Optional[str] = None
        fallback_url: Optional[str] = None
        local_vllm_args: list[str] = []
        if args.vllm_on_offload:
            local_vllm_args += [
                "--local-pvl-config", str(args.server_config),
                "--local-pvl-command", args.server_command,
                "--local-pvl-util", str(args.pvl_util),
                "--local-pvl-max-num-seqs", str(args.pvl_max_num_seqs),
                "--local-pvl-max-batched-tokens", str(args.pvl_max_batched_tokens),
                "--local-gpu", str(args.offload_gpu),
            ]
            if args.fallback_command and args.fallback_config:
                local_vllm_args += [
                    "--local-mineru-config", str(args.fallback_config),
                    "--local-mineru-command", args.fallback_command,
                    "--local-mineru-util", str(args.mineru_util),
                ]
                if args.mineru_on_demand:
                    local_vllm_args.append("--local-mineru-on-demand")
        else:
            pvl_srv = VllmServer(
                gpu=args.gpu, config=args.server_config, prefix=prefix,
                command=shlex.split(args.server_command), port=0,
                log_path=quality / f"_split_pvl.rank{args.rank}.log",
                reserve_mib=0, host=args.lan_host, util_cap=args.pvl_util,
            )
            live.append(pvl_srv)
            pvl_srv.start()
            pvl_url = pvl_srv.url

            if args.fallback_command and args.fallback_config:
                mineru_srv = VllmServer(
                    gpu=args.gpu, config=args.fallback_config, prefix=prefix,
                    command=shlex.split(args.fallback_command), port=0,
                    log_path=quality / f"_split_mineru.rank{args.rank}.log",
                    reserve_mib=0, host=args.lan_host, util_cap=args.mineru_util,
                )
                live.append(mineru_srv)
                mineru_srv.start()
                fallback_url = mineru_srv.url

        offload_env = json.loads(args.offload_env_json)
        wsl_args = json.loads(args.offload_wsl_args_json)
        worker_args = [
            "--gpu", str(args.offload_gpu),
            "--rank", str(args.rank),
            "--world-size", str(args.world_size),
            "--server-config", str(args.server_config),
            "--max-concurrency", str(args.max_concurrency),
            "--batch-pdfs", str(args.batch_pdfs),
            "--defer-flush-papers", str(args.defer_flush_papers),
            "--stall-seconds", str(args.stall_seconds),
        ]
        if args.min_avail_ram_mib > 0:
            worker_args += ["--min-avail-ram-mib", str(args.min_avail_ram_mib)]
        if args.recursive:
            worker_args.append("--recursive")
        if args.pipeline_config:
            worker_args += ["--pipeline-config", args.pipeline_config]

        remote_cmd = _build_remote_python_cmd(
            offload_python=args.offload_python,
            offload_worker=args.offload_worker,
            offload_env=offload_env,
            wsl_args=wsl_args,
            rel_input=rel_in,
            rel_output=rel_out,
            mount_remote=args.mount_remote,
            mount_src=str(args.mount_src.resolve()),
            mount_ssh_key=args.mount_ssh_key,
            pvl_url=pvl_url,
            fallback_url=fallback_url,
            fallback_model=args.fallback_model,
            local_vllm_args=local_vllm_args,
            worker_args=worker_args,
        )
        log.info("split_extract.launch offload=%s vllm_on_offload=%s pvl=%s mineru=%s todo=%d/%d",
                 args.offload_host, args.vllm_on_offload, pvl_url or "offload", fallback_url or "offload",
                 len(todo), len(shard))
        ssh_proc = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", args.offload_host, remote_cmd],
            stdin=subprocess.PIPE,
        )
        return ssh_proc.wait()
    finally:
        if ssh_proc is not None and ssh_proc.poll() is None:
            try:
                if ssh_proc.stdin:
                    ssh_proc.stdin.close()
            except OSError:
                pass
            try:
                ssh_proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                ssh_proc.terminate()
        for srv in reversed(live):
            srv.stop()


if __name__ == "__main__":
    sys.exit(main())
