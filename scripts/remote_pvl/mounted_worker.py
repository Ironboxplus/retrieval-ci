#!/usr/bin/env python3
"""Run a PVL worker inside WSL against a temporary sshfs mount of the compute host (.88).

No PDFs or Markdown are copied onto the offload host: sshfs mounts the compute host's
corpus tree into a fresh empty directory under /tmp, translates the relative --input
and --output paths into that mount, runs pvl_worker.py, and always unmounts and removes
the mountpoint on exit or SIGTERM.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import shlex
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

PR_SET_PDEATHSIG = 1


def _die_with_parent() -> None:
    """In the child, before exec: SIGTERM if mounted_worker dies even by SIGKILL."""
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "remote_pvl"))


def _build_sshfs_cmd(mount_remote: str, mount_src: str, mountpoint: Path, ssh_key: str) -> list[str]:
    opts = [
        f"IdentityFile={ssh_key}",
        "BatchMode=yes",
        "StrictHostKeyChecking=no",
        "reconnect",
        "ServerAliveInterval=15",
        "ServerAliveCountMax=3",
        "workaround=rename",
        "auto_cache",
    ]
    return ["sshfs", "-o", ",".join(opts), f"{mount_remote}:{mount_src}", str(mountpoint)]


def _default_mount(cmd: list[str], _mountpoint: Path) -> None:
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"sshfs mount failed ({done.returncode}): {(done.stderr or done.stdout).strip()[:300]}")


def _default_unmount(mountpoint: Path) -> None:
    for cmd in (["fusermount", "-u", str(mountpoint)],
                ["fusermount", "-uz", str(mountpoint)],
                ["umount", "-l", str(mountpoint)]):
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0:
            return


def _extend_no_proxy(env: dict[str, str], worker_args: list[str]) -> None:
    hosts = {"127.0.0.1", "localhost"}
    for idx, tok in enumerate(worker_args):
        if tok in ("--server-url", "--fallback-url") and idx + 1 < len(worker_args):
            host = urlparse(worker_args[idx + 1]).hostname
            if host:
                hosts.add(host)
    for var in ("NO_PROXY", "no_proxy"):
        existing = [p.strip() for p in env.get(var, "").split(",") if p.strip()]
        env[var] = ",".join(dict.fromkeys([*existing, *sorted(hosts)]))


def run_mounted(
    *,
    mount_remote: str,
    mount_src: str,
    mount_ssh_key: str,
    rel_input: str,
    rel_output: str,
    worker_python: str,
    worker_script: str,
    worker_args: list[str],
    local_pvl_config: Optional[Path] = None,
    local_pvl_command: Optional[str] = None,
    local_pvl_util: float = 0.28,
    local_pvl_max_num_seqs: Optional[int] = None,
    local_pvl_max_batched_tokens: Optional[int] = None,
    local_mineru_config: Optional[Path] = None,
    local_mineru_command: Optional[str] = None,
    local_mineru_util: float = 0.24,
    local_mineru_on_demand: bool = False,
    local_gpu: int = 0,
    mount_base: Optional[Path] = None,
    mount_fn: Callable[[list[str], Path], None] = _default_mount,
    unmount_fn: Callable[[Path], None] = _default_unmount,
    run_fn: Optional[Callable[[list[str]], int]] = None,
) -> int:
    base = str(mount_base) if mount_base is not None else tempfile.gettempdir()
    mountpoint = Path(tempfile.mkdtemp(prefix="retrival-88-mnt-", dir=base))
    mounted = False
    live_servers = []
    active_proc: list[subprocess.Popen] = []

    def _handle_stop(signum, _frame):
        if active_proc:
            try:
                os.killpg(active_proc[0].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        else:
            raise SystemExit(128 + signum)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    if run_fn is None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, _handle_stop)
    try:
        mount_cmd = _build_sshfs_cmd(mount_remote, mount_src, mountpoint, mount_ssh_key)
        mount_fn(mount_cmd, mountpoint)
        mounted = True
        in_dir = mountpoint / rel_input.lstrip("/")
        out_dir = mountpoint / rel_output.lstrip("/")
        effective_args = list(worker_args)

        if local_pvl_command and local_pvl_config and local_mineru_on_demand:
            # Let pvl_worker itself own PVL vLLM + on-demand MinerU so PVL is cleanly stopped
            # before PP-FormulaNet and MinerU run — PVL and MinerU NEVER co-reside in 12 GB WSL RAM.
            effective_args += [
                "--server-command", local_pvl_command,
                "--server-util", str(local_pvl_util),
                "--server-reserve-mib", "0",
                "--server-prefix", "",
            ]
            if local_pvl_max_num_seqs:
                effective_args += ["--server-max-num-seqs", str(int(local_pvl_max_num_seqs))]
            if local_pvl_max_batched_tokens:
                effective_args += ["--server-max-batched-tokens", str(int(local_pvl_max_batched_tokens))]
        elif local_pvl_command and local_pvl_config and run_fn is None:
            from pvl_worker import VllmServer

            quality = out_dir / "_quality"
            quality.mkdir(parents=True, exist_ok=True)
            overrides = {}
            if local_pvl_max_num_seqs:
                overrides["max-num-seqs"] = int(local_pvl_max_num_seqs)
            if local_pvl_max_batched_tokens:
                overrides["max-num-batched-tokens"] = int(local_pvl_max_batched_tokens)
            pvl_srv = VllmServer(
                gpu=local_gpu, config=local_pvl_config, prefix=[],
                command=shlex.split(local_pvl_command), port=0,
                log_path=quality / "_arc99_pvl.rank0.log",
                reserve_mib=0, host="127.0.0.1", util_cap=local_pvl_util,
                config_overrides=overrides or None,
            )
            live_servers.append(pvl_srv)
            pvl_srv.start()
            effective_args += ["--server-url", pvl_srv.url]
            if local_mineru_command and local_mineru_config:
                mineru_srv = VllmServer(
                    gpu=local_gpu, config=local_mineru_config, prefix=[],
                    command=shlex.split(local_mineru_command), port=0,
                    log_path=quality / "_arc99_mineru.rank0.log",
                    reserve_mib=0, host="127.0.0.1", util_cap=local_mineru_util,
                )
                live_servers.append(mineru_srv)
                mineru_srv.start()
                effective_args += ["--fallback-url", mineru_srv.url]

        if local_mineru_command and local_mineru_config and local_mineru_on_demand:
            effective_args += [
                "--fallback-config", str(local_mineru_config),
                "--fallback-command", local_mineru_command,
                "--fallback-util", str(local_mineru_util),
                "--fallback-reserve-mib", "0",
            ]

        cmd = [worker_python, worker_script, "--input", str(in_dir), "--output", str(out_dir), *effective_args]
        if run_fn is not None:
            return run_fn(cmd)
        env = dict(os.environ)
        _extend_no_proxy(env, effective_args)
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("RETRIEVAL_OCR_CPU_THREADS", "8")
        if local_pvl_command:
            env.setdefault("RETRIEVAL_OCR_DEVICE", f"gpu:{local_gpu}")
        env.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        proc = subprocess.Popen(
            cmd, env=env, start_new_session=True,
            preexec_fn=_die_with_parent if sys.platform == "linux" else None,
        )
        active_proc.append(proc)
        try:
            return proc.wait()
        finally:
            # Always reap the whole worker process group (including grandchildren such as node check.mjs
            # even if pvl_worker exited via os._exit(143) before its children exited).
            for sig, wait_s in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 5.0)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=wait_s)
                except subprocess.TimeoutExpired:
                    continue
    finally:
        # Ignore further signals until servers are stopped and sshfs is unmounted cleanly.
        if run_fn is None:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        for srv in reversed(live_servers):
            try:
                srv.stop(grace_s=10.0)
            except Exception as exc:
                print(f"mounted_worker: vllm stop warning: {exc}", file=sys.stderr, flush=True)
        if mounted:
            try:
                unmount_fn(mountpoint)
            except Exception as exc:
                print(f"mounted_worker: unmount warning for {mountpoint}: {exc}", file=sys.stderr, flush=True)
        try:
            mountpoint.rmdir()
        except OSError:
            pass
        if run_fn is None:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", required=True, help="input path relative to --mount-src")
    parser.add_argument("--output", required=True, help="output path relative to --mount-src")
    parser.add_argument("--mount-remote", required=True, help="user@lan-ip for sshfs")
    parser.add_argument("--mount-src", required=True, help="remote directory on compute host to mount")
    parser.add_argument("--mount-ssh-key", required=True, help="private key path inside WSL")
    parser.add_argument("--inner-python", default=sys.executable)
    parser.add_argument("--inner-worker", default="scripts/remote_pvl/pvl_worker.py")
    parser.add_argument("--local-pvl-config", type=Path, default=None)
    parser.add_argument("--local-pvl-command", default=None)
    parser.add_argument("--local-pvl-util", type=float, default=0.28)
    parser.add_argument("--local-pvl-max-num-seqs", type=int, default=None)
    parser.add_argument("--local-pvl-max-batched-tokens", type=int, default=None)
    parser.add_argument("--local-mineru-config", type=Path, default=None)
    parser.add_argument("--local-mineru-command", default=None)
    parser.add_argument("--local-mineru-util", type=float, default=0.24)
    parser.add_argument("--local-mineru-on-demand", action="store_true")
    parser.add_argument("--local-gpu", type=int, default=0)
    args, rest = parser.parse_known_args(argv)
    return run_mounted(
        mount_remote=args.mount_remote,
        mount_src=args.mount_src,
        mount_ssh_key=args.mount_ssh_key,
        rel_input=args.input,
        rel_output=args.output,
        worker_python=args.inner_python,
        worker_script=args.inner_worker,
        worker_args=rest,
        local_pvl_config=args.local_pvl_config,
        local_pvl_command=args.local_pvl_command,
        local_pvl_util=args.local_pvl_util,
        local_pvl_max_num_seqs=args.local_pvl_max_num_seqs,
        local_pvl_max_batched_tokens=args.local_pvl_max_batched_tokens,
        local_mineru_config=args.local_mineru_config,
        local_mineru_command=args.local_mineru_command,
        local_mineru_util=args.local_mineru_util,
        local_mineru_on_demand=args.local_mineru_on_demand,
        local_gpu=args.local_gpu,
    )


if __name__ == "__main__":
    sys.exit(main())
