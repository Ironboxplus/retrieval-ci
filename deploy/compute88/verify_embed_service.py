#!/usr/bin/env python3
"""Acceptance run of arc-vllm-embed.service on .88, to run on that host after the unit is installed and started.

    python3 deploy/compute88/verify_embed_service.py [--base-url http://127.0.0.1:18200] [--unit arc-vllm-embed.service]

Three checks, each printed with its evidence; the exit code is 0 only if all pass:

1. FP32 accumulation (torch's default; the user's decision of 2026-12-07, after the 4070 SUPER's FP32-accumulate
   tensor rate came back to full speed): the unit's Environment does not put scripts/remote_embed/fp16_accumulation
   on PYTHONPATH, and no process printed ``[fp16_accumulation] pid N: ...allow_fp16_accumulation=True`` since the
   unit's last start (that sitecustomize prints the line in every process that imports it).
2. the service serves the profile: ``vllm_client.check_service`` (directory names the profile's revision,
   ``max_model_len`` is the profile's).
3. the numbers: tests/test_vllm_client.py::test_vectors_match_the_stored_flagembedding_fp16_vectors run
   against this service (``EMBEDDING__SERVICE_URL``), i.e. the 48 stored production FlagEmbedding vectors of
   tests/fixtures/bge_m3_flagembedding_reference.json.gz: dense cos mean >= 0.9999 and min >= 0.998. The gate
   is that test's own; nothing is re-implemented here. The tokenizer comes from ``BGE_M3_PATH`` (the unit's
   model directory is used when the variable is unset).

Needs the repository's Python environment (pytest, numpy, httpx, transformers) on the host.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNIT = "arc-vllm-embed.service"
DEFAULT_BASE_URL = "http://127.0.0.1:18200"
DEFAULT_TOKENIZER_DIR = "/home/arc/retrival-4090-migration/.cache/modelscope/BAAI/bge-m3"
GATE_TEST = "tests/test_vllm_client.py::test_vectors_match_the_stored_flagembedding_fp16_vectors"
FP16_LINE = re.compile(
    r"\[fp16_accumulation\] pid (\d+): torch\.backends\.cuda\.matmul\.allow_fp16_accumulation=(True|False)")


def fp16_pids(log_text: str) -> dict[int, bool]:
    """The last printed value of every process that printed an ``[fp16_accumulation]`` line."""
    return {int(pid): value == "True" for pid, value in FP16_LINE.findall(log_text)}


def judge_accumulation(unit_environment: str, log_text: str) -> list[str]:
    """What keeps the service from running with FP32 accumulation, one sentence each; an empty list is a pass.

    ``unit_environment`` is ``systemctl show -p Environment --value`` of the unit, ``log_text`` its log since
    the last start."""
    problems = []
    if "fp16_accumulation" in unit_environment:
        problems.append("the unit's Environment puts scripts/remote_embed/fp16_accumulation on PYTHONPATH")
    turned_on = sorted(pid for pid, value in fp16_pids(log_text).items() if value)
    if turned_on:
        problems.append(f"pids {turned_on} printed allow_fp16_accumulation=True since the unit's last start")
    return problems


def numeric_gate_command(base_url: str) -> tuple[list[str], dict[str, str]]:
    env = {**os.environ, "EMBEDDING__SERVICE_URL": base_url, "HF_HUB_OFFLINE": "1", "NO_PROXY": "localhost,127.0.0.1"}
    if not env.get("BGE_M3_PATH") and Path(DEFAULT_TOKENIZER_DIR).is_dir():
        env["BGE_M3_PATH"] = DEFAULT_TOKENIZER_DIR
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", GATE_TEST], env


def numeric_gate_passed(returncode: int, output: str) -> bool:
    """A skip (the service was not running) is not a pass."""
    return returncode == 0 and " passed" in output and "skipped" not in output


def _run(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def _check_accumulation(unit: str) -> bool:
    main_pid = int(_run(["systemctl", "--user", "show", "-p", "MainPID", "--value", unit]).strip())
    since = _run(["systemctl", "--user", "show", "-p", "ActiveEnterTimestamp", "--value", unit]).strip()
    if main_pid == 0 or not since:
        print(f"FAIL accumulation: {unit} is not running")
        return False
    environment = _run(["systemctl", "--user", "show", "-p", "Environment", "--value", unit])
    log = _run(["journalctl", "--user", "-u", unit, "--since", since, "--no-pager", "-o", "cat"])
    problems = judge_accumulation(environment, log)
    print(f"accumulation: API pid {main_pid} since {since}; [fp16_accumulation] lines: {fp16_pids(log)}")
    for problem in problems:
        print(f"FAIL accumulation: {problem}")
    return not problems


def _check_service(base_url: str) -> bool:
    sys.path.insert(0, str(ROOT))
    from core.indexing.embedders import vllm_client
    from core.indexing.embedding_profile import get_profile

    try:
        entry = vllm_client.check_service(get_profile(), base_url)
    except vllm_client.ServiceError as exc:
        print(f"FAIL service: {exc}")
        return False
    print(f"service: root={entry.get('root')} max_model_len={entry.get('max_model_len')}")
    return True


def _check_numbers(base_url: str) -> bool:
    command, env = numeric_gate_command(base_url)
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    output = done.stdout + done.stderr
    passed = numeric_gate_passed(done.returncode, output)
    print(f"numbers: {'PASS' if passed else 'FAIL'}: {GATE_TEST}")
    print("\n".join(output.strip().splitlines()[-15:]))
    return passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", default=os.environ.get("EMBEDDING__SERVICE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--unit", default=DEFAULT_UNIT)
    args = parser.parse_args(argv)
    results = {"accumulation": _check_accumulation(args.unit), "service": _check_service(args.base_url)}
    if results["service"]:
        results["numbers"] = _check_numbers(args.base_url)
    print("RESULT " + " ".join(f"{name}={'ok' if ok else 'FAILED'}" for name, ok in results.items()))
    return 0 if results and all(results.values()) and len(results) == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
