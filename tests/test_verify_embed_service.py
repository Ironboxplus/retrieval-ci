"""deploy/compute88/verify_embed_service.py: the acceptance run of arc-vllm-embed.service on .88.

The accumulation check (FP32 since 2026-12-07) is tested on the unit Environment format and on the line
the real fp16 sitecustomize prints (a subprocess imports it, the way a service process would); the numeric
gate is not re-implemented: the script runs tests/test_vllm_client.py's own test against the service.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FP16_DIR = ROOT / "scripts" / "remote_embed" / "fp16_accumulation"


@pytest.fixture(scope="module")
def verify():
    spec = importlib.util.spec_from_file_location("verify_embed_service", ROOT / "deploy" / "compute88" / "verify_embed_service.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def real_sitecustomize_output() -> str:
    """What one Python process of the service prints: the real sitecustomize, imported at start-up."""
    done = subprocess.run([sys.executable, "-c", "pass"], capture_output=True, text=True, timeout=180,
                          env={**os.environ, "PYTHONPATH": str(FP16_DIR)})
    assert done.returncode == 0, done.stderr[-500:]
    return done.stderr


def test_the_real_sitecustomize_line_is_parsed(verify, real_sitecustomize_output):
    found = verify.fp16_pids(real_sitecustomize_output)
    assert len(found) == 1 and list(found.values()) == [True]


# The unit's Environment as `systemctl show -p Environment --value` prints it on .88 (2026-12-07).
FP32_UNIT_ENV = ("CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
                 "NO_PROXY=localhost,127.0.0.1 TOKENIZERS_PARALLELISM=false")


def test_an_fp32_unit_with_a_clean_log_passes(verify):
    log = "\n".join(["INFO vllm starting", "INFO loading weights", "INFO Application startup complete."])
    assert verify.judge_accumulation(FP32_UNIT_ENV, log) == []


def test_the_fp16_path_in_the_unit_and_a_process_that_turned_it_on_are_each_named(verify, real_sitecustomize_output):
    line = real_sitecustomize_output.strip().splitlines()[-1]
    engine = line.replace(f"pid {next(iter(verify.fp16_pids(line)))}:", "pid 4177:")
    old_env = FP32_UNIT_ENV + " PYTHONPATH=/home/arc/retrival-4090-migration/retrival/scripts/remote_embed/fp16_accumulation"

    assert any("Environment" in p for p in verify.judge_accumulation(old_env, "INFO nothing"))
    assert verify.judge_accumulation(FP32_UNIT_ENV, "INFO starting\n" + engine) == [
        "pids [4177] printed allow_fp16_accumulation=True since the unit's last start"]
    assert len(verify.judge_accumulation(old_env, engine)) == 2


def test_a_restart_in_the_log_uses_the_last_value_of_each_pid(verify):
    template = "[fp16_accumulation] pid {pid}: torch.backends.cuda.matmul.allow_fp16_accumulation={value}"
    log = "\n".join([template.format(pid=10, value=False), template.format(pid=10, value=True)])
    assert verify.fp16_pids(log) == {10: True}
    assert verify.judge_accumulation(FP32_UNIT_ENV, log)[0].startswith("pids [10]")
    turned_off = "\n".join([template.format(pid=10, value=True), template.format(pid=10, value=False)])
    assert verify.judge_accumulation(FP32_UNIT_ENV, turned_off) == []


def test_the_numeric_gate_is_the_client_test_pointed_at_the_service(verify):
    command, env = verify.numeric_gate_command("http://127.0.0.1:18200")
    assert command[-1] == "tests/test_vllm_client.py::test_vectors_match_the_stored_flagembedding_fp16_vectors"
    assert env["EMBEDDING__SERVICE_URL"] == "http://127.0.0.1:18200"
    # and that test exists with that name, so the script cannot point at nothing
    assert "def test_vectors_match_the_stored_flagembedding_fp16_vectors(" in (ROOT / "tests" / "test_vllm_client.py").read_text(encoding="utf-8")


def test_a_skipped_or_failed_gate_run_is_not_a_pass(verify):
    assert verify.numeric_gate_passed(0, "1 passed, 1 warning in 20.1s") is True
    assert verify.numeric_gate_passed(0, "1 skipped in 0.1s") is False       # the service was not running
    assert verify.numeric_gate_passed(1, "1 failed in 20.1s") is False
    assert verify.numeric_gate_passed(0, "") is False
