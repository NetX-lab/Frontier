"""Exercise version settings through the public dummy architecture examples."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from frontier.config.vllm_versions import VLLM_VERSIONS
from tests.unit.test_examples_dummy_run_matrix import CASES

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "examples/architecture/run_dummy_smoke_matrix.sh"
VERSIONS = ("v0.28.0", "step-5-preview")
SETTINGS = (
    ("decode_cuda_graph_mode", "full_and_piecewise", "--decode_cuda_graph_mode",
     ("co-location/offline/dense_model_basic.sh", "co-location/online/moe_model_basic_online.sh")),
    ("moe_all2all_backend", "allgather_reducescatter", "--replica_config_moe_all2all_backend",
     ("co-location/offline/moe_model_basic.sh", "pdd/online/moe_model_basic_online.sh")),
    ("kv_connector", "nixl", "--analytical_kv_cache_transfer_config_kv_connector",
     ("pdd/offline/moe_model_basic.sh", "pdd/online/dense_model_basic_online.sh")),
)
ROWS = [(version, case, None, None, None) for version in VERSIONS for case in CASES]
ROWS += [(version, case, name, value, flag) for version in VERSIONS
         for name, value, flag, cases in SETTINGS[:2] for case in cases]
ROWS += [("v0.10.2", case, name, value, flag) for name, value, flag, cases in SETTINGS for case in cases]


@pytest.mark.parametrize(
    "version,case,name,value,flag", ROWS,
    ids=[f"{version}/{case}/{name or 'default'}" for version, case, name, _, _ in ROWS],
)
def test_vllm_version_smoke_matrix(tmp_path, version, case, name, value, flag):
    output = tmp_path / "metrics"
    environment = dict(
        os.environ,
        PYTHON_BIN=sys.executable,
        PYTHONPATH=str(REPO_ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        WANDB_DISABLED="true",
        VIDUR_DISABLE_WANDB="1",
        CASE_FILTER=case,
        METRICS_OUTPUT_DIR=str(output),
        NUM_REQUESTS="2",
        PREFILL_TOKENS="8",
        DECODE_TOKENS="2",
        QPS="1.0",
    )
    command = ["bash", str(SCRIPT), "--", "--vllm_version", version,
               "--metrics_config_cache_dir", str(tmp_path / "cache")]
    if flag is not None:
        command += [flag, value]
    result = subprocess.run(command, cwd=REPO_ROOT, env=environment,
                            text=True, capture_output=True, timeout=120)
    diagnostic = result.stdout + result.stderr
    allowed = name is None or value in VLLM_VERSIONS[version].settings[name].allowed
    if not allowed:
        assert result.returncode != 0, diagnostic
        assert f"{name}={value!r} is not available in vLLM {version}" in diagnostic
        return
    assert result.returncode == 0, diagnostic
    assert f"Running dummy smoke case: {case}" in result.stdout
    metrics_files = list(output.rglob("request_metrics.csv"))
    assert len(metrics_files) == 1, diagnostic
    with metrics_files[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == int(environment["NUM_REQUESTS"])
    assert len({row["Request Id"] for row in rows}) == len(rows)
    config = json.loads(metrics_files[0].with_name("config.json").read_text())
    assert config["vllm_version"] == version
    if name == "decode_cuda_graph_mode":
        assert config[name] == value
    elif name == "moe_all2all_backend":
        assert config["cluster_config"]["replica_config"][name] == value
