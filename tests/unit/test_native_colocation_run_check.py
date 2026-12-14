"""CPU admission tests for native vLLM 0.28 co-location run receipts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlsplit

import pytest
import yaml

from tests.comparison.calibration import check_groundtruth_run
from tests.comparison.calibration.build_canonical_trace_workload import build
from tests.comparison.calibration.pd_replay import canonical_workload
from tests.comparison.dp_placement_pp import vllm_replay

ROOT = Path(__file__).resolve().parents[2]
TRACE_SETTINGS = dict(seed=73, qps=4.0, num_formal_requests=4, num_warmup_requests=2,
                      prompt_min_tokens=8, prompt_max_tokens=16,
                      output_min_tokens=2, output_max_tokens=4, repetitions=2)
RUNTIME_VERSIONS = {"vllm": "0.28.0", "torch": "2.13.0+cu130",
                    "triton": "3.7.1", "flashinfer": "0.6.16.post3"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def git(path: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(path), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture(scope="module")
def pinned_harness(tmp_path_factory):
    harness = tmp_path_factory.mktemp("native_colocation_harness")
    shutil.copytree(ROOT / "tests/comparison", harness / "tests/comparison")
    git(harness, "init", "-b", "fixture-harness")
    git(harness, "config", "user.name", "CPU fixture")
    git(harness, "config", "user.email", "cpu-fixture@example.invalid")
    git(harness, "add", "tests/comparison")
    git(harness, "commit", "-m", "Pinned synthetic harness")
    return harness


def engine_config(*, kv_transfer: bool = False) -> dict:
    engine = {
        "vllm_version": "0.28.0",
        "native_reference": {
            "source_sha": vllm_replay.V028_SOURCE,
            "instrumentation_sha": "0123456789abcdef0123456789abcdef01234567",
            "image": vllm_replay.V028_IMAGE,
        },
        "load_format": "dummy",
        "skip_tokenizer_init": True,
        "moe_uniform_routing": False,
        "enable_return_routed_experts": False,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "enable_expert_parallel": False,
        "enforce_eager": False,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "block_size": 16,
        "dtype": "bfloat16",
        "max_num_batched_tokens": 2048,
        "max_num_seqs": 32,
        "max_model_len": 64,
        "gpu_memory_utilization": 0.9,
        "seed": 1,
    }
    if kv_transfer:
        engine["kv_transfer"] = {"connector": "unexpected"}
    return engine


def server_sample(engine: dict, engine_hash: str, model_dir: Path, run_dir: Path, index: int,
                  *, missing_launch: bool = False, host: str | None = None) -> dict:
    """Write server `index`'s launch record, unless it is missing, and return its replay instance."""
    endpoint = f"http://{host or engine.get('host', '127.0.0.1')}:800{index}"
    endpoint_parts = urlsplit(endpoint)
    launch_path = run_dir / f"run/server_{index:02d}/launch.json"
    server_dir = launch_path.parent
    server_dir.mkdir(parents=True, exist_ok=True)
    _, env_set = vllm_replay.server_env("clean", engine, server_dir, {})
    record = {
        "schema": "frontier.native_colocation_server_launch.v1",
        "index": index,
        "endpoint": endpoint,
        "host": endpoint_parts.hostname,
        "node": f"node{index}",
        "devices": ["0"],
        "server_command": vllm_replay.server_command(engine, model_dir, endpoint_parts.port),
        "server_env_set": env_set | {"CUDA_VISIBLE_DEVICES": "0"},
        "engine_config_sha256": engine_hash,
        "versions": RUNTIME_VERSIONS.copy(),
        "nvidia_smi": f"GPU 0: NVIDIA H800 (UUID: fixture-{index})\n",
    }
    if not missing_launch:
        write_json(launch_path, record)
    return {
        "index": index,
        "endpoint": endpoint,
        "lifecycle_owner": "external",
        "launch_record": f"run/server_{index:02d}/launch.json",
        "ready_after_launch_s": 0.25,
    }


def client_rows(request_ids: dict, workload: tuple, endpoints: list[str]) -> list[dict]:
    templates = request_ids["rows"]
    rule = workload[0]["repetitions"]["runtime_request_id_rule"]
    records = []
    for repeat in workload[0]["repetitions"]["repeat_indices"]:
        start = 1000.0 + repeat * 100.0
        for template in templates:
            server_index = template["frontier_request_id"] % len(endpoints)
            dispatch = start + template["arrived_at"]
            first = dispatch + 0.01
            last = first + (template["num_decode_tokens"] - 1) * 0.002
            records.append(template | {
                "template_request_id": template["request_id"],
                "request_id": rule.format(request_id=template["request_id"], repeat=repeat),
                "repeat": repeat,
                "segment": template["role"],
                "arrived_at": template["phase_arrived_at"],
                "trace_arrived_at": template["arrived_at"],
                "server_index": server_index,
                "server_endpoint": endpoints[server_index],
                "completion_url": endpoints[server_index] + "/v1/completions",
                "status": "completed",
                "http_status": 200,
                "validation_errors": [],
                "stream_done": True,
                "finish_reason": "length",
                "output_token_count": template["num_decode_tokens"],
                "usage": {
                    "prompt_tokens": template["num_prefill_tokens"],
                    "completion_tokens": template["num_decode_tokens"],
                    "total_tokens": template["num_prefill_tokens"] + template["num_decode_tokens"],
                },
                "dispatch_monotonic": dispatch,
                "dispatch_offset_s": dispatch - start,
                "send_lateness_s": 0.0,
                "first_token_monotonic": first,
                "last_token_monotonic": last,
                "ttft_ms": (first - dispatch) * 1000,
                "tpot_ms": (last - first) * 1000 / (template["num_decode_tokens"] - 1),
                "e2e_ms": (last - dispatch) * 1000,
            })
    return records


def idle_observations(records: list[dict], workload: tuple, server_count: int) -> dict:
    boundaries = []
    counts = [0] * server_count

    def sample(stamp: float) -> dict:
        return {
            "monotonic": stamp,
            "roles": {
                f"server{index:02d}": {
                    "lanes": {"0": {"num_requests_running": 0, "num_requests_waiting": 0,
                                     "kv_cache_usage_perc": 0}},
                    "completed_requests": counts[index],
                    "idle": True,
                }
                for index in range(server_count)
            },
            "errors": [],
        }

    boundaries.append({"boundary": "before_repeat01_warmup", "verified": True,
                       "observations": [sample(900.0)]})
    for repeat in workload[0]["repetitions"]["repeat_indices"]:
        current = [row for row in records if row["repeat"] == repeat]
        for row in current:
            counts[row["server_index"]] += 1
        latest = max(row["last_token_monotonic"] for row in current)
        boundaries.append({"boundary": f"after_repeat{repeat:02d}_formal", "verified": True,
                           "observations": [sample(latest + 1.0)]})
    return {
        "client_workload_verified": True,
        "observation_errors": [],
        "reference_admission": "UNVERIFIED",
        "repetitions": [{"repeat": repeat, "client_workload_verified": True,
                         "origin_monotonic": 1000.0 + repeat * 100.0}
                        for repeat in workload[0]["repetitions"]["repeat_indices"]],
        "idle_boundaries": boundaries,
        "servers": [{"index": index, "endpoint": f"http://127.0.0.1:800{index}", "warmup_count": 1}
                    for index in range(server_count)],
        "status": "CLIENT_WORKLOAD_VERIFIED",
    }


def make_case(root: Path, harness: Path, *, kv_transfer: bool = False,
              missing_launch_index: int | None = None, cold: str | None = None,
              trace_settings: dict | None = None, endpoint_hosts: tuple[str, ...] | None = None,
              bind_host: str | None = None) -> dict:
    trace_dir = root / "inputs/trace"
    build(trace_dir, **(TRACE_SETTINGS if trace_settings is None else trace_settings))
    request_ids = json.loads((trace_dir / "request_ids.json").read_text())
    workload = canonical_workload(trace_dir)
    engine = engine_config(kv_transfer=kv_transfer)
    if bind_host is not None:
        engine["host"] = bind_host
    engine_path = root / "inputs/engine.json"
    write_json(engine_path, engine)
    model_dir = root / "model"
    model_dir.mkdir(parents=True)
    write_json(model_dir / "config.json", {"architectures": ["LlamaForCausalLM"], "vocab_size": 32768})
    execution_config = {
        "mode": "clean",
        "run_tag": "synthetic",
        "engine": engine,
        "model_dir": str(model_dir.resolve()),
        "model_hashes": {"config.json": digest(model_dir / "config.json")},
    }
    execution_path = root / "inputs/native_config.json"
    write_json(execution_path, execution_config)
    case = {
        "case_id": "native-colocation-synthetic",
        "run_generation": "fixture-generation",
        "topology": {"frontier": {"sys_arch": "co-location"}},
    }
    (root / "manifest.yaml").write_text(yaml.safe_dump(case), encoding="utf-8")
    run_dir = root / "runs/groundtruth_clean/synthetic"
    (run_dir / "run").mkdir(parents=True)
    engine_hash = digest(engine_path)
    instances = {str(index): server_sample(engine, engine_hash, model_dir, run_dir, index,
                                           missing_launch=missing_launch_index == index,
                                           host=endpoint_hosts[index] if endpoint_hosts else None)
                 for index in range(2)}
    endpoints = [instance["endpoint"] for instance in instances.values()]
    records = client_rows(request_ids, workload, endpoints)
    if cold == "class":
        # Corrupt completed replay placement while keeping the canonical trace valid.
        classes = trace_settings["warmup_prompt_length_classes"]
        for row in records:
            if (row["segment"] == "warmup" and row["server_index"] == 0
                    and row["num_prefill_tokens"] >= classes[-1]["min"]):
                row["server_index"] = 1
                row["server_endpoint"] = endpoints[1]
                row["completion_url"] = endpoints[1] + "/v1/completions"
    if cold == "warmup":
        records.remove(next(row for row in records if row["repeat"] == 1
                            and row["server_index"] == 0 and row["segment"] == "warmup"))
    repetitions = idle_observations(records, workload, len(instances))
    for server, endpoint in zip(repetitions["servers"], endpoints):
        server["endpoint"] = endpoint
    if trace_settings is not None and "warmup_prompt_length_classes" in trace_settings:
        classes = trace_settings["warmup_prompt_length_classes"]
        for repetition in repetitions["repetitions"]:
            repetition["warmup_class_coverage"] = [
                {"server_index": index, "class_counts": [sum(
                    row["repeat"] == repetition["repeat"] and row["segment"] == "warmup"
                    and row["server_index"] == index
                    and bounds["min"] <= row["num_prefill_tokens"] < bounds["max"] + int(bounds["max_inclusive"])
                    for row in records) for bounds in classes]}
                for index in range(len(instances))]
    if cold == "readiness":
        instances["0"].pop("ready_after_launch_s")
    summary = {
        "mode": "clean",
        "vllm_version": "0.28.0",
        "engine_config": engine,
        "engine_config_sha256": engine_hash,
        "replica_count": len(instances),
        "instances": instances,
        "status": 0,
        "canonical_repetitions": repetitions,
        "num_requests": len(records),
        "failed_request_ids": [],
    }
    native_run = run_dir / "run"
    write_json(native_run / "replay_summary.json", summary)
    write_json(native_run / "canonical_repetitions.json", repetitions)
    (native_run / "client_requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    write_json(run_dir / "replay_finished.json", {"returncode": 0})

    resources = {
        "gpus": 2,
        "gpu_type": "H800",
        "replica": 2,
        "gpu": 1,
        "charged_group": "codesign",
        "image": vllm_replay.V028_IMAGE,
    }
    input_hashes = {
        "manifest.yaml": digest(root / "manifest.yaml"),
        "inputs/engine.json": digest(engine_path),
        "inputs/native_config.json": digest(execution_path),
        str(model_dir / "config.json"): digest(model_dir / "config.json"),
    }
    input_hashes.update({f"inputs/trace/{name}": digest(path)
                         for name, path in ((p.name, p) for p in trace_dir.iterdir() if p.is_file())})
    harness_files = sorted((harness / "tests/comparison").rglob("*.py"))
    run_manifest = {
        "case_id": case["case_id"],
        "run_tag": "synthetic",
        "run_generation": case["run_generation"],
        "mode": "clean",
        "written_before_launch_utc": "2026-01-01T00:00:00Z",
        "authorization": "CPU synthetic fixture",
        "schema": "frontier.native_colocation_run.v1",
        "harness_worktree": str(harness),
        "harness_commit": git(harness, "rev-parse", "HEAD"),
        "harness_branch": git(harness, "branch", "--show-current"),
        "harness_tree_dirty_paths": [],
        "harness_sha256": {str(path.relative_to(harness)): digest(path) for path in harness_files},
        "engine_config": "inputs/engine.json",
        "execution_config": "inputs/native_config.json",
        "trace_dir": "inputs/trace",
        "inputs_sha256": input_hashes,
        "resources": resources,
    }
    run_manifest_path = run_dir / "run_manifest.json"
    write_json(run_manifest_path, run_manifest)
    os.utime(run_manifest_path, ns=(1, 1))
    launcher = {
        "rjob_name": "fixture-job",
        "run_generation": case["run_generation"],
        "run_manifest_sha256": digest(run_manifest_path),
        "execution_config_sha256": digest(execution_path),
        "recorded_at_utc": "2026-01-01T00:00:01Z",
    }
    write_json(run_dir / "launcher_receipt.json", launcher)
    replicas = []
    for index, host in enumerate(("node0", "node1")):
        replicas.append({
            "name": f"fixture-{index}",
            "node": host,
            "host_ip": (endpoint_hosts[index] if endpoint_hosts else "127.0.0.1"),
            "phase": "Succeeded",
            "containers": [{
                "state": {"terminated": {"exitCode": 0}},
                "restartCount": 0,
                "imageID": resources["image"],
            }],
        })
    receipt = {
        "job": "fixture-job",
        "creator": "i-fengyicheng",
        "charged_group": resources["charged_group"],
        "status": {"phase": "Succeeded", "finishTime": "2026-01-02T00:00:00Z"},
        "tasks": {"default": {"replicas": resources["replica"],
                                "resources": [{"limits": {"nvidia.com/gpu": str(resources["gpu"])}}
                                              for _ in range(resources["replica"])]}},
        "replicas": replicas,
    }
    write_json(run_dir / "platform_terminal_receipt.json", receipt)
    return {
        "case_dir": root,
        "run_dir": run_dir,
        "run_manifest": run_manifest,
        "run_manifest_path": run_manifest_path,
        "request_ids": request_ids,
        "workload": workload,
        "engine": engine,
        "records": records,
        "instances": instances,
        "harness": harness,
    }


def run_check(case: dict, monkeypatch, *, main: bool = False) -> tuple[int | None, dict]:
    checker = check_groundtruth_run
    if main:
        monkeypatch.setattr(checker.sys, "argv", ["check_groundtruth_run.py",
                                                  str(case["case_dir"]), "synthetic", "clean"])
        result = checker.main()
        receipt = json.loads((case["case_dir"] / "analysis/run_check_status.groundtruth_clean.json").read_text())
        return result, receipt["runs"]["synthetic"]
    return None, checker.check(case["case_dir"], "synthetic", "clean")


def test_colocation_run_check_accepts_pinned_native_server_evidence(tmp_path, pinned_harness, monkeypatch):
    fixture = make_case(tmp_path / "case", pinned_harness)
    _, result = run_check(fixture, monkeypatch)

    assert result["status"] == "PASS", result["checks"]
    assert result["run_manifest"] == "runs/groundtruth_clean/synthetic/run_manifest.json"
    assert all(value.startswith("PASS") for value in result["checks"].values())


@pytest.mark.parametrize("fault", [
    "wrong_image",
    "unexpected_client_keepalive",
    "unexpected_second_client",
    "dirty_harness",
    "unequal_engine_arguments",
    "kv_transfer",
    "missing_server_launch",
    "placement_mismatch",
    "cold_warmup",
    "cold_readiness",
    "wrong_node",
    "device_overlap",
    "endpoint_host_mismatch",
])
def test_colocation_run_check_rejects_invalid_native_server_evidence(
        tmp_path, pinned_harness, monkeypatch, fault):
    options = {}
    if fault == "kv_transfer":
        options["kv_transfer"] = True
    if fault == "missing_server_launch":
        options["missing_launch_index"] = 1
    if fault == "cold_warmup":
        options["cold"] = "warmup"
    if fault == "cold_readiness":
        options["cold"] = "readiness"
    fixture = make_case(tmp_path / "case", pinned_harness, **options)

    if fault == "unexpected_client_keepalive":
        path = fixture["run_dir"] / "run/replay_summary.json"
        write_json(path, json.loads(path.read_text()) | {"client_keepalive_timeout_s": 1.0})
        _, result = run_check(fixture, monkeypatch)
        assert "keepalive timeout" in result["checks"]["requests_and_replay"]
    elif fault == "unexpected_second_client":
        path = fixture["run_dir"] / "run/replay_summary.json"
        write_json(path, json.loads(path.read_text()) | {"client_processes": 2})
        _, result = run_check(fixture, monkeypatch)
        assert "client process count" in result["checks"]["requests_and_replay"]
    elif fault == "wrong_image":
        wrong_image = "vllm-openai@sha256:" + "0" * 64
        run_manifest = json.loads(fixture["run_manifest_path"].read_text())
        run_manifest["resources"]["image"] = wrong_image
        write_json(fixture["run_manifest_path"], run_manifest)
        fixture["run_manifest"] = run_manifest
        os.utime(fixture["run_manifest_path"], ns=(1, 1))
        launcher_path = fixture["run_dir"] / "launcher_receipt.json"
        launcher = json.loads(launcher_path.read_text())
        launcher["run_manifest_sha256"] = digest(fixture["run_manifest_path"])
        write_json(launcher_path, launcher)
        platform_path = fixture["run_dir"] / "platform_terminal_receipt.json"
        platform = json.loads(platform_path.read_text())
        for replica in platform["replicas"]:
            for container in replica["containers"]:
                container["imageID"] = wrong_image
        write_json(platform_path, platform)
        _, result = run_check(fixture, monkeypatch)
    elif fault == "dirty_harness":
        module = pinned_harness / "tests/comparison/calibration/colocation_replay.py"
        content = module.read_bytes()
        module.write_bytes(content + b"\n")
        try:
            _, result = run_check(fixture, monkeypatch)
        finally:
            module.write_bytes(content)
    elif fault == "unequal_engine_arguments":
        launch_path = fixture["run_dir"] / "run/server_01/launch.json"
        launch = json.loads(launch_path.read_text())
        index = launch["server_command"].index("--max-num-seqs") + 1
        launch["server_command"][index] = "31"
        write_json(launch_path, launch)
        _, result = run_check(fixture, monkeypatch)
    elif fault == "wrong_node":
        launch_path = fixture["run_dir"] / "run/server_01/launch.json"
        launch = json.loads(launch_path.read_text())
        launch["node"] = "unexpected-node"
        write_json(launch_path, launch)
        _, result = run_check(fixture, monkeypatch)
    elif fault == "device_overlap":
        launch_path = fixture["run_dir"] / "run/server_01/launch.json"
        launch = json.loads(launch_path.read_text())
        launch["node"] = "node0"
        node_inventory_path = fixture["run_dir"] / "run/server_00/launch.json"
        launch["nvidia_smi"] = json.loads(node_inventory_path.read_text())["nvidia_smi"]
        write_json(launch_path, launch)
        _, result = run_check(fixture, monkeypatch)
    elif fault == "endpoint_host_mismatch":
        launch_path = fixture["run_dir"] / "run/server_01/launch.json"
        launch = json.loads(launch_path.read_text())
        launch["host"] = "different-host"
        write_json(launch_path, launch)
        _, result = run_check(fixture, monkeypatch)
    elif fault == "placement_mismatch":
        formal = next(row for row in fixture["records"] if row["segment"] == "formal")
        formal["server_index"] = 1 - formal["server_index"]
        (fixture["run_dir"] / "run/client_requests.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in fixture["records"]), encoding="utf-8")
        _, result = run_check(fixture, monkeypatch)
    else:
        _, result = run_check(fixture, monkeypatch)

    assert result["status"] == "FAIL", result["checks"]
    assert any(value.startswith("FAIL") for value in result["checks"].values())
    failing_check = {
        "unexpected_client_keepalive": "requests_and_replay",
        "unexpected_second_client": "requests_and_replay",
        "wrong_image": "server_launch_records",
        "dirty_harness": "harness_pinned_and_client_rows",
        "unequal_engine_arguments": "harness_pinned_and_client_rows",
        "kv_transfer": "server_launch_records",
        "missing_server_launch": "harness_pinned_and_client_rows",
        "placement_mismatch": "request_placement",
        "cold_warmup": "warm_servers",
        "cold_readiness": "warm_servers",
        "wrong_node": "terminal_status",
        "device_overlap": "server_launch_records",
        "endpoint_host_mismatch": "server_launch_records",
    }[fault]
    assert result["checks"][failing_check].startswith("FAIL"), result["checks"]
    if fault == "missing_server_launch":
        assert "server 1" in result["checks"]["server_launch_records"]
        assert "server_01" in result["checks"]["harness_pinned_and_client_rows"]


def write_frontier_run(path: Path, request_ids: dict) -> None:
    metrics_dir = path / "metrics"
    metrics_dir.mkdir(parents=True)
    write_json(metrics_dir / "config.json", {"fixture": True})
    rows = []
    for template in request_ids["rows"]:
        if template["role"] != "formal":
            continue
        arrival = template["arrived_at"]
        rows.append({
            "event_type": "request_completion",
            "request_id": str(template["frontier_request_id"]),
            "arrived_at": arrival,
            "first_decode_token_completed_at": arrival + 0.1,
            "completed_at": arrival + 0.5,
            "num_prefill_tokens": template["num_prefill_tokens"],
            "num_decode_tokens": template["num_decode_tokens"],
            "ttft_ms": 100.0,
        })
    (metrics_dir / "metrics_ground_truth.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def run_gate_normalize(fixture: dict, artifacts_root: Path, label: str) -> dict:
    trace_source = fixture["case_dir"] / "inputs/trace"
    trace_target = artifacts_root / f"{label}-trace"
    shutil.copytree(trace_source, trace_target)
    cell = {
        "cell_id": f"synthetic/{label}",
        "case_id": "native-colocation-synthetic",
        "status": "claimed",
        "gate": "client",
        "trace": {
            "request_ids": {"path": f"{label}-trace/request_ids.json",
                             "sha256": digest(trace_target / "request_ids.json")},
            "workload": {"path": f"{label}-trace/manifest.json",
                         "sha256": digest(trace_target / "manifest.json")},
        },
        "run_check": {
            "path": f"{fixture['case_dir'].name}/analysis/run_check_status.groundtruth_clean.json",
            "sha256": digest(fixture["case_dir"] / "analysis/run_check_status.groundtruth_clean.json"),
        },
    }
    matrix = {
        "cells": [cell],
        "cases": {"native-colocation-synthetic": {"native_client_source": "vllm028"}},
    }
    matrix_path = artifacts_root / f"{label}-matrix.json"
    write_json(matrix_path, matrix)
    frontier_dir = artifacts_root / f"{label}-frontier"
    write_frontier_run(frontier_dir, fixture["request_ids"])
    output_dir = artifacts_root / f"{label}-normalized"
    result = subprocess.run([
        sys.executable,
        str(ROOT / "tests/comparison/e2e_gate/run_gate.py"),
        "normalize",
        "--cell", cell["cell_id"],
        "--matrix", str(matrix_path),
        "--artifacts-root", str(artifacts_root),
        "--vllm-run-dir", str(fixture["run_dir"]),
        "--frontier-run", f"baseline={frontier_dir}",
        "--output-dir", str(output_dir),
    ], cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)), text=True,
       capture_output=True, timeout=60)
    assert result.returncode == 0, (
        f"run_gate.py normalize failed: stdout={result.stdout!r}; stderr={result.stderr!r}")
    return json.loads((output_dir / "sample.json").read_text())


def test_normalize_reads_the_real_colocation_check_receipt_and_rejects_failure(
        tmp_path, pinned_harness, monkeypatch):
    passing = make_case(tmp_path / "passing", pinned_harness)
    returncode, pass_result = run_check(passing, monkeypatch, main=True)
    assert returncode == 0
    assert pass_result["status"] == "PASS"
    admitted = run_gate_normalize(passing, tmp_path, "passing")
    assert admitted["reference_admission"] == {"synthetic": "PASS"}

    failing = make_case(tmp_path / "failing", pinned_harness, cold="readiness")
    returncode, fail_result = run_check(failing, monkeypatch, main=True)
    assert returncode == 1
    assert fail_result["status"] == "FAIL"
    denied = run_gate_normalize(failing, tmp_path, "failing")
    assert denied["reference_admission"] == {"synthetic": "UNVERIFIED"}
    assert denied["reference_evidence"]["synthetic"]["reasons"]


@pytest.mark.parametrize("lag", [-0.85, 0.02])
def test_colocation_run_check_enforces_trace_schedule(tmp_path, pinned_harness, monkeypatch, lag):
    fixture = make_case(tmp_path / "case", pinned_harness)
    for row in fixture["records"]:
        origin = 1000.0 + row["repeat"] * 100.0
        for key in ("dispatch_monotonic", "first_token_monotonic", "last_token_monotonic"):
            row[key] += lag
        row["dispatch_offset_s"] = row["dispatch_monotonic"] - origin
        row["send_lateness_s"] = row["dispatch_monotonic"] - (origin + row["trace_arrived_at"])
    (fixture["run_dir"] / "run/client_requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in fixture["records"]), encoding="utf-8")
    _, result = run_check(fixture, monkeypatch)
    assert result["status"] == ("PASS" if lag >= 0 else "FAIL"), result["checks"]
    if lag < 0:
        assert result["checks"]["harness_pinned_and_client_rows"].startswith("FAIL")
