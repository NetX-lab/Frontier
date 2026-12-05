#!/usr/bin/env python3
"""Prepare and run one-node native vLLM 0.28.0 co-location jobs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
CALIBRATION_DIR = REPO_ROOT / "tests/comparison/calibration"
DP_REPLAY_DIR = REPO_ROOT / "tests/comparison/dp_placement_pp"
SCHEMA = "frontier.native_colocation_job.v1"

sys.path[:0] = [str(REPO_ROOT), str(CALIBRATION_DIR), str(DP_REPLAY_DIR)]
from build_canonical_trace_workload import build as build_trace  # noqa: E402
from vllm_replay import V028_IMAGE  # noqa: E402

LAYOUTS = {
    "llama3.1-8b": {
        "llama-8x-tp1": {"servers": 8, "tensor_parallel_size": 1, "expert_parallel_size": 1},
        "llama-4x-tp2": {"servers": 4, "tensor_parallel_size": 2, "expert_parallel_size": 1},
        "llama-2x-tp4": {"servers": 2, "tensor_parallel_size": 4, "expert_parallel_size": 1},
    },
    "qwen3-a3b-30b-moe": {
        "qwen3-4x-tp2-ep2": {"servers": 4, "tensor_parallel_size": 2, "expert_parallel_size": 2},
        "qwen3-2x-tp4-ep4": {"servers": 2, "tensor_parallel_size": 4, "expert_parallel_size": 4},
        "qwen3-1x-tp8-ep8": {"servers": 1, "tensor_parallel_size": 8, "expert_parallel_size": 8},
    },
}

RUN_CHECK_FILES = (
    "tests/comparison/calibration/client_metrics.py",
    "tests/comparison/calibration/colocation_replay.py",
    "tests/comparison/calibration/pd_replay.py",
    "tests/comparison/calibration/pd_metrics.py",
    "tests/comparison/calibration/pd_proxy.py",
    "tests/comparison/calibration/e2e_metrics_gap.py",
    "tests/comparison/dp_placement_pp/vllm_replay.py",
)
RUNNER_FILES = (
    "tests/comparison/calibration/build_canonical_trace_workload.py",
    "tests/comparison/calibration/native_colocation_launcher.py",
    "tests/integration/v028_h800/submit_t07.py",
)
TRACE_FILES = ("trace.csv", "request_ids.json", "warmup_pool.csv", "manifest.json", "SHA256SUMS")


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, value: Any, *, exclusive: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "x" if exclusive else "w"
    with path.open(mode, encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def harness_identity(root: Path) -> dict[str, Any]:
    """Require the checked-out harness and launcher to match a clean committed tree."""
    root = root.resolve()
    commit = git(root, "rev-parse", "HEAD")
    branch = git(root, "branch", "--show-current")
    dirty = git(root, "status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise ValueError(f"Commit the actual native harness before launch; tree is dirty: {dirty.splitlines()[:8]}")
    hashes = {}
    for name in RUN_CHECK_FILES + RUNNER_FILES:
        path = root / name
        if not path.is_file():
            raise ValueError(f"Pinned harness file is missing: {name}")
        committed = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), "show", f"{commit}:{name}"],
            check=True, capture_output=True,
        ).stdout
        actual = sha256_file(path)
        if sha256_bytes(committed) != actual:
            raise ValueError(f"Harness file differs from committed source: {name}")
        hashes[name] = actual
    return {"root": str(root), "commit": commit, "branch": branch,
            "dirty_paths": [], "sha256": hashes}


def run_tags(config: dict[str, Any]) -> list[tuple[str, float]]:
    base = config["run_tag"]
    qps_values = config["workload"]["qps_values"]
    if config["run_kind"] == "clean-repeats":
        return [(base, float(qps_values[0]))]
    return [(f"{base}-sizing-{index:02d}", float(qps))
            for index, qps in enumerate(qps_values, start=1)]


def validate_job_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("schema") != SCHEMA:
        raise ValueError(f"Expected {SCHEMA} job configuration")
    model, layout_name, run_kind = config.get("model"), config.get("layout"), config.get("run_kind")
    if model not in LAYOUTS or layout_name not in LAYOUTS[model]:
        raise ValueError("Model/layout must name a supported one-node layout")
    if run_kind not in ("sizing", "clean-repeats"):
        raise ValueError("run_kind must be sizing or clean-repeats")
    for key in ("run_tag", "case_id", "run_generation", "authorization"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    if Path(config["run_tag"]).name != config["run_tag"] or config["run_tag"] in (".", ".."):
        raise ValueError("run_tag must be a single path component")
    if not isinstance(config.get("harness_worktree"), str) or not Path(config["harness_worktree"]).is_absolute():
        raise ValueError("harness_worktree must be an absolute path")
    for key in ("run_root", "cloud_output_path", "model_config", "engine_config"):
        if not isinstance(config.get(key), str) or not Path(config[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    resources = config.get("resources")
    required_resources = ("image", "gpus", "gpu", "gpu_type", "replica", "charged_group", "cpu", "mem_gb")
    if not isinstance(resources, dict) or any(name not in resources for name in required_resources):
        raise ValueError(f"resources must provide {', '.join(required_resources)}")
    if (resources["image"] != V028_IMAGE or resources["gpu_type"] != "H800"
            or resources["charged_group"] != "codesign" or resources["replica"] != 1
            or resources["gpu"] != 8 or resources["gpus"] != 8
            or type(resources["cpu"]) is not int or resources["cpu"] <= 0
            or type(resources["mem_gb"]) is not int or resources["mem_gb"] <= 0):
        raise ValueError("resources must describe one eight-GPU H800 replica on codesign with the pinned image")
    workload = config.get("workload")
    required_ints = ("seed", "num_formal_requests", "num_warmup_requests", "prompt_min_tokens",
                     "prompt_max_tokens", "output_min_tokens", "output_max_tokens", "repetitions")
    if not isinstance(workload, dict) or any(type(workload.get(name)) is not int for name in required_ints):
        raise ValueError("workload must provide integer seed, request counts, token bounds and repetitions")
    if (workload["num_formal_requests"] <= 0 or workload["num_warmup_requests"] <= 0
            or workload["repetitions"] <= 0 or workload["prompt_min_tokens"] <= 0
            or workload["prompt_max_tokens"] < workload["prompt_min_tokens"]
            or workload["output_min_tokens"] <= 1
            or workload["output_max_tokens"] < workload["output_min_tokens"]):
        raise ValueError("workload request counts, token bounds or repetitions are invalid")
    qps_values = workload.get("qps_values")
    if (not isinstance(qps_values, list) or not qps_values
            or any(type(value) not in (int, float) or value <= 0 for value in qps_values)):
        raise ValueError("workload.qps_values must contain positive request rates")
    if run_kind == "sizing":
        if len(qps_values) < 2 or qps_values != sorted(qps_values) or len(set(qps_values)) != len(qps_values):
            raise ValueError("Sizing requires at least two strictly increasing qps_values")
        fraction = workload.get("minimum_delivery_fraction")
        if type(fraction) not in (int, float) or not 0 < fraction <= 1:
            raise ValueError("Sizing requires an explicit minimum_delivery_fraction in (0, 1]")
    elif len(qps_values) != 1:
        raise ValueError("clean-repeats requires exactly one qps_value")
    layout = LAYOUTS[model][layout_name]
    for key in ("model_config", "engine_config"):
        if not Path(config[key]).is_file():
            raise ValueError(f"Required input file does not exist: {config[key]}")
    engine = json.loads(Path(config["engine_config"]).read_text(encoding="utf-8"))
    model_config = json.loads(Path(config["model_config"]).read_text(encoding="utf-8"))
    expected_architecture = {"llama3.1-8b": "LlamaForCausalLM",
                             "qwen3-a3b-30b-moe": "Qwen3MoeForCausalLM"}[model]
    if model_config.get("architectures") != [expected_architecture]:
        raise ValueError(f"{model} model config must declare {expected_architecture}")
    if (engine.get("vllm_version") != "0.28.0" or engine.get("native_reference", {}).get("image") != V028_IMAGE
            or engine.get("load_format") != "dummy" or engine.get("enable_prefix_caching") is not False
            or engine.get("tensor_parallel_size") != layout["tensor_parallel_size"]
            or engine.get("pipeline_parallel_size") != 1 or engine.get("data_parallel_size") != 1
            or engine.get("enable_expert_parallel") != (layout["expert_parallel_size"] > 1)):
        raise ValueError("Engine config does not match the pinned v0.28.0 clean layout contract")
    return layout | {"name": layout_name, "model": model, "engine": engine,
                     "model_config": model_config}


def _case_manifest(case_id: str, run_generation: str, model: str, layout: str) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "run_generation": run_generation,
        "model": model,
        "layout": layout,
        "topology": {"frontier": {"sys_arch": "co-location"}},
    }


def _trace_settings(workload: dict[str, Any], qps: float) -> dict[str, Any]:
    return {key: workload[key] for key in (
        "seed", "num_formal_requests", "num_warmup_requests", "prompt_min_tokens",
        "prompt_max_tokens", "output_min_tokens", "output_max_tokens", "repetitions",
    )} | {"qps": qps}


def prepare_job(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Freeze traces, configs, manifest and hashes before submitting the RJob."""
    layout = validate_job_config(config)
    harness = harness_identity(Path(config["harness_worktree"]))
    run_root = Path(config["run_root"]).resolve()
    model_source = Path(config["model_config"]).resolve()
    engine_source = Path(config["engine_config"]).resolve()
    model_assets = json.loads(model_source.read_text(encoding="utf-8"))
    contexts = []
    for index, (tag, qps) in enumerate(run_tags(config), start=1):
        case_dir = run_root / tag
        case_dir.mkdir(parents=True, exist_ok=False)
        (case_dir / "inputs/trace").mkdir(parents=True)
        model_dir = case_dir / "model"
        model_dir.mkdir()
        model_config_path = model_dir / "config.json"
        shutil.copyfile(model_source, model_config_path)
        execution_config_path = case_dir / "inputs/native_config.json"
        engine_path = case_dir / "inputs/engine.json"
        submission_path = case_dir / "inputs/submission.json"
        shutil.copyfile(engine_source, engine_path)
        execution_config = {
            "mode": "clean",
            "run_tag": tag,
            "model": config["model"],
            "layout": config["layout"],
            "run_kind": config["run_kind"],
            "qps": qps,
            "engine": json.loads(engine_path.read_text(encoding="utf-8")),
            "model_dir": str(model_dir.resolve()),
            "model_hashes": {"config.json": sha256_file(model_config_path)},
            "expected_source_hashes": {},
            "resources": {"cpu": config["resources"]["cpu"],
                          "mem_gb": config["resources"]["mem_gb"]},
        }
        write_json(execution_config_path, execution_config)
        write_json(submission_path, config)
        trace_manifest = build_trace(
            case_dir / "inputs/trace", seed=config["workload"]["seed"], qps=qps,
            num_formal_requests=config["workload"]["num_formal_requests"],
            num_warmup_requests=config["workload"]["num_warmup_requests"],
            prompt_min_tokens=config["workload"]["prompt_min_tokens"],
            prompt_max_tokens=config["workload"]["prompt_max_tokens"],
            output_min_tokens=config["workload"]["output_min_tokens"],
            output_max_tokens=config["workload"]["output_max_tokens"],
            repetitions=config["workload"]["repetitions"],
        )
        case_id = f"{config['case_id']}-{tag}"
        run_generation = f"{config['run_generation']}-{tag}"
        write_json(case_dir / "manifest.yaml", _case_manifest(
            case_id, run_generation, config["model"], config["layout"]))
        inputs = {
            "manifest.yaml": sha256_file(case_dir / "manifest.yaml"),
            "inputs/engine.json": sha256_file(engine_path),
            "inputs/native_config.json": sha256_file(execution_config_path),
            "inputs/submission.json": sha256_file(submission_path),
            str(model_config_path.resolve()): sha256_file(model_config_path),
            str(model_source): sha256_file(model_source),
        }
        for name in TRACE_FILES:
            inputs[f"inputs/trace/{name}"] = sha256_file(case_dir / "inputs/trace" / name)
        resources = dict(config["resources"]) | {
            "gpus": layout["servers"] * layout["tensor_parallel_size"],
            "preemptible": False,
        }
        if resources["gpus"] != resources["gpu"]:
            raise ValueError("One-node layouts must consume every allocated H800 GPU")
        manifest = {
            "schema": "frontier.native_colocation_run.v1",
            "case_id": case_id,
            "run_tag": tag,
            "run_generation": run_generation,
            "mode": "clean",
            "run_kind": config["run_kind"],
            "layout": config["layout"],
            "qps": qps,
            "written_before_launch_utc": datetime.now(timezone.utc).isoformat(),
            "authorization": config["authorization"],
            # The shared vLLM 0.28 metrics reader still requires these pinned-source fields.
            "groundtruth_commit": layout["engine"]["native_reference"]["source_sha"],
            "groundtruth_tree_dirty": False,
            "harness_worktree": harness["root"],
            "harness_commit": harness["commit"],
            "harness_branch": harness["branch"],
            "harness_tree_dirty_paths": harness["dirty_paths"],
            "harness_sha256": harness["sha256"],
            "engine_config": "inputs/engine.json",
            "execution_config": "inputs/native_config.json",
            "trace_dir": "inputs/trace",
            "inputs_sha256": inputs,
            "resources": resources,
            "sizing": ({"minimum_delivery_fraction": config["workload"]["minimum_delivery_fraction"]}
                       if config["run_kind"] == "sizing" else None),
        }
        case_run = case_dir / "runs/groundtruth_clean" / tag
        case_run.mkdir(parents=True)
        manifest_path = case_run / "run_manifest.json"
        write_json(manifest_path, manifest)
        contexts.append({"case_dir": str(case_dir), "run_tag": tag,
                         "run_dir": str(case_run), "manifest_path": str(manifest_path),
                         "qps": qps, "trace": trace_manifest})
    index_path = run_root / "prepared_runs.json"
    write_json(index_path, {"schema": "frontier.native_colocation_prepared_runs.v1",
                            "runs": contexts})
    return contexts


def _load_replay(repo_root: Path):
    """Load the replay from the exact clean checkout recorded in the manifest."""
    calibration = repo_root / "tests/comparison/calibration"
    dp_replay = repo_root / "tests/comparison/dp_placement_pp"
    sys.path[:0] = [str(calibration), str(dp_replay)]
    prior = {name: sys.modules.pop(name, None) for name in ("vllm_replay", "pd_replay", "colocation_replay")}
    try:
        return importlib.import_module("colocation_replay")
    finally:
        for name, module in prior.items():
            current = sys.modules.pop(name, None)
            if module is not None:
                sys.modules[name] = module
        for entry in (str(calibration), str(dp_replay)):
            try:
                sys.path.remove(entry)
            except ValueError:
                pass


def reserve_ports(count: int) -> list[int]:
    ports = []
    for _ in range(count):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            ports.append(int(listener.getsockname()[1]))
    if len(set(ports)) != count:
        raise RuntimeError("Operating system returned duplicate local server ports")
    return ports


def device_ids(config: dict[str, Any]) -> list[str]:
    supplied = config.get("device_ids")
    if supplied is not None:
        values = [str(value) for value in supplied]
    else:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            check=True, capture_output=True, text=True,
        )
        values = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(values) != 8 or len(set(values)) != len(values):
        raise ValueError(f"One-node v028 job requires eight unique visible H800 device IDs; observed {values}")
    return values


def _verify_frozen_inputs(case_dir: Path, manifest_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    changed = [name for name, expected in manifest["inputs_sha256"].items()
               if sha256_file(Path(name) if Path(name).is_absolute() else case_dir / name) != expected]
    if changed:
        raise ValueError(f"Prepared inputs changed after the run manifest was written: {changed}")
    harness = harness_identity(Path(manifest["harness_worktree"]))
    if (harness["commit"] != manifest["harness_commit"] or harness["branch"] != manifest["harness_branch"]
            or harness["sha256"] != manifest["harness_sha256"]):
        raise ValueError("Committed clean harness changed after the run manifest was written")
    saved_submission = json.loads((case_dir / "inputs/submission.json").read_text(encoding="utf-8"))
    if saved_submission != config:
        raise ValueError("Worker submission config differs from the pre-launch frozen copy")
    execution = json.loads((case_dir / manifest["execution_config"]).read_text(encoding="utf-8"))
    engine = json.loads((case_dir / manifest["engine_config"]).read_text(encoding="utf-8"))
    if execution["engine"] != engine or execution["mode"] != "clean":
        raise ValueError("Prepared engine and execution configs disagree")
    return manifest


def _formal_delivery(rows: list[dict[str, Any]], offered_qps: float) -> dict[str, float | int]:
    formal = [row for row in rows if row.get("segment") == "formal" and row.get("status") == "completed"]
    if not formal:
        return {"completed_requests": 0, "completion_throughput_qps": 0.0, "delivery_fraction": 0.0}
    start = min(row["dispatch_monotonic"] for row in formal)
    end = max(row["last_token_monotonic"] for row in formal)
    duration = end - start
    throughput = len(formal) / duration if duration > 0 else 0.0
    return {"completed_requests": len(formal), "completion_throughput_qps": throughput,
            "delivery_fraction": min(throughput / offered_qps, 1.0) if offered_qps > 0 else 0.0}


def run_prepared_job(config: dict[str, Any]) -> dict[str, Any]:
    """Run each frozen trace through ticket 19's replay and archive the raw case."""
    layout = validate_job_config(config)
    contexts = json.loads((Path(config["run_root"]) / "prepared_runs.json").read_text(encoding="utf-8"))["runs"]
    expected_tags = [tag for tag, _ in run_tags(config)]
    if [row["run_tag"] for row in contexts] != expected_tags:
        raise ValueError("Prepared run index differs from the submission config")
    frozen_runs = []
    for context in contexts:
        case_dir = Path(context["case_dir"])
        manifest_path = Path(context["manifest_path"])
        manifest = _verify_frozen_inputs(case_dir, manifest_path, config)
        frozen_runs.append((context, manifest))

    replay = _load_replay(Path(config["harness_worktree"]).resolve())
    ids = device_ids(config)
    if sum(layout["tensor_parallel_size"] for _ in range(layout["servers"])) != len(ids):
        raise ValueError("Layout server slices do not consume all eight node GPUs")
    original_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    rows_out = []
    try:
        for context, manifest in frozen_runs:
            case_dir = Path(context["case_dir"])
            run_dir = Path(context["run_dir"])
            deployment_path = run_dir / "deployment.json"
            ports = config.get("ports") or reserve_ports(layout["servers"])
            if len(ports) != layout["servers"] or len(set(ports)) != len(ports):
                raise ValueError("Configured local HTTP ports must be unique and match the server count")
            write_json(deployment_path, {"ports": ports, "device_ids": ids})
            output_started = time.monotonic()
            command = [
                "--engine-config", str(case_dir / manifest["engine_config"]),
                "--deployment-config", str(deployment_path),
                "--trace-dir", str(case_dir / manifest["trace_dir"]),
                "--output-dir", str(run_dir),
                "--model-dir", str(case_dir / "model"),
            ]
            try:
                replay_status = replay.main(command)
            except BaseException as error:
                write_json(run_dir / "replay_finished.json", {
                    "returncode": 1, "error": f"{type(error).__name__}: {error}"})
                raise
            write_json(run_dir / "replay_finished.json", {"returncode": replay_status})
            if replay_status != 0:
                raise RuntimeError(f"Native replay returned status {replay_status} for {context['run_tag']}")
            records_path = run_dir / "run/client_requests.jsonl"
            replay_records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
            delivery = _formal_delivery(replay_records, context["qps"])
            report = {
                "run_tag": context["run_tag"],
                "qps": context["qps"],
                "delivery": delivery,
                "elapsed_s": time.monotonic() - output_started,
                "repetitions": json.loads((run_dir / "run/canonical_repetitions.json").read_text()),
                "status": "CLIENT_WORKLOAD_VERIFIED",
            }
            write_json(run_dir / "sizing_observation.json", report)
            cloud_case = Path(config["cloud_output_path"]) / context["run_tag"]
            cloud_case.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(case_dir, cloud_case)
            rows_out.append(report)
    finally:
        if original_visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = original_visible
    sizing_report = {
        "schema": "frontier.v028_one_node_sizing_report.v1",
        "model": config["model"],
        "layout": config["layout"],
        "minimum_delivery_fraction": config["workload"].get("minimum_delivery_fraction"),
        "observations": rows_out,
        "cell_duration_estimate_s": sum(row["elapsed_s"] for row in rows_out),
    }
    if config["run_kind"] == "sizing":
        threshold = config["workload"]["minimum_delivery_fraction"]
        stable = [row for row in rows_out if row["delivery"]["delivery_fraction"] >= threshold]
        saturated = next((row for row in rows_out if row["delivery"]["delivery_fraction"] < threshold), None)
        sizing_report["estimated_saturation_qps"] = stable[-1]["qps"] if saturated and stable else None
        sizing_report["saturation_bracket"] = {
            "last_stable_qps": stable[-1]["qps"] if stable else None,
            "first_below_delivery_threshold_qps": saturated["qps"] if saturated else None,
            "criterion": "formal completion throughput / offered QPS >= minimum_delivery_fraction",
        }
        report_path = Path(config["cloud_output_path"]) / "sizing_report.json"
        write_json(report_path, sizing_report)
        write_json(Path(config["run_root"]) / "sizing_report.json", sizing_report)
    return {"runs": rows_out, "sizing_report": sizing_report}


def write_launcher_receipts(contexts: list[dict[str, Any]], job_name: str) -> None:
    if not job_name:
        raise ValueError("Actual StepMind job name is required")
    for context in contexts:
        manifest_path = Path(context["manifest_path"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        receipt = {
            "rjob_name": job_name,
            "run_generation": manifest["run_generation"],
            "run_manifest_sha256": sha256_file(manifest_path),
            "execution_config_sha256": manifest["inputs_sha256"][manifest["execution_config"]],
            "submission_config_sha256": manifest["inputs_sha256"]["inputs/submission.json"],
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(Path(context["run_dir"]) / "launcher_receipt.json", receipt)


def write_terminal_receipts(contexts: list[dict[str, Any]], receipt: dict[str, Any]) -> None:
    for context in contexts:
        path = Path(context["run_dir"]) / "platform_terminal_receipt.json"
        write_json(path, receipt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = run_prepared_job(config)
    print(json.dumps({"status": "PASS", "runs": len(result["runs"]),
                      "sizing_report": result["sizing_report"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
