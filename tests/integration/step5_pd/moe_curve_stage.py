"""Build and verify isolated H200 MoE curve stages for D31 P/D supplements."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.common.step5_job import describe_job, stage_package
from frontier.profiling.moe.inputs import read_routing_profile_inputs
from frontier.profiling.moe.routed_layer_groups import resolve_routed_layer_groups
from frontier.profiling.step5.job import REPO_ROOT, WORKLOAD, describe_p0_profiles
from tests.integration.step5_pd.build_stage import committed_source


PROFILE_METHODS = ("cuda_event", "record_function")
PURPOSE = "D31_MOE_OPERATOR_CURVE_STAGE"


def build_stage(args):
    """Compose only the requested MoE methods from the existing role descriptor."""
    source = committed_source()
    plan = json.loads(args.profile_plan.read_text())
    topology = plan["serving_topologies_per_role"][args.case]
    if (plan["gpu_tag"], plan["charged_group"], plan["preemptible"]) != ("H200", "step_main", False):
        raise ValueError("Curve supplements require non-preemptible H200 on step_main")
    inputs = {split: read_routing_profile_inputs(path) for split, path in (
        ("train", args.train_inputs), ("heldout", args.heldout_inputs))}
    for items in inputs.values():
        if any(len(item.source_frames) != topology["attention_dp"]
                or item.moe_prediction_coverage != "operator_curves" for item in items):
            raise ValueError("Inputs must declare operator_curves and the selected DP source count")
        if any(context + query > plan["max_model_len"] for item in items
                for frame in item.source_frames
                for context, query in zip(frame.context_lens, frame.query_lens)):
            raise ValueError("A source interval exceeds the selected model length")
    if {item.moe_input_id for item in inputs["train"]} & {item.moe_input_id for item in inputs["heldout"]}:
        raise ValueError("Training and held-out input IDs must be disjoint")
    widths = {split: sorted({item.gathered_physical_rows for item in items})
              for split, items in inputs.items()}
    if widths["train"] != widths["heldout"]:
        raise ValueError("Held-out inputs must cover the same gathered-width partitions as training")
    if len(set(args.methods)) != len(args.methods):
        raise ValueError("Each requested measurement method must occur once")
    image = os.environ["STEP5_POSITION_CYCLIC_IMAGE"]
    receipt = json.loads((args.image_publication / "native_installed_sources.json").read_text())
    derivation = json.loads((args.image_publication / "derivation_manifest.json").read_text())
    commit = source["commit"]
    model_path = REPO_ROOT / "data/config/models/stepfun-ai__Step-5-Preview.json"
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    stage = root / "stage"
    selected = copy.deepcopy(plan["roles"][args.role])
    selected.update(moe_tokens=widths["train"], moe_input_file=str(args.train_inputs.resolve()))
    plan.update(serving_topologies_per_role={args.case: topology}, roles={args.role: selected},
        generation=args.run_id, vllm_version="step5_position_cyclic",
        source=source, model_config_revision=commit,
        model_config_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        native_reference={"image": image,
            "base_image": derivation["base_image"],
            "routing_strategy": "position_cyclic"},
        image_paths={"installed_package": receipt["installed_package"]},
        image_source_hashes=str(args.image_publication / "installed_source_sha256.txt"),
        native_source_receipt=str(args.image_publication / "native_installed_sources.json"),
        native_derivation_manifest=str(args.image_publication / "derivation_manifest.json"),
        coverage_limits=[
            f"Only {args.role} {args.case}, supplied source inputs and gathered widths {widths['train']}.",
            "Only requested MoE methods; no attention, linear, collective, host or serving measurements.",
            "Timing admission, held-out accuracy and actual position-schedule support remain unverified."])
    plan_path = root / "profile_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    full = describe_p0_profiles(stage, args.run_id, role=args.role, profile_plan=plan_path)
    commands = []
    for split in inputs:
        for original in full["producer_commands"]:
            if original["family"] != "moe" or original["method"] not in args.methods:
                continue
            command = copy.deepcopy(original)
            command["split"] = split
            argv = command["arguments"]
            argv[argv.index("--routing_input_file") + 1] = f"profile_artifacts/moe_inputs_{split}.json"
            argv[argv.index("--output_dir") + 1] = str(Path(full["cloud_output"]) / split / "moe")
            commands.append(command)
    worker = full["worker_command"].splitlines()
    worker = worker[:next(index for index, line in enumerate(worker)
        if line.startswith("bash tests/integration/step5_profiling/run_on_worker.sh "))]
    worker.append("python3 -B -c 'import pandas, dateutil, pytz, tzdata, yaml, tqdm, six; "
        "from frontier.execution_time_predictor.step5_cost import step5_native_expert_features; "
        "from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts; "
        "print(\"OFFLINE_DEPENDENCIES_READY\", pandas.__version__)'")
    for command in commands:
        log = Path(full["cloud_output"]) / f"{command['split']}_{command['method']}_worker.log"
        worker.append(shlex.join(["bash", "tests/integration/step5_profiling/run_on_worker.sh",
            *command["arguments"]]) + " 2>&1 | tee " + shlex.quote(str(log)))
    resources = describe_job(stage, args.run_id, worker_command="\n".join(worker), gpus=1,
        gpu_tag=plan["gpu_tag"], charged_group=plan["charged_group"], preemptible=plan["preemptible"],
        timeout_seconds=plan["timeout_seconds"], image=image)
    groups = resolve_routed_layer_groups(ModelConfig.from_model_name(plan["model"]))
    cells = {split: len(groups) * sum(len(item.source_frames) + topology["expert_parallel"]
        for item in items) for split, items in inputs.items()}
    manifest = {**full, **resources, "purpose": PURPOSE, "case": args.case,
        "producer_commands": commands, "expected_cells": cells,
        "input_counts": {split: len(items) for split, items in inputs.items()},
        "methods": args.methods, "admitted": False}
    for key in ("attention_arguments", "expected_attention_event_rows", "expected_attention_gpu_active_rows",
            "expected_attention_candidates", "linear_plan", "verification_scripts"):
        manifest.pop(key)
    paths = (WORKLOAD, "tests/comparison/dp_placement_pp/vllm_replay.py",
        "tests/comparison/stage_admission_pp/vllm_burst_driver.py")
    files = [(plan[key], "profile_artifacts/" + name) for key, name in (
        ("image_source_hashes", "installed_source_pins.txt"),
        ("native_source_receipt", "native_installed_sources.json"),
        ("native_derivation_manifest", "derivation_manifest.json"))]
    files += [(plan_path, "profile_artifacts/profile_plan.json")]
    files += [(path, f"profile_artifacts/moe_inputs_{split}.json") for split, path in (
        ("train", args.train_inputs), ("heldout", args.heldout_inputs))]
    result = stage_package(stage, manifest, repo_root=REPO_ROOT, dependency_site=args.dependency_site,
        additional_paths=paths, additional_files=files)
    return {"stage": str(stage), "source": result["source"], "gpus": result["gpus"],
        "files": len(result["sha256"]), "commands": len(commands), "expected_cells": cells,
        "admitted": False, "platform_operations": 0}


def verify_stage(args):
    """Check frozen payloads and run the actual MoE planning CLI without CUDA."""
    stage = args.stage.resolve()
    output = args.output_dir.resolve()
    if output == stage or stage in output.parents:
        raise ValueError("Verification output must be outside the frozen stage")
    manifest = json.loads((stage / "manifest.json").read_text())
    if manifest["purpose"] != PURPOSE or (manifest["gpu_tag"], manifest["charged_group"],
            manifest["gpus"], manifest["preemptible"]) != ("H200", "step_main", 1, False):
        raise ValueError("Verification requires an isolated non-preemptible D31 H200 stage")
    if not manifest["cloud_output"].startswith("/mnt/codesign-exp/ycfeng/"):
        raise ValueError("Stage cloud output is outside personal storage")
    if manifest["source_mount"] != str(stage) or manifest["image"] != manifest["native_binding"]["native_reference"]["image"]:
        raise ValueError("Stage mount/image differs from its recorded binding")
    payload = {str(path.relative_to(stage)) for path in stage.rglob("*") if path.is_file()}
    if set(manifest["sha256"]) | {"manifest.json"} != payload:
        raise ValueError("Stage payload differs from its recorded file list")
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((stage / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen stage file changed: {name}")
    if json.loads((stage / "profile_artifacts/profile_plan.json").read_text()) != manifest["measurement_plan"]:
        raise ValueError("Staged profile plan differs from the manifest")
    for name in ("submit.sh", "submit_with_env.sh"):
        subprocess.run(["bash", "-n", str(stage / name)], check=True)
    subprocess.run(["bash", "-n"], input=manifest["worker_command"], text=True, check=True)
    resources = describe_job(stage, manifest["measurement_plan"]["generation"],
        worker_command=manifest["worker_command"], gpus=1, gpu_tag="H200", charged_group="step_main",
        preemptible=False, timeout_seconds=manifest["measurement_plan"]["timeout_seconds"],
        image=manifest["image"], credential_env=Path(manifest["credential_env"]))
    if any(manifest[key] != value for key, value in resources.items()):
        raise ValueError("Stage resources or submission differ from the existing personal launcher")
    commands = manifest["producer_commands"]
    actual = [shlex.split(line.split(" 2>&1 | tee ", 1)[0])[2:]
        for line in manifest["worker_command"].splitlines()
        if line.startswith("bash tests/integration/step5_profiling/run_on_worker.sh ")]
    expected = {(split, method) for split in ("train", "heldout") for method in manifest["methods"]}
    if (actual != [command["arguments"] for command in commands]
            or any(command["family"] != "moe" for command in commands)
            or len(commands) != len(expected)
            or {(command["split"], command["method"]) for command in commands} != expected):
        raise ValueError("Worker must run exactly the requested training/held-out MoE methods")
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=stage / manifest["workload"]["path"],
        check=True, stdout=subprocess.PIPE)
    output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "PYTHONPATH": str(stage), "PYTHONDONTWRITEBYTECODE": "1",
        "VLLM_TARGET_DEVICE": "cpu", "TMPDIR": "/data/ycfeng/tmp", "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    results = []
    for command in commands:
        label = command["split"] + "_" + command["method"]
        argv = [sys.executable, "-B", *command["arguments"], "--dry_run"]
        completed = subprocess.run(argv, cwd=stage, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=60)
        (output / (label + ".log")).write_text(completed.stdout)
        if completed.returncode:
            raise ValueError(f"Dry run {label} exited {completed.returncode}; inspect its retained log")
        lines = completed.stdout.splitlines()
        result = json.loads("\n".join(lines[lines.index("{"):]))
        model = result["models"][manifest["measurement_plan"]["model"]]
        input_path = stage / f"profile_artifacts/moe_inputs_{command['split']}.json"
        inputs = read_routing_profile_inputs(input_path)
        topology = manifest["measurement_plan"]["serving_topologies_per_role"][manifest["case"]]
        if (model["profiled_steps"] != manifest["expected_cells"][command["split"]]
                or model["routing_inputs"] != json.loads(input_path.read_text())["inputs"]
                or len(inputs) != manifest["input_counts"][command["split"]]
                or model["tensor_parallel_sizes"] != [1]
                or model["local_experts_by_expert_parallel_size"] != {
                    str(topology["expert_parallel"]): model["num_experts"] // topology["expert_parallel"]}
                or result["profile_method"] != command["method"]):
            raise ValueError(f"Dry run {label} differs from its planned input/topology/method")
        results.append({"label": label, "command": argv, "status": "PASS", "cells": model["profiled_steps"]})
    result = {"status": "PASS", "stage": str(stage), "source": manifest["source"],
        "source_files": len(manifest["sha256"]), "dry_runs": results, "python": sys.version,
        "dry_run_dependency_source": "Current CPU Python environment; staged offline_site is for the Python3.12 worker",
        "platform_operations": 0, "native_timing_verified": False, "admitted": False}
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--case", choices=("h200_32", "h200_64"), required=True)
    build.add_argument("--role", choices=("PREFILL", "DECODE"), required=True)
    build.add_argument("--train-inputs", type=Path, required=True)
    build.add_argument("--heldout-inputs", type=Path, required=True)
    build.add_argument("--methods", nargs="+", choices=PROFILE_METHODS, required=True)
    build.add_argument("--profile-plan", type=Path, default=REPO_ROOT / "frontier/profiling/step5/h200_profile_plan.json")
    build.add_argument("--image-publication", type=Path, required=True)
    build.add_argument("--dependency-site", type=Path, required=True)
    build.add_argument("--run-id", required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--stage", type=Path, required=True)
    verify.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build_stage(args) if args.command == "build" else verify_stage(args)
    print(json.dumps({key: value for key, value in result.items() if key != "dry_runs"}, indent=2))


if __name__ == "__main__":
    main()
