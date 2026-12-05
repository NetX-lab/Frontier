#!/usr/bin/env python3
"""Build or submit the Ticket 16 Qwen3 expert-parallel run plan."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[4]
TASK_DIR = Path(__file__).resolve().parent
T01_DIR = TASK_DIR.parent
CONFIG_PATH = TASK_DIR / "experiment.json"
PYTHON = sys.executable
GPU_DEVICE_MODULE_DIR = ROOT / "tests" / "fixtures"
if str(GPU_DEVICE_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(GPU_DEVICE_MODULE_DIR))

from v028_gpu_devices import (
    DEVICE_ENV,
    SUPPORTED_GPU_DEVICES,
    cuda_compat_export,
    experiment_id,
    get_gpu_device,
)


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError(f"Unsupported experiment config schema: {config.get('schema_version')!r}")
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    gpu_count = config.get("node_gpu_count")
    if type(gpu_count) is not int or gpu_count <= 0:
        raise ValueError("node_gpu_count must be a positive integer")
    layouts = config.get("layouts")
    if not isinstance(layouts, list) or not layouts:
        raise ValueError("layouts must be a nonempty list")
    names: set[str] = set()
    for layout in layouts:
        name = layout.get("name")
        ids = layout.get("gpu_ids")
        tp = layout.get("tensor_parallel_size")
        ep = layout.get("expert_parallel_size")
        dp = layout.get("data_parallel_size")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError(f"layout names must be unique nonempty strings: {name!r}")
        names.add(name)
        if type(tp) is not int or type(ep) is not int or type(dp) is not int:
            raise ValueError(f"layout {name!r} parallel sizes must be integers")
        if tp != ep or dp != 1:
            raise ValueError(f"layout {name!r} must use TP=EP and DP=1")
        if not isinstance(ids, list) or len(ids) != tp or len(set(ids)) != tp:
            raise ValueError(f"layout {name!r} GPU IDs must have one unique ID per TP rank")
        if any(type(index) is not int or index < 0 or index >= gpu_count for index in ids):
            raise ValueError(f"layout {name!r} contains a GPU ID outside the node")
    server = config.get("server", {})
    for field in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"):
        if type(server.get(field)) is not int or server[field] <= 0:
            raise ValueError(f"server.{field} must be a positive integer")
    if server.get("enable_prefix_caching") is not False:
        raise ValueError("the reference run must disable prefix caching")
    if server.get("load_format") != "dummy":
        raise ValueError("the reference run must use dummy weights")


def _load_module(name: str, path: Path):
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load existing v028 helper {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def existing_submitter():
    return _load_module("v028_t01_submitter", T01_DIR / "submit_t01.py")


def existing_worker():
    return _load_module("v028_t01_worker", T01_DIR / "worker.py")


def artifact_root(device: str) -> Path:
    return Path(get_gpu_device(device)["artifact_root"]) / "expert_parallel"


def build_server_command(
    config: dict[str, Any],
    layout: dict[str, Any],
    model_path: str,
    port: str | int,
    trace_dir: str | Path | None,
    *,
    diagnostic: bool = False,
) -> list[str]:
    server = config["server"]
    command = [
        "vllm", "serve", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--tensor-parallel-size", str(layout["tensor_parallel_size"]),
        "--data-parallel-size", str(layout["data_parallel_size"]),
        "--load-format", server["load_format"],
        "--no-enable-prefix-caching",
        "--max-model-len", str(server["max_model_len"]),
        "--max-num-seqs", str(server["max_num_seqs"]),
        "--max-num-batched-tokens", str(server["max_num_batched_tokens"]),
        "--enable-expert-parallel",
    ]
    if trace_dir is not None:
        profiler_config = dict(server["profiler_config"])
        profiler_config["torch_profiler_dir"] = str(trace_dir)
        command.extend(("--profiler-config", json.dumps(profiler_config, separators=(",", ":"))))
    if diagnostic:
        command.append("--enforce-eager")
    return command


def request_sequence(config: dict[str, Any]) -> list[dict[str, Any]]:
    requests = config["requests"]
    return [
        {"phase": "warmup", **requests["warmup"], "purpose": "compile and warm the server before profiling"},
        {"phase": "prefill", **requests["prefill"], "purpose": "one prompt with a single generated token"},
        {"phase": "mixed", **requests["background_decode"], "purpose": "start before mixed_arrival; finish both requests before profiler stop/flush"},
        {"phase": "mixed", **requests["mixed_arrival"], "purpose": "submit after background_decode emits its first token"},
        {"phase": "decode", **requests["background_decode"], "purpose": "start an independent background request after the mixed flush; start profiling after actual first token IDs and require new traces"},
    ]


def build_plan(device: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    selected_device = get_gpu_device(device)
    config = config or load_config()
    output_root = artifact_root(device)
    run_root = output_root / "<run-id>"
    model_path = str(existing_worker().PREPARED_ROOT / config["model"]["stem"])
    layouts = []
    for layout in config["layouts"]:
        layout_root = run_root / layout["name"]
        clean_root = layout_root / "clean"
        diagnostic_root = layout_root / "diagnostic"
        layouts.append({
            "layout": layout,
            "visible_gpu_ids": layout["gpu_ids"],
            "clean_server_command": build_server_command(
                config,
                layout,
                model_path,
                "<ephemeral-port>",
                clean_root / "traces",
            ),
            "diagnostic_server_command": build_server_command(
                config,
                layout,
                model_path,
                "<ephemeral-port>",
                None,
                diagnostic=True,
            ),
            "request_sequence": request_sequence(config),
            "engine_log": str(clean_root / "engine.log"),
            "trace_output": str(clean_root / "traces"),
            "diagnostic_engine_log": str(diagnostic_root / "engine.log"),
            "routing_output": str(diagnostic_root / "routing"),
            "routing_write_location": "worker-local tempfile directory; archive to routing_output after server shutdown, including failures",
            "phase_label_basis": "client request windows, not observed native step kinds",
        })

    submitter = existing_submitter()
    resources = submitter.resource_arguments(device=device)
    resources["gpu"] = config["node_gpu_count"]
    command_body = (
        "set -euo pipefail; "
        f"{cuda_compat_export(device)}"
        f"cd {shlex.quote(str(ROOT))}; "
        f"exec python3 {shlex.quote(str(TASK_DIR / 'worker.py'))}"
    )
    command = "bash -lc " + shlex.quote(command_body)
    resources["command"] = "{COMMAND}"
    return {
        "schema_version": config["schema_version"],
        "device": device,
        "experiment_id": experiment_id(device, "t16"),
        "platform_tag": selected_device["platform_tag"],
        "charged_group": selected_device["charged_group"],
        "submission": {
            "resource_constructor_arguments": resources,
            "spawn_tasks_arguments": {
                "command": command,
                "charged_group": selected_device["charged_group"],
                "use_image": True,
                "code_mount_point": str(ROOT),
            },
        },
        "artifact_root": str(output_root),
        "run_root": str(run_root),
        "worker_entrypoint": str(TASK_DIR / "worker.py"),
        "submit_command": (
            f"STEPMIND_BACKEND=rjob {PYTHON} {TASK_DIR / 'plan.py'} "
            f"--device {device} --submit"
        ),
        "analysis_command": [
            PYTHON, str(TASK_DIR / "trace.py"), "analyze-run",
            "--run-root", str(run_root),
            "--experiment-config", str(CONFIG_PATH),
            "--model-config", str(ROOT / config["model"]["frontier_config"]),
            "--output", str(run_root / "analysis.json"),
        ],
        "layouts": layouts,
        "source_expectations": [
            {
                "source": "vllm/model_executor/layers/fused_moe/config.py:1056-1059",
                "expectation": "all-to-all kernels require EP plus DP>1, PCP>1, or sequence parallelism; the planned layout has DP=1, PCP=1 and SP=1, so no all-to-all kernel is expected. The trace decides the observed behavior.",
            },
            {
                "source": "vllm/model_executor/layers/fused_moe/config.py:1208-1254",
                "expectation": "with EP enabled, vLLM derives ep_size from the input TP size and sets MoE tp_size to 1; confirm the realized values from each diagnostic observer record and engine log.",
            },
            {
                "source": "vllm/model_executor/layers/fused_moe/expert_map_manager.py:22-80,243-253",
                "expectation": "ParallelConfig defaults expert_placement_strategy to linear (parallel.py:178); determine_expert_map assigns contiguous global ranges and ExpertMapManager logs the realized map. The worker also records each rank's local expert IDs.",
            },
            {
                "source": "vllm/config/compilation.py:58-69,630-634",
                "expectation": "FULL_AND_PIECEWISE maps to FULL decode and PIECEWISE mixed execution by configuration; the trace report separately marks observed graph evidence or unknown.",
            },
            {
                "source": "vllm/model_executor/layers/fused_moe/router/fused_moe_router.py:45-81",
                "expectation": "select_experts returns top-k weights and IDs; with EPLB disabled those IDs are global logical expert IDs. The observer records the returned IDs after the call.",
            },
            {
                "source": "vllm/model_executor/layers/fused_moe/runner/moe_runner.py:776-823",
                "expectation": "the runner's naive dispatch/combine path requires DP>1 or sequence parallelism, while PCP all-gather/reduce-scatter requires PCP>1. The trace still decides which kernels actually ran.",
            },
            {
                "source": "vllm/config/kernel.py:176; vllm/model_executor/layers/fused_moe/oracle/unquantized.py:62-73,284-291; vllm/model_executor/layers/fused_moe/experts/triton_moe.py:59-83; vllm/model_executor/layers/fused_moe/runner/moe_runner.py:534-555",
                "expectation": "the model config is unquantized BF16 and KernelConfig.moe_backend defaults to auto. On SM90, vLLM orders Triton ahead of FlashInfer for unquantized MoE; TritonExperts is modular, so MoERunner is expected to call FusedMoERouter.select_experts and the diagnostic observer should record routes. Confirm the selected backend in the engine log and route records; the worker fails the diagnostic run if it records no routes.",
            },
        ],
    }


def submit(device: str) -> int:
    get_gpu_device(device)
    if os.environ.get("STEPMIND_BACKEND") != "rjob":
        raise RuntimeError("Initialize StepMind first; STEPMIND_BACKEND must be rjob")
    if not os.environ.get("BRAINPP_ACCESS_KEY") or not os.environ.get("BRAINPP_SECRET_KEY"):
        raise RuntimeError("Personal RJob credentials must be initialized before submission")
    plan = build_plan(device)
    os.environ["EXP_ID"] = plan["experiment_id"]
    submitter = existing_submitter()
    existing_worker().verify_prepared_models()
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import spawn_tasks

    resources = plan["submission"]["resource_constructor_arguments"]
    os.chdir(ROOT)
    workers = spawn_tasks(
        ResourceConfig(**resources),
        **plan["submission"]["spawn_tasks_arguments"],
    )
    print("RJOB_NAME", workers.rjob.meta.name, flush=True)
    final_status = workers.poll()
    print("FINAL_STATUS", final_status, flush=True)
    try:
        submitter.print_job_metadata(workers.rjob.meta.name)
    except Exception as error:
        print("RJOB_METADATA_READ_ERROR", f"{type(error).__name__}: {submitter.redact(str(error))}", flush=True)
    return 0 if final_status == "succeeded" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        required=True,
        choices=SUPPORTED_GPU_DEVICES,
        help="GPU device used for this run",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the complete plan without importing the StepMind SDK")
    mode.add_argument("--submit", action="store_true", help="submit the planned 8-GPU RJob")
    args = parser.parse_args(argv)
    if args.submit:
        return submit(args.device)
    print(json.dumps(build_plan(args.device), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
