#!/usr/bin/env python3
"""Build or submit the Ticket 16 Qwen3 expert-parallel run plan."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from contextlib import redirect_stdout
from datetime import datetime, timezone
import importlib.util
import io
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
STEPMIND_PYTHON = Path("/data/ycfeng/tmp/stepmind-env/bin/python")
STEPMIND_PYTHONPATH = Path("/data/ycfeng/steptron")
IMAGE_WORKER_PYTHON = "python3"
PREFLIGHT_SCRIPT = TASK_DIR / "preflight.py"
PYTHON_SAFE_PATH = "1"
PREFLIGHT_CPU = 4
PREFLIGHT_MEMORY_GB = 16
FAILURE_EVIDENCE_ROOT = ROOT / "task_memory" / "task_2026-12-07_t16_native_preparation" / "failures"
DRY_RUN_TRACE_DIR = Path("/tmp/frontier-expert-traces-<worker>")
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
    profiler_config = server.get("profiler_config")
    if not isinstance(profiler_config, dict) or profiler_config.get("ignore_frontend") is not True:
        raise ValueError("the reference profiler_config must set ignore_frontend=true")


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
    worker_module = existing_worker()
    prepared_root, expected_prepared_root = _validated_prepared_root(worker_module)
    prepared_models = worker_module.verify_prepared_models(
        prepared_root,
        worker_module.UPSTREAM_MANIFEST,
        ROOT,
    )
    model_stem = config["model"]["stem"]
    try:
        model_path = _validated_model_path(
            prepared_models[model_stem]["directory"],
            model_stem,
            prepared_root,
            expected_prepared_root,
        )
    except KeyError as error:
        raise RuntimeError(f"Prepared model cache has no configured model {model_stem!r}") from error
    prepared_inputs = {
        "status": "verified_before_submit",
        "root": str(prepared_root),
        "models": worker_module.prepared_input_record(prepared_models),
    }
    model_path_string = str(model_path)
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
                model_path_string,
                "<ephemeral-port>",
                DRY_RUN_TRACE_DIR,
            ),
            "diagnostic_server_command": build_server_command(
                config,
                layout,
                model_path_string,
                "<ephemeral-port>",
                None,
                diagnostic=True,
            ),
            "request_sequence": request_sequence(config),
            "engine_log": str(clean_root / "engine.log"),
            "trace_output": str(clean_root / "traces"),
            "trace_write_location": (
                "worker-local tempfile directory; archive after each successful profiler phase "
                "and after server shutdown, including partial failures"
            ),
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
        f"exec {IMAGE_WORKER_PYTHON} {shlex.quote(str(TASK_DIR / 'worker.py'))}"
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
        "prepared_inputs": prepared_inputs,
        "worker_entrypoint": str(TASK_DIR / "worker.py"),
        "submit_command": (
            f"STEPMIND_BACKEND=rjob PYTHONPATH={shlex.quote(str(STEPMIND_PYTHONPATH))} "
            f"{shlex.quote(str(STEPMIND_PYTHON))} {shlex.quote(str(TASK_DIR / 'plan.py'))} "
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


def _preflight_command() -> str:
    command_body = (
        "set -euo pipefail; "
        f"cd {shlex.quote(str(ROOT))}; "
        "exec env CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void "
        f"PYTHONSAFEPATH={PYTHON_SAFE_PATH} "
        f"{IMAGE_WORKER_PYTHON} {shlex.quote(str(PREFLIGHT_SCRIPT))} --run"
    )
    return "bash -lc " + shlex.quote(command_body)


def build_preflight_plan(device: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a zero-GPU exact-image dependency and source preflight plan."""
    selected_device = get_gpu_device(device)
    config = config or load_config()
    worker_module = existing_worker()
    prepared_root, expected_prepared_root = _validated_prepared_root(worker_module)
    prepared_models = worker_module.verify_prepared_models(
        prepared_root,
        worker_module.UPSTREAM_MANIFEST,
        ROOT,
    )
    model_stem = config["model"]["stem"]
    if model_stem not in prepared_models:
        raise RuntimeError(f"Prepared model cache has no configured model {model_stem!r}")
    for stem, record in prepared_models.items():
        _validate_preflight_model_files(
            record,
            stem,
            prepared_root,
            expected_prepared_root,
        )
    submitter = existing_submitter()
    source_paths = [
        PREFLIGHT_SCRIPT,
        TASK_DIR / "plan.py",
        TASK_DIR / "worker.py",
        TASK_DIR / "sitecustomize.py",
        TASK_DIR / "routing.py",
        TASK_DIR / "run_state.py",
        TASK_DIR / "trace.py",
        TASK_DIR / "experiment.json",
        T01_DIR / "prepared_inputs.py",
        T01_DIR / "worker.py",
        T01_DIR / "submit_t01.py",
        T01_DIR / "parse_engine_log.py",
        T01_DIR / "vllm_worker_probe.py",
        T01_DIR / "upstream" / "files_manifest.json",
        GPU_DEVICE_MODULE_DIR / "v028_gpu_devices.py",
    ]
    return {
        "schema_version": config["schema_version"],
        "mode": "preflight",
        "device": device,
        "experiment_id": experiment_id(device, "t16-preflight"),
        "platform_tag": selected_device["platform_tag"],
        "charged_group": selected_device["charged_group"],
        "image": submitter.PINNED_IMAGE,
        "source_mount": str(ROOT),
        "source_paths": [str(path) for path in source_paths],
        "prepared_inputs": {
            "status": "verified_before_preflight_submit",
            "root": str(prepared_root),
            "models": worker_module.prepared_input_record(prepared_models),
        },
        "checks": [
            "image-side python executable and version",
            "image-side vllm distribution and import closure",
            "CUDA remains uninitialized before and after imports",
            "mounted worker, plan, config, manifest, and helper source paths",
            "prepared model traversal and SHA256 manifest verification",
        ],
        "submission": {
            "resource_constructor_arguments": {
                "cpu": PREFLIGHT_CPU,
                "gpu": 0,
                "mem_gb": PREFLIGHT_MEMORY_GB,
                "replica": 1,
                "image": submitter.PINNED_IMAGE,
                "positive_tags": [],
                "extra_requirements": [],
                "mounts": [],
                "custom_resources": [],
                "envs": {
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "CUDA_VISIBLE_DEVICES": "",
                    "NVIDIA_VISIBLE_DEVICES": "void",
                    "PYTHONSAFEPATH": PYTHON_SAFE_PATH,
                },
                "command": "{COMMAND}",
                "preemptible": False,
                "task_specs": {"default": {"is_critical": True}},
            },
            "spawn_tasks_arguments": {
                "command": _preflight_command(),
                "charged_group": selected_device["charged_group"],
                "use_image": True,
                "code_mount_point": str(ROOT),
            },
        },
    }


def _validated_prepared_root(worker_module: Any) -> tuple[Path, Path]:
    prepared_root = Path(worker_module.PREPARED_ROOT)
    cache_root = ROOT / "cache"
    expected_root = cache_root / "v028_h800_t01" / "models"
    if not prepared_root.is_absolute():
        raise RuntimeError(f"T16 prepared model cache must be absolute: {prepared_root}")
    try:
        prepared_root.relative_to(cache_root)
    except ValueError as error:
        raise RuntimeError(
            "T16 prepared model cache must stay under the worktree cache: "
            f"expected under {cache_root}, observed {prepared_root}"
        ) from error
    if not prepared_root.is_dir():
        raise RuntimeError(f"T16 prepared model cache is missing: {prepared_root}")

    resolved_cache_root = cache_root.resolve()
    expected_relative_root = expected_root.relative_to(cache_root)
    resolved_expected_root = resolved_cache_root / expected_relative_root
    resolved_root = prepared_root.resolve()
    try:
        resolved_root.relative_to(resolved_expected_root)
    except ValueError as error:
        raise RuntimeError(
            "T16 prepared model cache resolves outside the expected cache root: "
            f"expected under {resolved_expected_root}, observed {resolved_root}"
        ) from error
    return prepared_root, expected_root


def _validated_model_path(
    path: str | Path,
    model_stem: str,
    prepared_root: Path,
    expected_root: Path,
) -> Path:
    model_path = Path(path)
    if not model_path.is_absolute():
        raise RuntimeError(f"Prepared model directory must be absolute: {model_path}")
    cache_root = ROOT / "cache"
    try:
        model_path.relative_to(cache_root)
    except ValueError as error:
        raise RuntimeError(
            "Prepared model directory must stay under the worktree cache: "
            f"expected under {cache_root}, observed {model_path}"
        ) from error
    try:
        model_path.relative_to(prepared_root)
    except ValueError as error:
        raise RuntimeError(
            "Prepared model directory must stay under the prepared root: "
            f"root {prepared_root}, observed {model_path}"
        ) from error
    if not model_path.is_dir():
        raise RuntimeError(f"Prepared model directory is missing: {model_path}")

    resolved_cache_root = cache_root.resolve()
    expected_relative_root = expected_root.relative_to(cache_root)
    resolved_expected_root = resolved_cache_root / expected_relative_root
    resolved_expected_model = resolved_expected_root / model_stem
    resolved_model = model_path.resolve()
    try:
        resolved_model.relative_to(resolved_expected_model)
    except ValueError as error:
        raise RuntimeError(
            "Prepared model directory resolves outside the expected model root: "
            f"expected under {resolved_expected_model}, observed {resolved_model}"
        ) from error
    return resolved_model


def _validate_preflight_model_files(
    record: dict[str, Any],
    model_stem: str,
    prepared_root: Path,
    expected_root: Path,
) -> Path:
    model_path = _validated_model_path(
        record["directory"],
        model_stem,
        prepared_root,
        expected_root,
    )
    expected_files = set(record["expected"].get("files", {})) | {"PREPARED_MANIFEST.json"}
    for filename in expected_files:
        candidate = Path(record["directory"]) / filename
        resolved = candidate.resolve()
        try:
            resolved.relative_to(model_path)
        except ValueError as error:
            raise RuntimeError(
                "Prepared model file resolves outside its expected model directory: "
                f"expected under {model_path}, observed {resolved}"
            ) from error
    return model_path


def _redact(submitter: Any, value: Any) -> str:
    text = str(value)
    redact = getattr(submitter, "redact", None)
    return redact(text) if callable(redact) else text


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _failure_evidence_name(job_name: str) -> str:
    safe_name = "".join(character if character.isalnum() or character in "._-" else "_" for character in job_name)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{safe_name}-{os.getpid()}"


def _persist_failure_evidence(
    submitter: Any,
    job_name: str,
    final_status: str,
    *,
    poll_error: str | None = None,
    root: Path = FAILURE_EVIDENCE_ROOT,
) -> Path:
    raw_job_name = str(job_name)
    job_name = _redact(submitter, raw_job_name)
    evidence_dir = root / _failure_evidence_name(job_name)
    evidence_dir.mkdir(parents=True, exist_ok=False)
    captured = io.StringIO()
    metadata_error: str | None = None
    try:
        with redirect_stdout(captured):
            submitter.print_job_metadata(raw_job_name)
    except Exception as error:
        metadata_error = _redact(submitter, f"{type(error).__name__}: {error}")
    receipt = _redact(submitter, captured.getvalue())
    (evidence_dir / "job_metadata_and_replica_logs.txt").write_text(receipt, encoding="utf-8")
    metadata = None
    for line in receipt.splitlines():
        if line.startswith("RJOB_METADATA "):
            try:
                metadata = json.loads(line[len("RJOB_METADATA "):])
            except json.JSONDecodeError:
                metadata_error = metadata_error or "RJOB_METADATA output was not valid JSON"
            break
    _write_json(evidence_dir / "job_metadata.json", metadata or {
        "job_name": job_name,
        "error": metadata_error or "RJOB_METADATA output was not available",
    })
    replica_logs = extract_replica_log_records(receipt)
    (evidence_dir / "replica_logs.txt").write_text(replica_logs, encoding="utf-8")
    summary = {
        "schema_version": 1,
        "job_name": job_name,
        "final_status": final_status,
        "poll_error": _redact(submitter, poll_error) if poll_error is not None else None,
        "metadata_error": metadata_error,
        "evidence_directory": str(evidence_dir),
        "files": [
            "failure_summary.json",
            "job_metadata.json",
            "job_metadata_and_replica_logs.txt",
            "replica_logs.txt",
        ],
    }
    _write_json(evidence_dir / "failure_summary.json", summary)
    print("FAILURE_EVIDENCE", evidence_dir, flush=True)
    if receipt:
        print(receipt, end="" if receipt.endswith("\n") else "\n", flush=True)
    if metadata_error:
        print("RJOB_METADATA_READ_ERROR", metadata_error, flush=True)
    return evidence_dir


def extract_replica_log_records(receipt: str) -> str:
    """Return only explicit replica-log records from a metadata receipt.

    ``REPLICA_LOG_TAIL`` records contain a marker followed by the provider's
    multiline log body. ``REPLICA_LOG_READ_ERROR`` is a single-line record.
    Output before the first explicit record is submitter/status noise and must
    not be copied into ``replica_logs.txt``.
    """
    records: list[str] = []
    in_tail = False
    for line in receipt.splitlines(keepends=True):
        if line.startswith("REPLICA_LOG_TAIL "):
            records.append(line)
            in_tail = True
        elif line.startswith("REPLICA_LOG_READ_ERROR"):
            records.append(line)
            in_tail = False
        elif in_tail:
            records.append(line)
    return "".join(records)


@contextmanager
def capture_submitted_workers(backend_type: Any, callback: Any):
    original_submit = backend_type.submit

    def submit_and_capture(self, *args: Any, **kwargs: Any):
        workers = original_submit(self, *args, **kwargs)
        callback(workers)
        return workers

    backend_type.submit = submit_and_capture
    try:
        yield
    finally:
        backend_type.submit = original_submit


def _worker_job_name(workers: Any) -> str | None:
    try:
        return workers.rjob.meta.name
    except AttributeError:
        return None


def submit(device: str) -> int:
    get_gpu_device(device)
    plan = build_plan(device)
    if os.environ.get("STEPMIND_BACKEND") != "rjob":
        raise RuntimeError("Initialize StepMind first; STEPMIND_BACKEND must be rjob")
    if not os.environ.get("BRAINPP_ACCESS_KEY") or not os.environ.get("BRAINPP_SECRET_KEY"):
        raise RuntimeError("Personal RJob credentials must be initialized before submission")
    os.environ["EXP_ID"] = plan["experiment_id"]
    submitter = existing_submitter()
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import spawn_tasks
    from steptron.utils.stepmind_control import RJobBackend

    resources = plan["submission"]["resource_constructor_arguments"]
    os.chdir(ROOT)
    captured_workers: Any = None

    def remember_workers(workers: Any) -> None:
        nonlocal captured_workers
        captured_workers = workers

    final_status = "spawn_error"
    poll_error: str | None = None
    job_name = "<submission-unavailable>"
    try:
        with capture_submitted_workers(RJobBackend, remember_workers):
            workers = spawn_tasks(
                ResourceConfig(**resources),
                **plan["submission"]["spawn_tasks_arguments"],
            )
            if captured_workers is None:
                remember_workers(workers)
            job_name = _worker_job_name(captured_workers) or job_name
            print("RJOB_NAME", _redact(submitter, job_name), flush=True)
            try:
                final_status = workers.poll()
            except Exception as error:
                final_status = "poll_error"
                poll_error = _redact(submitter, f"{type(error).__name__}: {error}")
    except Exception as error:
        final_status = "spawn_error"
        poll_error = _redact(submitter, f"{type(error).__name__}: {error}")
        job_name = _worker_job_name(captured_workers) or job_name
        print("SPAWN_ERROR", poll_error, flush=True)

    print("FINAL_STATUS", final_status, flush=True)
    failure_statuses = {"failed", "killed", "stopped", "unknown", "poll_error", "spawn_error"}
    if final_status in failure_statuses:
        try:
            _persist_failure_evidence(
                submitter,
                job_name,
                final_status,
                poll_error=poll_error,
            )
        except Exception as error:
            print(
                "FAILURE_EVIDENCE_WRITE_ERROR",
                _redact(submitter, f"{type(error).__name__}: {error}"),
                flush=True,
            )
    else:
        try:
            submitter.print_job_metadata(job_name)
        except Exception as error:
            print(
                "RJOB_METADATA_READ_ERROR",
                _redact(submitter, f"{type(error).__name__}: {error}"),
                flush=True,
            )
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
    mode.add_argument("--preflight", action="store_true", help="print the zero-GPU exact-image preflight plan")
    args = parser.parse_args(argv)
    if args.submit:
        return submit(args.device)
    if args.preflight:
        print(json.dumps(build_preflight_plan(args.device), indent=2, ensure_ascii=False))
        return 0
    print(json.dumps(build_plan(args.device), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
