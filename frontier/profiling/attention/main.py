"""
Attention Profiling Main Entry Point.

This module provides the main entry point for profiling attention operations
for LLM inference simulation.

Multi-GPU modes:
    1. Ray mode (default): Uses Ray for distributed profiling across GPUs
    2. Non-Ray mode (--disable_ray): Uses torch.multiprocessing for multi-GPU support
       - When --num_gpus > 1: Spawns multiple processes, each bound to a different GPU
       - When --num_gpus = 1: Single GPU sequential execution (original behavior)

Usage:
    # Single GPU mode (recommended for small tasks)
    python -m frontier.profiling.attention.main \\
        --models meta-llama/Llama-2-7b-hf \\
        --num_gpus 1 \\
        --disable_ray \\
        --output_dir data/profiling/vllm/v0.10.2

    # Multi-GPU mode (recommended for large tasks)
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    python -m frontier.profiling.attention.main \\
        --models meta-llama/Llama-2-7b-hf \\
        --num_gpus 4 \\
        --disable_ray \\
        --output_dir data/profiling/vllm/v0.10.2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import pandas as pd
from tqdm import tqdm

try:
    import torch
except ImportError:
    torch = None

from frontier.profiling.attention.cli import parse_args
from frontier.profiling.common.version_args import resolve_output_root
from frontier.profiling.common.vllm_compat import check_vllm_version
# Conditionally import ray - only needed when not using --disable_ray
try:
    import ray

    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    ray = None

from frontier.attention.families import DENSE_ATTENTION_FAMILY
from frontier.attention.profiling_mapping import (
    validate_attention_profiling_dataframe,
)
from frontier.attention.string_coercion import coerce_truthy_bool
from frontier.model_architectures import MODEL_ARCHITECTURE_REGISTRY
from frontier.profiling.attention.standalone.backends.factory import AttentionBackend
from frontier.profiling.common.parallel_config import ParallelConfig

from frontier.profiling.attention.standalone.attention_input import AttentionInput
from frontier.profiling.attention.standalone.metadata_utils import add_chunked_prefill_metadata
from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.attention.standalone.input_grids import (
    get_attention_input_combinations,
    get_max_num_blocks,
    get_mixed_prefill_input_combinations,
    get_online_grid_mixed_prefill_input_combinations,
    get_true_mixed_attention_input_combinations,
    _resolve_profile_max_model_len,
)
from frontier.profiling.common.offline_provenance import (
    OfflineProvenanceError,
    RawInputSpec,
    extract_probe_log_metadata,
    quarantine_or_raise,
    validate_offline_lineage,
    write_offline_provenance_sidecar,
)
from frontier.profiling.common.output_paths import (
    build_profile_method_output_path,
    build_profiling_output_path,
)
from frontier.profiling.common.profile_method import (
    profile_method_to_measurement_type,
    require_profiling_dependencies,
)
from frontier.profiling.common.worker_attestation import (
    detect_platform,
    ensure_unverified_runtime_output_allowed,
    run_preflight_version_and_dependency_checks,
    sidecar_path_for,
    validate_worker_payloads_or_quarantine,
    write_unverified_debug_quarantine,
    write_verified_provenance_sidecar,
)
from frontier.provenance.contract import LaunchTopology, get_operation_contract


def _ensure_torch_available():
    if torch is None:
        raise ImportError(
            "Attention profiling requires torch. Install the dedicated GPU profiling "
            "environment before running this entrypoint."
        )
    return torch


def _get_available_gpus(num_gpus: int) -> List[int]:
    """
    Get list of available GPU IDs based on CUDA_VISIBLE_DEVICES and num_gpus.

    IMPORTANT: This function avoids calling torch.cuda.device_count() in the main
    process to prevent early CUDA initialization, which can interfere with
    multi-GPU multiprocessing.

    Returns:
        List of GPU IDs to use for profiling
    """
    # Check CUDA_VISIBLE_DEVICES
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible:
        # Parse CUDA_VISIBLE_DEVICES
        available = [int(x.strip()) for x in cuda_visible.split(",") if x.strip()]
    else:
        # Avoid calling torch.cuda.device_count() in main process.
        # Require nvidia-smi evidence instead of guessing GPU indices.
        try:
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                available = [
                    int(x.strip()) for x in result.stdout.strip().split("\n") if x.strip()
                ]
            else:
                raise RuntimeError(
                    "Unable to discover GPUs with nvidia-smi. Set "
                    "CUDA_VISIBLE_DEVICES explicitly or fix nvidia-smi before "
                    "running attention profiling. "
                    f"nvidia-smi stderr: {result.stderr.strip()}"
                )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Unable to discover GPUs with nvidia-smi because nvidia-smi was "
                "not found. Set CUDA_VISIBLE_DEVICES explicitly or fix nvidia-smi "
                "before running attention profiling."
            ) from exc

        if not available:
            raise RuntimeError(
                "Unable to discover GPUs with nvidia-smi because it returned no "
                "GPU indices. Set CUDA_VISIBLE_DEVICES explicitly or fix nvidia-smi "
                "before running attention profiling."
            )

    if len(available) < num_gpus:
        raise RuntimeError(
            f"Requested {num_gpus} GPUs but only found {len(available)} visible GPUs "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')})."
        )

    return available[:num_gpus]


# Global variable to track if CUDA has been initialized in this process
_CUDA_INITIALIZED = False
_CUDA_GPU_ID = None


_WORKER_PROCESS_ATTESTATIONS: Dict[Tuple[int, int], Dict[str, Any]] = {}


class _QuarantineWritten(Exception):
    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(str(path))


def _resolve_attention_executed_provider(attention_backend: Any) -> Tuple[str, str]:
    backend_name = (
        attention_backend.value
        if isinstance(attention_backend, AttentionBackend)
        else str(attention_backend)
    )
    if backend_name == AttentionBackend.FLASHINFER.value:
        return "standalone_flashinfer", "standalone_flashinfer"
    if backend_name == AttentionBackend.VLLM_ROCM.value:
        return "standalone_vllm_rocm", "standalone_vllm_rocm"
    return backend_name, f"standalone_{backend_name.lower()}"


def _collect_attention_suppressed_paths(args: argparse.Namespace) -> Tuple[Path, ...]:
    suppressed: list[Path] = [
        Path(args.output_dir) / "compute" / args.device / "attention_config.yaml"
    ]
    for model in getattr(args, "models", ()) or ():
        for op_name in ("attention", "attention_mixed", "attention_true_mixed", "attention_combined"):
            path = build_profile_method_output_path(
                output_root=args.output_dir,
                profiling_type="compute",
                hardware=args.device,
                model_name=model,
                op_name=op_name,
                profile_method=args.profile_method,
            )
            suppressed.append(path)
            suppressed.append(sidecar_path_for(path))
    return tuple(suppressed)


def _quarantine_attention_on_error(
    attestation_state: Dict[str, Any],
    *,
    launcher: str,
    world_size: int,
    tp_size: int,
    platform: str,
    error: Exception,
) -> None:
    topology = LaunchTopology(
        launcher=launcher,
        world_size=world_size,
        nnodes=1,
        nproc_per_node=world_size,
        tp_size=max(1, int(tp_size)),
        logical_tp_emulation=(int(tp_size) > 1 and int(world_size) == 1),
    )
    executed_provider, _ = _resolve_attention_executed_provider(
        attestation_state["attention_backend"]
    )
    quarantine_path = write_unverified_debug_quarantine(
        target_path=attestation_state["target_path"],
        default_stem="attention",
        vllm_version_label=attestation_state["vllm_version"],
        producer_family="attention",
        op_family="attention",
        execution_mode="standalone",
        executed_provider=executed_provider,
        errors=(str(error),),
        suppressed_production_paths=attestation_state["suppressed_paths"],
        launch_topology=topology,
        extra={"platform": platform},
    )
    raise _QuarantineWritten(quarantine_path) from error


def _validate_attention_worker_payloads(
    payloads: list[dict],
    *,
    attestation_state: Dict[str, Any] | None,
    launcher: str,
    world_size: int,
    tp_size: int,
    platform: str,
) -> None:
    if attestation_state is None:
        return
    topology = LaunchTopology(
        launcher=launcher,
        world_size=world_size,
        nnodes=1,
        nproc_per_node=world_size,
        tp_size=max(1, int(tp_size)),
        logical_tp_emulation=(int(tp_size) > 1 and int(world_size) == 1),
    )
    validated_receipts, quarantine_path = validate_worker_payloads_or_quarantine(
        payloads,
        allow_unverified_runtime=bool(attestation_state.get("allow_unverified_runtime", False)),
        target_path=attestation_state["target_path"],
        default_stem="attention",
        vllm_version_label=attestation_state["vllm_version"],
        platform=platform,
        producer_family="attention",
        op_family="attention",
        execution_mode="standalone",
        launch_topology=topology,
        suppressed_production_paths=attestation_state["suppressed_paths"],
        require_timing_admissible=True,
        allow_shared_device_uuid=(int(world_size) == 1),
    )
    if quarantine_path is not None:
        raise _QuarantineWritten(quarantine_path)
    attestation_state["last_topology"] = topology
    attestation_state["last_receipts"] = validated_receipts
    attestation_state["last_platform"] = platform


def _attest_ray_attention_wrappers(
    model_wrappers: list[Any],
    *,
    args: argparse.Namespace,
    tp_size: int,
    attestation_state: Dict[str, Any] | None,
) -> None:
    if attestation_state is None:
        return
    try:
        receipt_payloads = ray.get(
            [
                wrapper.attest_runtime.remote(
                    worker_kind="ray_actor",
                    global_rank=rank_idx,
                    local_rank=rank_idx,
                    vllm_version=args.vllm_version,
                )
                for rank_idx, wrapper in enumerate(model_wrappers)
            ]
        )
    except Exception as exc:
        if attestation_state.get("allow_unverified_runtime"):
            _quarantine_attention_on_error(
                attestation_state,
                launcher="ray",
                world_size=len(model_wrappers),
                tp_size=tp_size,
                platform=detect_platform(torch),
                error=exc,
            )
        raise
    _validate_attention_worker_payloads(
        receipt_payloads,
        attestation_state=attestation_state,
        launcher="ray",
        world_size=len(model_wrappers),
        tp_size=tp_size,
        platform=detect_platform(torch),
    )


def _attest_single_attention_wrapper(
    wrapper: Any,
    *,
    args: argparse.Namespace,
    tp_size: int,
    attestation_state: Dict[str, Any] | None,
) -> None:
    if attestation_state is None:
        return
    try:
        receipt_payload = wrapper.attest_runtime(
            worker_kind="driver",
            global_rank=0,
            local_rank=0,
            vllm_version=args.vllm_version,
        )
    except Exception as exc:
        if attestation_state.get("allow_unverified_runtime"):
            _quarantine_attention_on_error(
                attestation_state,
                launcher="single_process",
                world_size=1,
                tp_size=tp_size,
                platform=detect_platform(torch),
                error=exc,
            )
        raise
    _validate_attention_worker_payloads(
        [receipt_payload],
        attestation_state=attestation_state,
        launcher="single_process",
        world_size=1,
        tp_size=tp_size,
        platform=detect_platform(torch),
    )


def _worker_attest_attention_task(
    task_args: Tuple[int, int, Dict[str, Any], Dict[str, Any]],
) -> Dict[str, Any]:
    """Attest a ProcessPoolExecutor attention worker once per worker process."""
    global _CUDA_INITIALIZED, _CUDA_GPU_ID
    torch_module = _ensure_torch_available()
    from frontier.profiling.attention.standalone.attention_wrapper import AttentionWrapper

    gpu_id, gpu_local_idx, model_config_dict, wrapper_args = task_args
    if not _CUDA_INITIALIZED:
        raise RuntimeError(
            f"Worker received attestation for GPU {gpu_id} before GPU initializer ran."
        )
    if _CUDA_GPU_ID != gpu_id:
        raise RuntimeError(
            f"Worker initialized with GPU {_CUDA_GPU_ID} but received attestation for GPU {gpu_id}."
        )
    if torch_module.cuda.current_device() != gpu_local_idx:
        raise RuntimeError(
            f"Worker current device {torch_module.cuda.current_device()} does not match expected local index {gpu_local_idx}."
        )
    key = (os.getpid(), gpu_id)
    if key in _WORKER_PROCESS_ATTESTATIONS:
        return _WORKER_PROCESS_ATTESTATIONS[key]
    wrapper = AttentionWrapper(
        model_config=ModelConfig(**model_config_dict),
        parallel_config=ParallelConfig(
            tensor_parallel_size=wrapper_args["tensor_parallel_size"],
            pipeline_parallel_size=1,
        ),
        max_num_blocks=wrapper_args["max_num_blocks"],
        max_model_len=wrapper_args["max_model_len"],
        block_size=wrapper_args["block_size"],
        attention_backend=wrapper_args["attention_backend"],
        dtype=wrapper_args["dtype"],
        profile_method=wrapper_args.get("profile_method", "record_function"),
        output_dir=wrapper_args["output_dir"],
        vllm_version=wrapper_args["vllm_version"],
    )
    receipt = wrapper.attest_runtime(
        worker_kind="process_pool_worker",
        global_rank=int(wrapper_args.get("global_rank", gpu_local_idx)),
        local_rank=gpu_local_idx,
        vllm_version=wrapper_args["vllm_version"],
    )
    _WORKER_PROCESS_ATTESTATIONS[key] = receipt
    return receipt


def _attest_process_pool_executors(
    executors: list[ProcessPoolExecutor],
    available_gpus: list[int],
    gpu_local_idx_map: dict[int, int],
    model_config_dict: dict[str, Any],
    wrapper_args: dict[str, Any],
    *,
    tp_size: int,
    attestation_state: Dict[str, Any] | None,
) -> None:
    if attestation_state is None:
        return
    attest_futures = [
        executor.submit(
            _worker_attest_attention_task,
            (
                gpu_id,
                gpu_local_idx_map[gpu_id],
                model_config_dict,
                {**wrapper_args, "global_rank": rank_idx},
            ),
        )
        for rank_idx, (executor, gpu_id) in enumerate(zip(executors, available_gpus))
    ]
    try:
        receipt_payloads = [future.result() for future in attest_futures]
    except Exception as exc:
        if attestation_state.get("allow_unverified_runtime"):
            _quarantine_attention_on_error(
                attestation_state,
                launcher="process_pool",
                world_size=len(available_gpus),
                tp_size=tp_size,
                platform=detect_platform(torch),
                error=exc,
            )
        raise
    _validate_attention_worker_payloads(
        receipt_payloads,
        attestation_state=attestation_state,
        launcher="process_pool",
        world_size=len(available_gpus),
        tp_size=tp_size,
        platform=detect_platform(torch),
    )


def _write_attention_sidecar(
    *,
    primary_artifact_path: Path,
    artifact_paths: Tuple[Path, ...],
    attestation_state: Dict[str, Any],
    args: argparse.Namespace,
    model_name: str,
    model_architecture_profile: str,
    quant_signature: str,
    precision_str: str,
    measurement_type: str,
) -> None:
    executed_provider, standalone_stamp = _resolve_attention_executed_provider(
        args.attention_backend
    )
    write_verified_provenance_sidecar(
        primary_artifact_path=primary_artifact_path,
        artifact_paths=artifact_paths,
        vllm_version_label=args.vllm_version,
        platform=attestation_state["last_platform"],
        op_family="attention",
        producer_family="attention",
        execution_mode="standalone",
        measurement_family=measurement_type,
        launch_topology=attestation_state["last_topology"],
        participant_receipts=attestation_state["last_receipts"],
        device_sku=args.device,
        model_name=model_name,
        model_architecture_profile=model_architecture_profile,
        quant_signature=quant_signature,
        standalone_stamp=standalone_stamp,
        kernel_provenance=standalone_stamp,
        allow_shared_device_uuid=(attestation_state["last_topology"].world_size == 1),
        v1_sidecar={
            "model_name": model_name,
            "device": args.device,
            "precision": precision_str,
            "attention_backend": str(args.attention_backend),
            "executed_provider": executed_provider,
            "profile_method": args.profile_method,
            "measurement_type": measurement_type,
            "standalone_stamp": standalone_stamp,
            "kernel_provenance": standalone_stamp,
        },
    )


def _worker_init_gpu(gpu_id: int, gpu_local_idx: int) -> None:
    """
    Initialize worker process with specific GPU binding.

    This function must be called BEFORE any profiling task runs in the worker.
    Bind by local CUDA index from the parent visible set instead of mutating
    CUDA_VISIBLE_DEVICES at runtime.
    """
    global _CUDA_INITIALIZED, _CUDA_GPU_ID
    torch_module = _ensure_torch_available()

    if _CUDA_INITIALIZED:
        if _CUDA_GPU_ID != gpu_id:
            raise RuntimeError(
                f"Worker already initialized with GPU {_CUDA_GPU_ID}, cannot reinitialize for GPU {gpu_id}."
            )
        return

    torch_module.cuda.set_device(gpu_local_idx)
    _CUDA_INITIALIZED = True
    _CUDA_GPU_ID = gpu_id


def _worker_profile_attention_task(
    task_args: Tuple[int, int, Dict[str, Any], Dict[str, Any], Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Worker function for multiprocessing attention profiling.

    Args:
        task_args: Tuple of (gpu_id, model_config_dict, wrapper_args, input_dict)

    Returns:
        Profiling result dictionary.
    """
    global _CUDA_INITIALIZED, _CUDA_GPU_ID
    torch_module = _ensure_torch_available()
    from frontier.profiling.attention.standalone.attention_wrapper import AttentionWrapper

    gpu_id, gpu_local_idx, model_config_dict, wrapper_args, input_dict = task_args

    if not _CUDA_INITIALIZED:
        raise RuntimeError(
            f"Worker received task for GPU {gpu_id} before GPU initializer ran."
        )

    if _CUDA_GPU_ID != gpu_id:
        # This worker was initialized with a different GPU
        # This should not happen with proper task distribution
        raise RuntimeError(
            f"Worker initialized with GPU {_CUDA_GPU_ID} but received task for GPU {gpu_id}. "
            f"This indicates a task distribution bug."
        )
    if torch_module.cuda.current_device() != gpu_local_idx:
        raise RuntimeError(
            f"Worker current device {torch_module.cuda.current_device()} does not match expected local index {gpu_local_idx}."
        )

    # Reconstruct ModelConfig from dict
    model_config = ModelConfig(**model_config_dict)

    # Reconstruct ParallelConfig
    parallel_config = ParallelConfig(
        tensor_parallel_size=wrapper_args["tensor_parallel_size"],
        pipeline_parallel_size=1,
    )

    # Reconstruct AttentionInput
    attention_input = AttentionInput(
        batch_size=input_dict["batch_size"],
        prefill_chunk_size=input_dict["prefill_chunk_size"],
        kv_cache_size=input_dict["kv_cache_size"],
        is_prefill=input_dict["is_prefill"],
    )

    # Create wrapper and run profiling
    wrapper = AttentionWrapper(
        model_config=model_config,
        parallel_config=parallel_config,
        max_num_blocks=wrapper_args["max_num_blocks"],
        max_model_len=wrapper_args["max_model_len"],
        block_size=wrapper_args["block_size"],
        attention_backend=wrapper_args["attention_backend"],
        dtype=wrapper_args["dtype"],
        profile_method=wrapper_args.get("profile_method", "record_function"),
        output_dir=wrapper_args["output_dir"],
        vllm_version=wrapper_args["vllm_version"],
    )

    result = wrapper.profile(attention_input)
    return result


def _worker_profile_mixed_attention_task(
    task_args: Tuple[int, int, Dict[str, Any], Dict[str, Any], Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Worker function for multiprocessing mixed-batch attention profiling.

    Args:
        task_args: Tuple of (gpu_id, model_config_dict, wrapper_args, mixed_input_dict)

    Returns:
        Profiling result dictionary.
    """
    from frontier.profiling.attention.standalone.mixed_attention_input import MixedAttentionInput
    torch_module = _ensure_torch_available()
    from frontier.profiling.attention.standalone.attention_wrapper import AttentionWrapper

    gpu_id, gpu_local_idx, model_config_dict, wrapper_args, mixed_input_dict = task_args

    global _CUDA_INITIALIZED, _CUDA_GPU_ID
    if not _CUDA_INITIALIZED:
        raise RuntimeError(
            f"Worker received mixed task for GPU {gpu_id} before GPU initializer ran."
        )

    if _CUDA_GPU_ID != gpu_id:
        raise RuntimeError(
            f"Worker initialized with GPU {_CUDA_GPU_ID} but received task for GPU {gpu_id}. "
            f"This indicates a task distribution bug."
        )
    if torch_module.cuda.current_device() != gpu_local_idx:
        raise RuntimeError(
            f"Worker current device {torch_module.cuda.current_device()} does not match expected local index {gpu_local_idx}."
        )

    # Reconstruct ModelConfig from dict
    model_config = ModelConfig(**model_config_dict)

    # Reconstruct ParallelConfig
    parallel_config = ParallelConfig(
        tensor_parallel_size=wrapper_args["tensor_parallel_size"],
        pipeline_parallel_size=1,
    )

    # Reconstruct MixedAttentionInput
    mixed_input = MixedAttentionInput(
        seq_lens=list(mixed_input_dict["seq_lens"]),
        kv_cache_size=mixed_input_dict["kv_cache_size"],
        mode=mixed_input_dict["mode"],
    )

    # Create wrapper and run profiling
    wrapper = AttentionWrapper(
        model_config=model_config,
        parallel_config=parallel_config,
        max_num_blocks=wrapper_args["max_num_blocks"],
        max_model_len=wrapper_args["max_model_len"],
        block_size=wrapper_args["block_size"],
        attention_backend=wrapper_args["attention_backend"],
        dtype=wrapper_args["dtype"],
        profile_method=wrapper_args.get("profile_method", "record_function"),
        output_dir=wrapper_args["output_dir"],
        vllm_version=wrapper_args["vllm_version"],
    )

    result = wrapper.profile_mixed(mixed_input)
    return result


def _worker_profile_true_mixed_attention_task(
    task_args: Tuple[int, int, Dict[str, Any], Dict[str, Any], Dict[str, Any]]
) -> Dict[str, Any]:
    """Worker function for multiprocessing true mixed-batch attention profiling."""
    from frontier.profiling.attention.standalone.true_mixed_batch_input import TrueMixedBatchInput
    torch_module = _ensure_torch_available()
    from frontier.profiling.attention.standalone.attention_wrapper import AttentionWrapper

    gpu_id, gpu_local_idx, model_config_dict, wrapper_args, true_mixed_input_dict = task_args

    global _CUDA_INITIALIZED, _CUDA_GPU_ID
    if not _CUDA_INITIALIZED:
        raise RuntimeError(
            f"Worker received true mixed task for GPU {gpu_id} before GPU initializer ran."
        )
    if _CUDA_GPU_ID != gpu_id:
        raise RuntimeError(
            f"Worker initialized with GPU {_CUDA_GPU_ID} but received task for GPU {gpu_id}. "
            f"This indicates a task distribution bug."
        )
    if torch_module.cuda.current_device() != gpu_local_idx:
        raise RuntimeError(
            f"Worker current device {torch_module.cuda.current_device()} does not match expected local index {gpu_local_idx}."
        )

    model_config = ModelConfig(**model_config_dict)
    parallel_config = ParallelConfig(
        tensor_parallel_size=wrapper_args["tensor_parallel_size"],
        pipeline_parallel_size=1,
    )
    true_mixed_input = TrueMixedBatchInput(
        prefill_seq_lens=list(true_mixed_input_dict["prefill_seq_lens"]),
        prefill_kv_cache_sizes=list(true_mixed_input_dict["prefill_kv_cache_sizes"]),
        decode_kv_cache_sizes=list(true_mixed_input_dict["decode_kv_cache_sizes"]),
    )

    wrapper = AttentionWrapper(
        model_config=model_config,
        parallel_config=parallel_config,
        max_num_blocks=wrapper_args["max_num_blocks"],
        max_model_len=wrapper_args["max_model_len"],
        block_size=wrapper_args["block_size"],
        attention_backend=wrapper_args["attention_backend"],
        dtype=wrapper_args["dtype"],
        profile_method=wrapper_args.get("profile_method", "record_function"),
        output_dir=wrapper_args["output_dir"],
        vllm_version=wrapper_args["vllm_version"],
    )

    return wrapper.profile_true_mixed(true_mixed_input)


def _precision_to_torch_dtype(precision: str) -> torch.dtype:
    torch_module = _ensure_torch_available()
    precision = precision.upper()
    if precision == "FP16":
        return torch_module.float16
    if precision == "BF16":
        return torch_module.bfloat16
    if precision == "FP32":
        return torch_module.float32
    raise ValueError(f"Unsupported precision type: {precision}")


def _resolve_precision_for_model(
    model_config: ModelConfig, requested_precision: Optional[str], model: str
) -> Tuple[Any, str]:
    config_precision = ModelConfig._dtype_to_str(model_config.dtype)
    if requested_precision is None:
        return model_config.dtype, config_precision
    requested = str(requested_precision).upper()
    if requested != config_precision:
        raise ValueError(
            f"Profiling precision mismatch for {model}: requested={requested}, model_config={config_precision}"
        )
    if torch is None:
        return requested.lower(), config_precision
    return _precision_to_torch_dtype(requested), config_precision


def _resolve_model_arch_for_metadata(model_config: ModelConfig) -> str:
    model_arch = getattr(model_config, "model_arch", None)
    if model_arch is None:
        return "generic"
    model_arch = str(model_arch).strip()
    if model_arch == "":
        return "generic"
    return model_arch


def _resolve_fp8_settings(
    model_config: ModelConfig,
    use_fp8: Optional[bool],
    block_shape: Optional[List[int]],
    model: str,
) -> Tuple[bool, Optional[List[int]]]:
    config_method = None
    config_block_shape = None
    quant_config = model_config.quantization_config
    if quant_config is not None:
        config_method = quant_config.quant_method
        if config_method == "fp8" and quant_config.weight_block_size is not None:
            config_block_shape = list(quant_config.weight_block_size)
    config_use_fp8 = config_method == "fp8"

    if use_fp8 is not None or block_shape is not None:
        requested_use_fp8 = use_fp8 if use_fp8 is not None else config_use_fp8
        requested_block_shape = block_shape if block_shape is not None else config_block_shape
        if requested_use_fp8 != config_use_fp8 or requested_block_shape != config_block_shape:
            raise ValueError(
                f"FP8 quantization config mismatch for {model}: requested=(use_fp8={use_fp8}, block_shape={block_shape}), "
                f"model_config=(quant_method={config_method}, block_shape={config_block_shape})"
            )
    return config_use_fp8, config_block_shape


def _validate_cli_conflicts(args: argparse.Namespace) -> None:
    """Validate unsupported argument combinations with fail-fast behavior."""
    if hasattr(args, "max_seq_len") and hasattr(args, "max_model_len"):
        _resolve_profile_max_model_len(args.max_seq_len, args.max_model_len)
    if args.profile_only_prefill and args.profile_only_decode:
        raise ValueError(
            "profile_only_prefill and profile_only_decode cannot both be enabled."
        )
    if args.profile_only_prefill and args.decode_kv_cache_size_list is not None:
        raise ValueError(
            "--decode_kv_cache_size_list cannot be combined with --profile_only_prefill."
        )
    if args.enable_true_mixed and (args.profile_only_prefill or args.profile_only_decode):
        raise ValueError(
            "--enable_true_mixed requires profiling both prefill and decode in the same batch. "
            "It is only valid for co-location mixed-batch profiling and cannot be combined with "
            "--profile_only_prefill or --profile_only_decode."
        )
    if args.attention_backend == "FLASHINFER_MLA" and args.vllm_mla_cuda_op_log is None:
        raise ValueError(
            "--attention_backend FLASHINFER_MLA requires --vllm_mla_cuda_op_log. "
            "Frontier does not yet provide a native FlashInfer MLA profiling backend."
        )
    if args.vllm_mla_cuda_op_log is not None:
        if len(args.models) != 1:
            raise ValueError("--vllm_mla_cuda_op_log requires exactly one model.")
        if len(args.num_tensor_parallel_workers) != 1:
            raise ValueError(
                "--vllm_mla_cuda_op_log requires exactly one tensor parallel size."
            )
        if args.attention_backend != "FLASHINFER_MLA":
            raise ValueError(
                "--vllm_mla_cuda_op_log requires --attention_backend FLASHINFER_MLA."
            )
        if args.enable_mixed_prefill or args.enable_true_mixed:
            raise ValueError(
                "--vllm_mla_cuda_op_log cannot be combined with mixed profiling modes."
            )


def _filter_standard_attention_inputs_by_memory(
    input_combinations: List[AttentionInput],
    max_num_blocks: int,
    block_size: int,
    model: str,
    tensor_parallel_size: int,
    explicit_decode_kv_cache_sizes: Optional[List[int]] = None,
) -> Tuple[List[AttentionInput], Set[int]]:
    """Filter standard attention inputs and report target-local explicit drops.

    Automatic profiling points are allowed to disappear when a selected
    model/tensor-parallel target has insufficient physical KV capacity. Explicit
    decode KV points follow the same per-target filtering policy, but every
    discarded explicit point is surfaced as a warning so that the resulting CSV
    coverage is visible to the caller.
    """
    explicit_kv_values = {
        int(value) for value in (explicit_decode_kv_cache_sizes or [])
    }
    filtered_inputs: List[AttentionInput] = []
    retained_explicit_kv: Set[int] = set()
    discarded_explicit_inputs: List[AttentionInput] = []

    for input_combination in input_combinations:
        under_memory_limit = input_combination.is_under_memory_limit(
            max_num_blocks, block_size
        )
        if under_memory_limit:
            filtered_inputs.append(input_combination)

        if (
            not input_combination.is_prefill
            and input_combination.kv_cache_size in explicit_kv_values
        ):
            if under_memory_limit:
                retained_explicit_kv.add(input_combination.kv_cache_size)
            else:
                discarded_explicit_inputs.append(input_combination)

    if discarded_explicit_inputs:
        discarded_values = sorted(
            {item.kv_cache_size for item in discarded_explicit_inputs}
        )
        retained_values = sorted(retained_explicit_kv)
        warnings.warn(
            "Standard attention memory filtering discarded "
            f"{len(discarded_explicit_inputs)} combination(s) for explicit "
            f"decode KV values={discarded_values}; model={model!r}, "
            f"tensor_parallel_size={tensor_parallel_size}, "
            f"physical_capacity={max_num_blocks} blocks of {block_size} tokens. "
            f"Retained explicit KV values for this target={retained_values}. "
            "The discarded rows were omitted for this target; other selected "
            "targets may retain them.",
            RuntimeWarning,
            stacklevel=2,
        )

    return filtered_inputs, retained_explicit_kv


def _validate_explicit_decode_kv_coverage(
    explicit_decode_kv_cache_sizes: Optional[List[int]],
    retained_explicit_kv: Set[int],
    target_capacities: Dict[Tuple[str, int], int],
) -> None:
    """Fail only when no selected target can profile an explicit KV value."""
    if not explicit_decode_kv_cache_sizes:
        return

    requested_values = {int(value) for value in explicit_decode_kv_cache_sizes}
    missing_values = sorted(requested_values - set(retained_explicit_kv))
    if not missing_values:
        return

    capacity_details = ", ".join(
        f"{model!r}/TP={tensor_parallel_size}: {capacity} tokens"
        for (model, tensor_parallel_size), capacity in sorted(
            target_capacities.items(),
            key=lambda item: (item[0][0], item[0][1]),
        )
    )
    raise ValueError(
        "no physically legal pairing for explicit decode KV values "
        f"{missing_values} across the selected model/TP targets; "
        f"target capacities: {capacity_details or '<none>'}."
    )


def _attach_attention_output_metadata(
    df: pd.DataFrame,
    *,
    precision_str: str,
    model_arch: str,
    model_architecture_profile: str,
    quant_signature: str,
    measurement_type: str,
) -> pd.DataFrame:
    """Attach profiling metadata columns to an attention profiling dataframe."""
    if df.empty:
        return df
    output_df = df.copy()

    _fill_metadata_column(output_df, "profiling_precision", precision_str)
    _fill_metadata_column(output_df, "measurement_type", measurement_type)
    _fill_metadata_column(output_df, "model_arch", model_arch)
    _fill_metadata_column(
        output_df,
        "model_architecture_profile",
        model_architecture_profile,
    )
    _fill_metadata_column(output_df, "quant_signature", quant_signature)
    return output_df


def _fill_metadata_column(
    output_df: pd.DataFrame,
    column_name: str,
    expected_value: str,
) -> None:
    """Fill blank metadata cells and fail fast on conflicting non-blank values."""

    if column_name not in output_df.columns:
        output_df[column_name] = expected_value
        return

    normalized = (
        output_df[column_name]
        .replace(r"^\s*$", pd.NA, regex=True)
        .fillna(expected_value)
    )
    conflicting_values = sorted(
        {
            str(value)
            for value in normalized.dropna().unique()
            if str(value) != expected_value
        }
    )
    if conflicting_values:
        raise ValueError(
            f"{column_name} contains conflicting metadata values "
            f"{conflicting_values}; expected {expected_value!r}."
        )
    output_df[column_name] = normalized


def _prepare_standard_attention_output_dataframe(
    df: pd.DataFrame,
    *,
    precision_str: str,
    model_arch: str,
    model_architecture_profile: str,
    quant_signature: str,
    measurement_type: str,
) -> pd.DataFrame:
    output_df = _attach_attention_output_metadata(
        df,
        precision_str=precision_str,
        model_arch=model_arch,
        model_architecture_profile=model_architecture_profile,
        quant_signature=quant_signature,
        measurement_type=measurement_type,
    )
    validate_attention_profiling_dataframe(
        output_df,
        DENSE_ATTENTION_FAMILY,
        measurement_type=measurement_type,
    )
    return output_df


def _resolve_vllm_mla_model_architecture_profile(
    model_name: str,
    explicit_profile: str | None,
) -> str:
    """Resolve the architecture profile for vLLM MLA import without silent defaults."""

    if explicit_profile is not None:
        normalized_profile = explicit_profile.strip().lower()
        if not normalized_profile:
            raise ValueError("model_architecture_profile must be non-empty.")
        return MODEL_ARCHITECTURE_REGISTRY.get(normalized_profile).profile_id

    try:
        return ModelConfig.from_model_name(
            model_name
        ).get_model_architecture_profile().profile_id
    except ValueError as exc:
        raise ValueError(
            "--vllm_mla_cuda_op_log requires a resolvable model config or an "
            "explicit --model_architecture_profile. This import path must not "
            "silently write a generic architecture profile."
        ) from exc


def _run_vllm_mla_profile_import(args: argparse.Namespace) -> Path:
    """Import vLLM MLA measured rows into the canonical attention profiling CSV."""

    from frontier.profiling.attention.standalone.vllm_mla_profile_importer import (
        build_frontier_mla_profile_dataframe,
        build_mla_profile_groundtruth_comparison,
        load_vllm_mla_rows,
    )

    _validate_cli_conflicts(args)
    model = args.models[0]
    precision_str = str(args.precision or "BF16").lower()
    model_arch = str(getattr(args, "model_arch", None) or "deepseek_v2")
    model_architecture_profile = _resolve_vllm_mla_model_architecture_profile(
        model,
        getattr(args, "model_architecture_profile", None),
    )
    measurement_type = profile_method_to_measurement_type(args.profile_method).value
    vllm_version = getattr(args, "vllm_version", None)
    if not isinstance(vllm_version, str) or not vllm_version.strip():
        raise OfflineProvenanceError(
            "--vllm_version is required for --vllm_mla_cuda_op_log offline import"
        )

    output_file = build_profile_method_output_path(
        output_root=args.output_dir,
        profiling_type="compute",
        hardware=args.device,
        model_name=model,
        op_name="attention",
        profile_method=args.profile_method,
    )
    comparison_file = output_file.with_name(
        f"{output_file.stem}_vllm_mla_groundtruth_comparison.csv"
    )
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    suppressed_paths = (
        output_file,
        sidecar_path_for(output_file),
        comparison_file,
        sidecar_path_for(comparison_file),
    )
    ensure_unverified_runtime_output_allowed(
        (output_file, *suppressed_paths),
        allow_unverified_runtime=allow_unverified,
    )

    input_path = Path(args.vllm_mla_cuda_op_log)
    expected_sha = getattr(args, "parent_input_sha256", None)
    expected_map = {input_path: expected_sha} if expected_sha else None
    source_rev = getattr(args, "source_revision", None)
    inline_meta: list[dict] = []
    if input_path.is_file():
        _, inline_meta = extract_probe_log_metadata(input_path)

    try:
        lineage = validate_offline_lineage(
            vllm_version_label=vllm_version,
            op_family="attention",
            producer_family="attention",
            executed_provider="vllm_mla_cuda_op_log",
            raw_inputs=(RawInputSpec(role="cuda_op_log", path=input_path),),
            device_sku=args.device,
            explicit_parent_evidence=getattr(args, "parent_evidence", None),
            expected_input_sha256=expected_map,
            inline_engine_records=inline_meta,
            expected_nodes=getattr(args, "expected_nodes", None) or (),
            expected_cells=getattr(args, "expected_cells", None) or (),
            tp_size=int(args.num_tensor_parallel_workers[0]),
            source_revision=source_rev,
        )
        vllm_rows = load_vllm_mla_rows(input_path)
        df = build_frontier_mla_profile_dataframe(
            vllm_rows,
            model_name=model,
            model_arch=model_arch,
            precision=precision_str,
            quant_signature="none",
            measurement_type=measurement_type,
            num_tensor_parallel_workers=args.num_tensor_parallel_workers[0],
            max_model_len=args.max_model_len,
        )
        df = _attach_attention_output_metadata(
            df,
            precision_str=precision_str,
            model_arch=model_arch,
            model_architecture_profile=model_architecture_profile,
            quant_signature="none",
            measurement_type=measurement_type,
        )
        # This is an import round-trip check against the same vLLM rows, not an
        # independent simulator-accuracy benchmark.
        comparison_df = build_mla_profile_groundtruth_comparison(vllm_rows, df)
    except (ValueError, FileNotFoundError) as exc:
        return quarantine_or_raise(
            allow_unverified_runtime=allow_unverified,
            error=exc,
            target_path=output_file,
            default_stem=output_file.stem,
            vllm_version_label=vllm_version,
            producer_family="attention",
            op_family="attention",
            executed_provider="vllm_mla_cuda_op_log",
            suppressed_production_paths=suppressed_paths,
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    comparison_df.to_csv(comparison_file, index=False)
    write_offline_provenance_sidecar(
        primary_artifact_path=output_file,
        artifact_paths=(output_file, comparison_file),
        lineage=lineage,
        producer_family="attention",
        op_family="attention",
        executed_provider="vllm_mla_cuda_op_log",
        measurement_family=measurement_type,
        model_name=model,
        model_architecture_profile=model_architecture_profile,
        quant_signature="none",
        source_revision=source_rev,
        v1_sidecar={
            "model_name": model,
            "model_arch": model_arch,
            "profile_method": args.profile_method,
            "measurement_type": measurement_type,
            "comparison_file": comparison_file.name,
        },
    )
    print(f"Saved vLLM MLA imported attention results to {output_file}")
    print(f"Saved vLLM MLA groundtruth comparison to {comparison_file}")
    return output_file


def _normalize_partition_contract(
    df: pd.DataFrame,
    *,
    is_true_mixed_batch_default: bool,
    is_mixed_batch_default: bool,
) -> pd.DataFrame:
    """Normalize required marker columns for combined attention outputs."""
    if df.empty:
        return df
    output_df = df.copy()
    def _normalize_bool_series(series: pd.Series, default: bool) -> pd.Series:
        normalized = coerce_truthy_bool(series)
        return normalized.where(~series.isna(), default)

    if "is_true_mixed_batch" not in output_df.columns:
        output_df["is_true_mixed_batch"] = is_true_mixed_batch_default
    else:
        output_df["is_true_mixed_batch"] = _normalize_bool_series(
            output_df["is_true_mixed_batch"],
            is_true_mixed_batch_default,
        )
    if "is_mixed_batch" not in output_df.columns:
        output_df["is_mixed_batch"] = is_mixed_batch_default
    else:
        output_df["is_mixed_batch"] = _normalize_bool_series(
            output_df["is_mixed_batch"],
            is_mixed_batch_default,
        )
    return output_df


def _build_attention_combined_df(
    standard_df: pd.DataFrame,
    mixed_prefill_df: pd.DataFrame,
    true_mixed_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build combined attention dataframe with deterministic schema markers."""
    partitions = []
    if not standard_df.empty:
        partitions.append(
            _normalize_partition_contract(
                standard_df,
                is_true_mixed_batch_default=False,
                is_mixed_batch_default=False,
            )
        )
    if not mixed_prefill_df.empty:
        partitions.append(
            _normalize_partition_contract(
                mixed_prefill_df,
                is_true_mixed_batch_default=False,
                is_mixed_batch_default=True,
            )
        )
    if not true_mixed_df.empty:
        partitions.append(
            _normalize_partition_contract(
                true_mixed_df,
                is_true_mixed_batch_default=True,
                is_mixed_batch_default=False,
            )
        )
    if not partitions:
        return pd.DataFrame()
    return pd.concat(partitions, ignore_index=True)


def profile_model(
    args: argparse.Namespace,
    model: str,
    num_tensor_parallel_workers: int,
    input_combinations: List[AttentionInput],
    max_num_blocks: int,
    dtype: torch.dtype,
    pbar: Any,
    attestation_state: Dict[str, Any] | None = None,
):
    """
    Profile standard attention operations for a given model.

    Multi-GPU support:
    - Ray mode: Uses Ray actors for distributed profiling
    - Non-Ray mode with num_gpus > 1: Uses ProcessPoolExecutor for multi-GPU profiling
    - Non-Ray mode with num_gpus = 1: Sequential single-GPU profiling
    """
    from frontier.profiling.attention.standalone.attention_wrapper import AttentionWrapper

    model_config = ModelConfig.from_model_name(model)
    resolved_dtype, _ = _resolve_precision_for_model(model_config, args.precision, model)
    dtype = resolved_dtype
    parallel_config = ParallelConfig(
        tensor_parallel_size=num_tensor_parallel_workers,
        pipeline_parallel_size=1,
    )

    all_results = []

    # Determine available GPUs for non-Ray mode
    available_gpus = _get_available_gpus(args.num_gpus)
    actual_num_gpus = len(available_gpus)

    if actual_num_gpus < args.num_gpus:
        raise RuntimeError(
            f"Requested {args.num_gpus} GPUs but only found {actual_num_gpus} visible (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}). "
            "Please adjust --num_gpus or CUDA_VISIBLE_DEVICES."
        )

    # Common wrapper arguments
    wrapper_args = {
        "tensor_parallel_size": num_tensor_parallel_workers,
        "max_num_blocks": max_num_blocks,
        "max_model_len": args.max_model_len,
        "block_size": args.block_size,
        "attention_backend": args.attention_backend,
        "dtype": dtype,
        "profile_method": args.profile_method,
        "output_dir": args.output_dir,
        "vllm_version": args.vllm_version,
    }

    # Convert model_config to dict for multiprocessing serialization
    model_config_dict = model_config.to_dict()

    if not args.disable_ray:
        # Ray mode
        if not RAY_AVAILABLE:
            raise RuntimeError("Ray is not available. Use --disable_ray flag.")

        promises = []
        model_wrapper_actor = ray.remote(
            num_cpus=1,
            num_gpus=1,
        )(
            AttentionWrapper,
        ).options(runtime_env={"env_vars": {"KINETO_LOG_LEVEL": "5"}})

        model_wrappers = [
            model_wrapper_actor.remote(
                model_config,
                parallel_config,
                max_num_blocks,
                args.max_model_len,
                args.block_size,
                args.attention_backend,
                dtype,
                args.profile_method,
                args.output_dir,
                args.vllm_version,
            )
            for _ in range(args.num_gpus)
        ]
        _attest_ray_attention_wrappers(
            model_wrappers,
            args=args,
            tp_size=num_tensor_parallel_workers,
            attestation_state=attestation_state,
        )

        for attention_input in input_combinations:
            worker_id = len(promises) % args.num_gpus
            promise = model_wrappers[worker_id].profile.remote(attention_input)
            promises.append(promise)

            if len(promises) >= args.num_gpus:
                results = ray.get(promises)
                all_results.extend(results)
                promises = []

            pbar.update(1)

        if promises:
            results = ray.get(promises)
            all_results.extend(results)

    elif actual_num_gpus > 1:
        # Non-Ray multi-GPU mode: use multiple single-worker executors
        # Each executor is bound to a specific GPU
        gpu_local_idx_map = {
            gpu_id: local_idx for local_idx, gpu_id in enumerate(available_gpus)
        }
        tasks_by_gpu = {gpu_id: [] for gpu_id in available_gpus}
        for idx, attention_input in enumerate(input_combinations):
            gpu_id = available_gpus[idx % actual_num_gpus]
            gpu_local_idx = gpu_local_idx_map[gpu_id]
            input_dict = {
                "batch_size": attention_input.batch_size,
                "prefill_chunk_size": attention_input.prefill_chunk_size,
                "kv_cache_size": attention_input.kv_cache_size,
                "is_prefill": attention_input.is_prefill,
            }
            tasks_by_gpu[gpu_id].append(
                (gpu_id, gpu_local_idx, model_config_dict, wrapper_args, input_dict)
            )

        ctx = mp.get_context('spawn')
        executors = []
        all_futures = []
        future_to_task = {}
        try:
            for gpu_id in available_gpus:
                executor = ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=ctx,
                    initializer=_worker_init_gpu,
                    initargs=(gpu_id, gpu_local_idx_map[gpu_id]),
                )
                executors.append(executor)
            _attest_process_pool_executors(
                executors,
                available_gpus,
                gpu_local_idx_map,
                model_config_dict,
                wrapper_args,
                tp_size=num_tensor_parallel_workers,
                attestation_state=attestation_state,
            )
            for executor, gpu_id in zip(executors, available_gpus):
                for task in tasks_by_gpu[gpu_id]:
                    future = executor.submit(_worker_profile_attention_task, task)
                    all_futures.append(future)
                    future_to_task[future] = task

            for future in as_completed(all_futures):
                try:
                    result = future.result()
                    all_results.append(result)
                except Exception as e:
                    task = future_to_task[future]
                    input_dict = task[4]
                    raise RuntimeError(
                        "Attention profiling task failed for "
                        f"prefill_chunk_size={input_dict['prefill_chunk_size']}, "
                        f"kv_cache_size={input_dict['kv_cache_size']}, "
                        f"batch_size={input_dict['batch_size']}, "
                        f"is_prefill={input_dict['is_prefill']}."
                    ) from e
                pbar.update(1)
        except KeyboardInterrupt:
            print(
                "[INFO] KeyboardInterrupt received in attention multi-GPU profiling. "
                "Cleaning up worker processes..."
            )
            raise
        finally:
            for executor in executors:
                executor.shutdown(wait=True, cancel_futures=True)
    else:
        # Single-GPU sequential mode
        os.environ["CUDA_VISIBLE_DEVICES"] = str(available_gpus[0])
        torch_module = _ensure_torch_available()
        torch_module.cuda.set_device(0)

        wrapper = AttentionWrapper(
            model_config=model_config,
            parallel_config=parallel_config,
            max_num_blocks=max_num_blocks,
            max_model_len=args.max_model_len,
            block_size=args.block_size,
            attention_backend=args.attention_backend,
            dtype=dtype,
            profile_method=args.profile_method,
            output_dir=args.output_dir,
            vllm_version=args.vllm_version,
        )
        _attest_single_attention_wrapper(
            wrapper,
            args=args,
            tp_size=num_tensor_parallel_workers,
            attestation_state=attestation_state,
        )

        for attention_input in input_combinations:
            result = wrapper.profile(attention_input)
            all_results.append(result)
            pbar.update(1)

    # Filter out None results
    all_results = list(filter(None, all_results))

    if not all_results:
        return pd.DataFrame()

    df = pd.DataFrame(all_results)
    # Expand time_stats column
    df = (
        pd.json_normalize(df["time_stats"])
        .add_prefix("time_stats.")
        .join(df.drop(columns=["time_stats"]))
    )
    df = add_chunked_prefill_metadata(df)
    return df


def profile_mixed_prefill(
    args: argparse.Namespace,
    model: str,
    num_tensor_parallel_workers: int,
    mixed_input_combinations: List,
    max_num_blocks: int,
    dtype: torch.dtype,
    pbar: Any,
    attestation_state: Dict[str, Any] | None = None,
):
    """
    Profile mixed-length batch prefill attention.

    This function profiles attention performance when batches contain
    multiple sequences with potentially different lengths.

    Multi-GPU support:
    - Ray mode: Uses Ray actors for distributed profiling
    - Non-Ray mode with num_gpus > 1: Uses ProcessPoolExecutor for multi-GPU profiling
    - Non-Ray mode with num_gpus = 1: Sequential single-GPU profiling

    Args:
        args: Command line arguments.
        model: Model name to profile.
        num_tensor_parallel_workers: Number of tensor parallel workers.
        mixed_input_combinations: List of MixedAttentionInput objects.
        max_num_blocks: Maximum number of KV cache blocks.
        dtype: Data type for tensors.
        pbar: Progress bar for tracking.

    Returns:
        DataFrame containing profiling results.
    """
    from frontier.profiling.attention.standalone.attention_wrapper import AttentionWrapper

    model_config = ModelConfig.from_model_name(model)
    resolved_dtype, _ = _resolve_precision_for_model(model_config, args.precision, model)
    dtype = resolved_dtype
    parallel_config = ParallelConfig(
        tensor_parallel_size=num_tensor_parallel_workers,
        pipeline_parallel_size=1,
    )

    all_results = []

    # Determine available GPUs for non-Ray mode
    available_gpus = _get_available_gpus(args.num_gpus)
    actual_num_gpus = len(available_gpus)

    # Common wrapper arguments
    wrapper_args = {
        "tensor_parallel_size": num_tensor_parallel_workers,
        "max_num_blocks": max_num_blocks,
        "max_model_len": args.max_model_len,
        "block_size": args.block_size,
        "attention_backend": args.attention_backend,
        "dtype": dtype,
        "profile_method": args.profile_method,
        "output_dir": args.output_dir,
        "vllm_version": args.vllm_version,
    }

    # Convert model_config to dict for multiprocessing serialization
    model_config_dict = model_config.to_dict()

    if not args.disable_ray:
        # Ray mode
        if not RAY_AVAILABLE:
            raise RuntimeError("Ray is not available. Use --disable_ray flag.")

        promises = []
        model_wrapper_actor = ray.remote(
            num_cpus=1,
            num_gpus=1,
        )(
            AttentionWrapper,
        ).options(runtime_env={"env_vars": {"KINETO_LOG_LEVEL": "5"}})

        model_wrappers = [
            model_wrapper_actor.remote(
                model_config,
                parallel_config,
                max_num_blocks,
                args.max_model_len,
                args.block_size,
                args.attention_backend,
                dtype,
                args.profile_method,
                args.output_dir,
                args.vllm_version,
            )
            for _ in range(args.num_gpus)
        ]
        _attest_ray_attention_wrappers(
            model_wrappers,
            args=args,
            tp_size=num_tensor_parallel_workers,
            attestation_state=attestation_state,
        )

        for mixed_input in mixed_input_combinations:
            worker_id = len(promises) % args.num_gpus
            promise = model_wrappers[worker_id].profile_mixed.remote(mixed_input)
            promises.append(promise)

            if len(promises) >= args.num_gpus:
                results = ray.get(promises)
                all_results.extend(results)
                promises = []

            pbar.update(1)

        if promises:
            results = ray.get(promises)
            all_results.extend(results)

    elif actual_num_gpus > 1:
        # Non-Ray multi-GPU mode: use multiple single-worker executors
        # Each executor is bound to a specific GPU
        gpu_local_idx_map = {
            gpu_id: local_idx for local_idx, gpu_id in enumerate(available_gpus)
        }
        tasks_by_gpu = {gpu_id: [] for gpu_id in available_gpus}
        for idx, mixed_input in enumerate(mixed_input_combinations):
            gpu_id = available_gpus[idx % actual_num_gpus]
            gpu_local_idx = gpu_local_idx_map[gpu_id]
            mixed_input_dict = {
                "seq_lens": list(mixed_input.seq_lens),
                "kv_cache_size": mixed_input.kv_cache_size,
                "mode": mixed_input.mode,
            }
            tasks_by_gpu[gpu_id].append(
                (gpu_id, gpu_local_idx, model_config_dict, wrapper_args, mixed_input_dict)
            )

        ctx = mp.get_context('spawn')
        executors = []
        all_futures = []
        future_to_task = {}
        try:
            for gpu_id in available_gpus:
                executor = ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=ctx,
                    initializer=_worker_init_gpu,
                    initargs=(gpu_id, gpu_local_idx_map[gpu_id]),
                )
                executors.append(executor)
            _attest_process_pool_executors(
                executors,
                available_gpus,
                gpu_local_idx_map,
                model_config_dict,
                wrapper_args,
                tp_size=num_tensor_parallel_workers,
                attestation_state=attestation_state,
            )
            for executor, gpu_id in zip(executors, available_gpus):
                for task in tasks_by_gpu[gpu_id]:
                    future = executor.submit(_worker_profile_mixed_attention_task, task)
                    all_futures.append(future)
                    future_to_task[future] = task

            for future in as_completed(all_futures):
                try:
                    result = future.result()
                    all_results.append(result)
                except Exception as e:
                    task = future_to_task[future]
                    input_dict = task[4]
                    raise RuntimeError(
                        "Mixed attention profiling task failed for "
                        f"seq_lens={input_dict['seq_lens']}, "
                        f"kv_cache_size={input_dict['kv_cache_size']}, "
                        f"mode={input_dict['mode']}."
                    ) from e
                pbar.update(1)
        except KeyboardInterrupt:
            print(
                "[INFO] KeyboardInterrupt received in mixed attention multi-GPU profiling. "
                "Cleaning up worker processes..."
            )
            raise
        finally:
            for executor in executors:
                executor.shutdown(wait=True, cancel_futures=True)
    else:
        # Single-GPU sequential mode
        os.environ["CUDA_VISIBLE_DEVICES"] = str(available_gpus[0])
        torch_module = _ensure_torch_available()
        torch_module.cuda.set_device(0)

        wrapper = AttentionWrapper(
            model_config=model_config,
            parallel_config=parallel_config,
            max_num_blocks=max_num_blocks,
            max_model_len=args.max_model_len,
            block_size=args.block_size,
            attention_backend=args.attention_backend,
            dtype=dtype,
            profile_method=args.profile_method,
            output_dir=args.output_dir,
            vllm_version=args.vllm_version,
        )
        _attest_single_attention_wrapper(
            wrapper,
            args=args,
            tp_size=num_tensor_parallel_workers,
            attestation_state=attestation_state,
        )

        for mixed_input in mixed_input_combinations:
            result = wrapper.profile_mixed(mixed_input)
            all_results.append(result)
            pbar.update(1)

    # Filter out None results
    all_results = list(filter(None, all_results))

    if not all_results:
        return pd.DataFrame()

    # Convert to DataFrame
    df = pd.DataFrame(all_results)

    # Expand time_stats column
    df = (
        pd.json_normalize(df["time_stats"])
        .add_prefix("time_stats.")
        .join(df.drop(columns=["time_stats"]))
    )
    df = add_chunked_prefill_metadata(df)

    return df


def profile_true_mixed_batches(
    args: argparse.Namespace,
    model: str,
    num_tensor_parallel_workers: int,
    true_mixed_input_combinations: List,
    max_num_blocks: int,
    dtype: torch.dtype,
    pbar: Any,
    attestation_state: Dict[str, Any] | None = None,
):
    """Profile true mixed prefill+decode batches."""
    from frontier.profiling.attention.standalone.attention_wrapper import AttentionWrapper

    model_config = ModelConfig.from_model_name(model)
    parallel_config = ParallelConfig(
        tensor_parallel_size=num_tensor_parallel_workers,
        pipeline_parallel_size=1,
    )

    all_results = []
    available_gpus = _get_available_gpus(args.num_gpus)
    actual_num_gpus = len(available_gpus)

    wrapper_args = {
        "tensor_parallel_size": num_tensor_parallel_workers,
        "max_num_blocks": max_num_blocks,
        "max_model_len": args.max_model_len,
        "block_size": args.block_size,
        "attention_backend": args.attention_backend,
        "dtype": dtype,
        "profile_method": args.profile_method,
        "output_dir": args.output_dir,
        "vllm_version": args.vllm_version,
    }
    model_config_dict = model_config.to_dict()

    if not args.disable_ray:
        if not RAY_AVAILABLE:
            raise RuntimeError("Ray is not available. Use --disable_ray flag.")
        promises = []
        model_wrapper_actor = ray.remote(num_cpus=1, num_gpus=1)(AttentionWrapper).options(
            runtime_env={"env_vars": {"KINETO_LOG_LEVEL": "5"}}
        )
        model_wrappers = [
            model_wrapper_actor.remote(
                model_config,
                parallel_config,
                max_num_blocks,
                args.max_model_len,
                args.block_size,
                args.attention_backend,
                dtype,
                args.profile_method,
                args.output_dir,
                args.vllm_version,
            )
            for _ in range(args.num_gpus)
        ]
        _attest_ray_attention_wrappers(
            model_wrappers,
            args=args,
            tp_size=num_tensor_parallel_workers,
            attestation_state=attestation_state,
        )
        for true_mixed_input in true_mixed_input_combinations:
            worker_id = len(promises) % args.num_gpus
            promise = model_wrappers[worker_id].profile_true_mixed.remote(true_mixed_input)
            promises.append(promise)
            if len(promises) >= args.num_gpus:
                all_results.extend(ray.get(promises))
                promises = []
            pbar.update(1)
        if promises:
            all_results.extend(ray.get(promises))
    elif actual_num_gpus > 1:
        gpu_local_idx_map = {
            gpu_id: local_idx for local_idx, gpu_id in enumerate(available_gpus)
        }
        tasks_by_gpu = {gpu_id: [] for gpu_id in available_gpus}
        for idx, true_mixed_input in enumerate(true_mixed_input_combinations):
            gpu_id = available_gpus[idx % actual_num_gpus]
            gpu_local_idx = gpu_local_idx_map[gpu_id]
            true_mixed_input_dict = {
                "prefill_seq_lens": list(true_mixed_input.prefill_seq_lens),
                "prefill_kv_cache_sizes": list(true_mixed_input.prefill_kv_cache_sizes),
                "decode_kv_cache_sizes": list(true_mixed_input.decode_kv_cache_sizes),
            }
            tasks_by_gpu[gpu_id].append(
                (
                    gpu_id,
                    gpu_local_idx,
                    model_config_dict,
                    wrapper_args,
                    true_mixed_input_dict,
                )
            )

        ctx = mp.get_context("spawn")
        executors = []
        all_futures = []
        future_to_task = {}
        try:
            for gpu_id in available_gpus:
                executor = ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=ctx,
                    initializer=_worker_init_gpu,
                    initargs=(gpu_id, gpu_local_idx_map[gpu_id]),
                )
                executors.append(executor)
            _attest_process_pool_executors(
                executors,
                available_gpus,
                gpu_local_idx_map,
                model_config_dict,
                wrapper_args,
                tp_size=num_tensor_parallel_workers,
                attestation_state=attestation_state,
            )
            for executor, gpu_id in zip(executors, available_gpus):
                for task in tasks_by_gpu[gpu_id]:
                    future = executor.submit(_worker_profile_true_mixed_attention_task, task)
                    all_futures.append(future)
                    future_to_task[future] = task
            for future in as_completed(all_futures):
                try:
                    all_results.append(future.result())
                except Exception as e:
                    task = future_to_task[future]
                    input_dict = task[4]
                    raise RuntimeError(
                        "True mixed attention profiling task failed for "
                        f"prefill_seq_lens={input_dict['prefill_seq_lens']}, "
                        f"prefill_kv_cache_sizes={input_dict['prefill_kv_cache_sizes']}, "
                        f"decode_kv_cache_sizes={input_dict['decode_kv_cache_sizes']}."
                    ) from e
                pbar.update(1)
        except KeyboardInterrupt:
            print(
                "[INFO] KeyboardInterrupt received in true mixed attention multi-GPU profiling. "
                "Cleaning up worker processes..."
            )
            raise
        finally:
            for executor in executors:
                executor.shutdown(wait=True, cancel_futures=True)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(available_gpus[0])
        torch_module = _ensure_torch_available()
        torch_module.cuda.set_device(0)
        wrapper = AttentionWrapper(
            model_config=model_config,
            parallel_config=parallel_config,
            max_num_blocks=max_num_blocks,
            max_model_len=args.max_model_len,
            block_size=args.block_size,
            attention_backend=args.attention_backend,
            dtype=dtype,
            profile_method=args.profile_method,
            output_dir=args.output_dir,
            vllm_version=args.vllm_version,
        )
        _attest_single_attention_wrapper(
            wrapper,
            args=args,
            tp_size=num_tensor_parallel_workers,
            attestation_state=attestation_state,
        )
        for true_mixed_input in true_mixed_input_combinations:
            all_results.append(wrapper.profile_true_mixed(true_mixed_input))
            pbar.update(1)

    all_results = list(filter(None, all_results))
    if not all_results:
        return pd.DataFrame()

    df = pd.DataFrame(all_results)
    df = (
        pd.json_normalize(df["time_stats"])
        .add_prefix("time_stats.")
        .join(df.drop(columns=["time_stats"]))
    )
    df = add_chunked_prefill_metadata(df)
    return df


def _validate_sweep_args(args: argparse.Namespace) -> tuple[str, int]:
    if not (args.disable_ray and args.num_gpus == 1 and len(args.models) == 1
            and len(args.num_tensor_parallel_workers) == 1):
        raise ValueError("An attention sweep profiles one model and TP size on one GPU (--disable_ray)")
    model, = args.models
    tp, = args.num_tensor_parallel_workers
    if (args.enable_mixed_prefill or args.enable_true_mixed or args.profile_only_prefill
            or args.profile_only_decode or args.batch_size_list or args.decode_kv_cache_size_list):
        raise ValueError("A listed sweep defines its own attention phases and batch grid")
    return model, tp


def _build_attention_plan_grids(
    args: argparse.Namespace, *, verbose: bool = True
) -> tuple[list[AttentionInput], list, list]:
    input_combinations = get_attention_input_combinations(
        args.max_seq_len,
        args.min_batch_size,
        args.max_batch_size,
        args.profile_only_prefill,
        args.profile_only_decode,
        batch_size_list=args.batch_size_list,
        decode_kv_cache_size_list=args.decode_kv_cache_size_list,
        enable_chunked_prefill_grid_search=args.enable_chunked_prefill_grid_search,
        fixed_chunked_prefill_size=args.fixed_chunked_prefill_size,
        max_model_len=args.max_model_len,
    )

    mixed_input_combinations = []
    if args.enable_mixed_prefill:
        if verbose:
            print("\n=== Mixed-length Prefill Profiling Enabled ===")
            print(f"Strategy: {args.mixed_profile_strategy}")
        if args.mixed_profile_strategy == "online_grid":
            if verbose:
                print(
                    "Grid: "
                    f"batch_size=[{args.mixed_batch_size_min},{args.mixed_batch_size_max}], "
                    f"total_tokens=[{args.mixed_total_tokens_min},{args.mixed_total_tokens_max}], "
                    f"batch_size_list={args.mixed_batch_size_list}, "
                    f"total_tokens_list={args.mixed_total_tokens_list}, "
                    f"shapes_per_point={args.mixed_shapes_per_point}, "
                    f"kv_cache_sizes={args.mixed_kv_cache_size_list}"
                )
            mixed_input_combinations = get_online_grid_mixed_prefill_input_combinations(
                max_seq_len=args.max_seq_len,
                max_model_len=args.max_model_len,
                min_batch_size=args.mixed_batch_size_min,
                max_batch_size=args.mixed_batch_size_max,
                min_total_tokens=args.mixed_total_tokens_min,
                max_total_tokens=args.mixed_total_tokens_max,
                shapes_per_point=args.mixed_shapes_per_point,
                kv_cache_sizes=args.mixed_kv_cache_size_list,
                batch_size_list=args.mixed_batch_size_list,
                total_tokens_list=args.mixed_total_tokens_list,
            )
        else:
            if verbose:
                print(f"Mode: {args.mixed_mode}")
                print(f"Max batch size: {args.max_mixed_batch_size}")
                print(f"KV cache sizes: {args.mixed_kv_cache_size_list}")
            mixed_input_combinations = get_mixed_prefill_input_combinations(
                max_seq_len=args.max_seq_len,
                max_model_len=args.max_model_len,
                min_batch_size=2,
                max_batch_size=args.max_mixed_batch_size,
                mode=args.mixed_mode,
                num_samples_per_config=args.mixed_num_samples,
                kv_cache_sizes=args.mixed_kv_cache_size_list,
            )
        if verbose:
            print(f"Generated {len(mixed_input_combinations)} mixed-batch test cases")

    true_mixed_input_combinations = []
    if args.enable_true_mixed:
        if verbose:
            print("\n=== True Mixed-Batch Profiling Enabled (co-location only) ===")
            print(
                "Grid: "
                f"prefill_bs={args.true_mixed_prefill_batch_sizes}, "
                f"prefill_chunk={args.true_mixed_prefill_chunk_sizes}, "
                f"decode_bs={args.true_mixed_decode_batch_sizes}, "
                f"decode_kv={args.true_mixed_decode_kv_cache_sizes}, "
                f"prefill_kv={args.true_mixed_prefill_kv_cache_size}"
            )
        true_mixed_input_combinations = get_true_mixed_attention_input_combinations(
            max_seq_len=args.max_seq_len,
            max_model_len=args.max_model_len,
            prefill_batch_sizes=args.true_mixed_prefill_batch_sizes,
            prefill_chunk_sizes=args.true_mixed_prefill_chunk_sizes,
            decode_batch_sizes=args.true_mixed_decode_batch_sizes,
            decode_kv_cache_sizes=args.true_mixed_decode_kv_cache_sizes,
            prefill_kv_cache_size=args.true_mixed_prefill_kv_cache_size,
        )
        if verbose:
            print(f"Generated {len(true_mixed_input_combinations)} true mixed-batch test cases")

    return input_combinations, mixed_input_combinations, true_mixed_input_combinations


def _dry_run(args: argparse.Namespace) -> Dict[str, Any]:
    """Plan attention workloads purely on CPU without importing torch or vllm."""
    if args.vllm_mla_cuda_op_log is not None:
        model = args.models[0]
        architecture_profile = _resolve_vllm_mla_model_architecture_profile(
            model, getattr(args, "model_architecture_profile", None)
        )
        return {
            "mode": "vllm_mla_import",
            "vllm_version": args.vllm_version,
            "profile_method": args.profile_method,
            "attention_backend": args.attention_backend,
            "device": args.device,
            "output_dir": args.output_dir,
            "model": model,
            "model_architecture_profile": architecture_profile,
            "tensor_parallel_size": args.num_tensor_parallel_workers[0],
            "vllm_mla_cuda_op_log": str(args.vllm_mla_cuda_op_log),
        }

    if args.sweep_file is not None:
        from frontier.profiling.attention.standalone.true_mixed_batch_input import read_attention_sweep

        model, tp = _validate_sweep_args(args)
        model_config = ModelConfig.from_model_name(model)
        _, precision_str = _resolve_precision_for_model(model_config, args.precision, model)
        use_fp8, block_shape = _resolve_fp8_settings(
            model_config, args.use_fp8, args.block_shape, model
        )
        batches = read_attention_sweep(args.sweep_file, args.max_model_len, args.max_batch_size)
        return {
            "mode": "sweep",
            "vllm_version": args.vllm_version,
            "profile_method": args.profile_method,
            "attention_backend": args.attention_backend,
            "device": args.device,
            "output_dir": args.output_dir,
            "model": model,
            "precision": precision_str,
            "use_fp8": use_fp8,
            "block_shape": block_shape,
            "tensor_parallel_size": tp,
            "sweep_file": str(args.sweep_file),
            "profiled_steps": len(batches),
        }

    models_summary: Dict[str, Any] = {}
    input_combinations, mixed_input_combinations, true_mixed_input_combinations = (
        _build_attention_plan_grids(args, verbose=False)
    )
    standard_enabled = not args.enable_mixed_prefill or not args.profile_only_prefill
    standard_count = len(input_combinations) if standard_enabled else 0
    for model in args.models:
        model_config = ModelConfig.from_model_name(model)
        _, precision_str = _resolve_precision_for_model(model_config, args.precision, model)
        use_fp8, block_shape = _resolve_fp8_settings(
            model_config, args.use_fp8, args.block_shape, model
        )
        if model_config.num_layers % args.max_pipeline_parallel_size != 0:
            raise ValueError(
                f"Model {model} num_layers={model_config.num_layers} is not divisible by "
                f"max_pipeline_parallel_size={args.max_pipeline_parallel_size}"
            )
        for tp in args.num_tensor_parallel_workers:
            parallel = ParallelConfig(tensor_parallel_size=tp, pipeline_parallel_size=1)
            model_config.get_num_q_heads(parallel)
            model_config.get_num_kv_heads(parallel)
        per_tp_steps = standard_count + len(mixed_input_combinations) + len(true_mixed_input_combinations)
        models_summary[model] = {
            "attention_family": model_config.get_attention_family().family_id,
            "precision": precision_str,
            "use_fp8": use_fp8,
            "block_shape": block_shape,
            "tensor_parallel_sizes": list(args.num_tensor_parallel_workers),
            "standard_cases": standard_count,
            "mixed_prefill_cases": len(mixed_input_combinations),
            "true_mixed_cases": len(true_mixed_input_combinations),
            "profiled_steps": per_tp_steps * len(args.num_tensor_parallel_workers),
        }

    return {
        "mode": "grid",
        "vllm_version": args.vllm_version,
        "profile_method": args.profile_method,
        "attention_backend": args.attention_backend,
        "device": args.device,
        "output_dir": args.output_dir,
        "standard_cases": standard_count,
        "mixed_prefill_cases": len(mixed_input_combinations),
        "true_mixed_cases": len(true_mixed_input_combinations),
        "models": models_summary,
    }


def main():
    args = parse_args()
    _validate_cli_conflicts(args)
    if args.fixed_chunked_prefill_size == 0:
        raise ValueError(
            "fixed_chunked_prefill_size must be positive or -1 to disable chunking."
        )
    if args.dry_run:
        print(json.dumps(_dry_run(args), indent=2))
        return

    if args.vllm_mla_cuda_op_log is not None:
        resolve_output_root(args)
        _run_vllm_mla_profile_import(args)
        return

    resolve_output_root(args)
    allow_unverified_runtime = bool(getattr(args, "allow_unverified_runtime", False))
    suppressed_paths = _collect_attention_suppressed_paths(args)
    target_path = Path(args.output_dir) / "compute" / args.device
    ensure_unverified_runtime_output_allowed(
        [args.output_dir, target_path, *suppressed_paths],
        allow_unverified_runtime=allow_unverified_runtime,
    )
    executed_provider, _ = _resolve_attention_executed_provider(args.attention_backend)

    def _preflight_checks() -> None:
        if args.attention_backend == AttentionBackend.FLASHINFER.value:
            require_profiling_dependencies("attention", ("torch", "vllm", "flashinfer"))
        else:
            require_profiling_dependencies("attention", ("torch",))
        check_vllm_version(args.vllm_version)
        detected = detect_platform(torch)
        contract_platform = (
            detected
            if detected in ("cuda", "rocm")
            else (
                "rocm"
                if str(args.attention_backend) == AttentionBackend.VLLM_ROCM.value
                else "cuda"
            )
        )
        try:
            contract = get_operation_contract(
                vllm_version_label=args.vllm_version,
                platform=contract_platform,
                op_family="attention",
                mode="standalone",
            )
        except Exception as exc:
            raise RuntimeError(str(exc)) from exc
        if not contract.admissible_for_timing:
            raise RuntimeError(
                contract.blocked_reason
                or (
                    f"Standalone attention profiling is blocked for "
                    f"vllm_version={args.vllm_version!r}, platform={contract_platform!r}"
                )
            )

    quarantine_path = run_preflight_version_and_dependency_checks(
        allow_unverified_runtime=allow_unverified_runtime,
        target_path=target_path,
        default_stem="attention",
        vllm_version_label=args.vllm_version,
        producer_family="attention",
        op_family="attention",
        execution_mode="standalone",
        check_fn=_preflight_checks,
        executed_provider=executed_provider,
        suppressed_production_paths=suppressed_paths,
    )
    if quarantine_path is not None:
        return

    attestation_state: Dict[str, Any] = {
        "allow_unverified_runtime": allow_unverified_runtime,
        "target_path": target_path,
        "vllm_version": args.vllm_version,
        "attention_backend": args.attention_backend,
        "suppressed_paths": suppressed_paths,
    }

    os.makedirs(args.output_dir, exist_ok=True)

    # Display execution mode
    if args.disable_ray:
        available_gpus = _get_available_gpus(args.num_gpus)
        actual_num_gpus = len(available_gpus)
        if actual_num_gpus > 1:
            print(f"\n=== Multi-GPU Mode (ProcessPoolExecutor) ===")
            print(f"Using {actual_num_gpus} GPUs: {available_gpus}")
        else:
            print(f"\n=== Single-GPU Mode ===")
            print(f"Using GPU: {available_gpus[0]}")
    else:
        if not RAY_AVAILABLE:
            raise RuntimeError("Ray is not available. Use --disable_ray flag.")
        print(f"\n=== Ray Mode ===")
        print(f"Using {args.num_gpus} GPUs via Ray")

    model_configs = {}
    model_dtypes = {}
    model_precision_strs = {}
    for model in args.models:
        model_config = ModelConfig.from_model_name(model)
        dtype, precision_str = _resolve_precision_for_model(model_config, args.precision, model)
        _resolve_fp8_settings(model_config, args.use_fp8, args.block_shape, model)
        model_configs[model] = model_config
        model_dtypes[model] = dtype
        model_precision_strs[model] = precision_str

    if args.sweep_file is not None:
        from frontier.profiling.attention.standalone.true_mixed_batch_input import read_attention_sweep
        model, tp = _validate_sweep_args(args)
        batches = read_attention_sweep(args.sweep_file, args.max_model_len, args.max_batch_size)
        from frontier.profiling.common.confirmation import confirm_profiling_execution
        if not confirm_profiling_execution(module_name="Attention", config_sections=[("Sweep", [
                ("File", str(args.sweep_file)), ("Rows", str(len(batches)))])], skip_confirmation=args.skip_confirmation):
            return
        blocks = max(batch.required_blocks(args.block_size) for batch in batches)
        try:
            with tqdm(total=len(batches)) as progress:
                rows = profile_true_mixed_batches(
                    args,
                    model,
                    tp,
                    batches,
                    blocks,
                    model_dtypes[model],
                    progress,
                    attestation_state=attestation_state,
                )
        except _QuarantineWritten:
            return
        from frontier.profiling.common.repeated_timing import check_repeated_timing
        for op, requests in (("attn_prefill", "prefill_requests"), ("attn_decode", "decode_requests")):
            active = rows.loc[rows[requests] > 0]
            if not active.empty:
                check_repeated_timing(active, op)
        config = model_configs[model]
        precision_str = model_precision_strs[model]
        model_architecture_profile = config.get_model_architecture_profile().profile_id
        quant_signature = config.get_quant_signature()
        measurement_type = profile_method_to_measurement_type(args.profile_method).value
        rows = _prepare_standard_attention_output_dataframe(
            rows, precision_str=precision_str, model_arch=_resolve_model_arch_for_metadata(config),
            model_architecture_profile=model_architecture_profile,
            quant_signature=quant_signature,
            measurement_type=measurement_type,
        )
        path = build_profile_method_output_path(output_root=args.output_dir, profiling_type="compute",
            hardware=args.device, model_name=model, op_name="attention", profile_method=args.profile_method)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(path, index=False)
        _write_attention_sidecar(
            primary_artifact_path=path,
            artifact_paths=(path,),
            attestation_state=attestation_state,
            args=args,
            model_name=model,
            model_architecture_profile=model_architecture_profile,
            quant_signature=quant_signature,
            precision_str=precision_str,
            measurement_type=measurement_type,
        )
        return

    input_combinations, mixed_input_combinations, true_mixed_input_combinations = (
        _build_attention_plan_grids(args, verbose=True)
    )

    # Interactive confirmation before profiling
    from frontier.profiling.common.confirmation import (
        confirm_profiling_execution,
        build_attention_config_sections,
    )

    # Use first model for confirmation display
    first_model = args.models[0]
    first_model_config = model_configs[first_model]
    first_dtype = model_dtypes[first_model]
    first_precision_str = model_precision_strs[first_model]

    config_sections = build_attention_config_sections(
        args=args,
        model_config=first_model_config,
        input_combinations_count=len(input_combinations),
        mixed_combinations_count=len(mixed_input_combinations),
        true_mixed_combinations_count=len(true_mixed_input_combinations),
        precision_str=first_precision_str,
        torch_dtype=first_dtype,
    )

    if not confirm_profiling_execution(
        module_name="Attention",
        config_sections=config_sections,
        skip_confirmation=args.skip_confirmation,
    ):
        sys.exit(0)

    # Filter mixed combinations based on memory limits
    filtered_mixed_combinations = {}
    if args.enable_mixed_prefill:
        for model in args.models:
            model_config = model_configs[model]
            dtype = model_dtypes[model]
            for num_tensor_parallel_workers in args.num_tensor_parallel_workers:
                max_num_blocks = get_max_num_blocks(
                    model_config,
                    ParallelConfig(
                        tensor_parallel_size=num_tensor_parallel_workers,
                        pipeline_parallel_size=1,
                    ),
                    args.block_size,
                    dtype,
                    max_pipeline_parallel_size=args.max_pipeline_parallel_size,
                )
                
                filtered_mixed_combinations[(model, num_tensor_parallel_workers)] = list(
                    filter(
                        lambda mixed_input: mixed_input.is_under_memory_limit(
                            max_num_blocks, args.block_size
                        ),
                        mixed_input_combinations,
                    )
                )
        
        print(f"After memory filtering: {sum(len(v) for v in filtered_mixed_combinations.values())} test cases")

    # Filter true mixed combinations based on memory limits
    filtered_true_mixed_combinations = {}
    if args.enable_true_mixed:
        for model in args.models:
            model_config = model_configs[model]
            dtype = model_dtypes[model]
            for num_tensor_parallel_workers in args.num_tensor_parallel_workers:
                max_num_blocks = get_max_num_blocks(
                    model_config,
                    ParallelConfig(
                        tensor_parallel_size=num_tensor_parallel_workers,
                        pipeline_parallel_size=1,
                    ),
                    args.block_size,
                    dtype,
                    max_pipeline_parallel_size=args.max_pipeline_parallel_size,
                )

                filtered_true_mixed_combinations[(model, num_tensor_parallel_workers)] = list(
                    filter(
                        lambda true_mixed_input: true_mixed_input.is_under_memory_limit(
                            max_num_blocks, args.block_size
                        ),
                        true_mixed_input_combinations,
                    )
                )

        print(
            "After true-mixed memory filtering: "
            f"{sum(len(v) for v in filtered_true_mixed_combinations.values())} test cases"
        )

    # Filter standard combinations by memory
    total_combos = {}
    max_num_blocks_dict = {}
    explicit_decode_kv_retained: Set[int] = set()
    standard_target_capacities: Dict[Tuple[str, int], int] = {}
    for model in args.models:
        model_config = model_configs[model]
        dtype = model_dtypes[model]
        for num_tensor_parallel_workers in args.num_tensor_parallel_workers:
            max_num_blocks = get_max_num_blocks(
                model_config,
                ParallelConfig(
                    tensor_parallel_size=num_tensor_parallel_workers,
                    pipeline_parallel_size=1,
                ),
                args.block_size,
                dtype,
                max_pipeline_parallel_size=args.max_pipeline_parallel_size,
            )
            target_key = (model, num_tensor_parallel_workers)
            target_capacity = max_num_blocks * args.block_size
            max_num_blocks_dict[target_key] = max_num_blocks
            standard_target_capacities[target_key] = target_capacity
            (
                total_combos[target_key],
                retained_target_explicit_kv,
            ) = _filter_standard_attention_inputs_by_memory(
                input_combinations,
                max_num_blocks=max_num_blocks,
                block_size=args.block_size,
                model=model,
                tensor_parallel_size=num_tensor_parallel_workers,
                explicit_decode_kv_cache_sizes=args.decode_kv_cache_size_list,
            )
            explicit_decode_kv_retained.update(retained_target_explicit_kv)

    _validate_explicit_decode_kv_coverage(
        explicit_decode_kv_cache_sizes=args.decode_kv_cache_size_list,
        retained_explicit_kv=explicit_decode_kv_retained,
        target_capacities=standard_target_capacities,
    )
    if args.decode_kv_cache_size_list is not None:
        requested_explicit_kv = sorted(
            {int(value) for value in args.decode_kv_cache_size_list}
        )
        print(
            "Standard attention explicit decode KV coverage after physical "
            f"filtering: requested={requested_explicit_kv}, "
            f"retained={sorted(explicit_decode_kv_retained)}, "
            f"target_capacities={standard_target_capacities}"
        )

    # Calculate total work for progress bar
    total_work = sum(len(v) for v in total_combos.values())
    if args.enable_mixed_prefill:
        total_work += sum(len(v) for v in filtered_mixed_combinations.values())
    if args.enable_true_mixed:
        total_work += sum(len(v) for v in filtered_true_mixed_combinations.values())
    
    pbar = tqdm(total=total_work)

    try:
        for model in args.models:
            result_df = pd.DataFrame()
            mixed_result_df = pd.DataFrame()
            true_mixed_result_df = pd.DataFrame()

            for num_tensor_parallel_workers in args.num_tensor_parallel_workers:
                # Profile standard attention (single-sequence prefill + decode)
                if not args.enable_mixed_prefill or not args.profile_only_prefill:
                    standard_df = profile_model(
                        args,
                        model,
                        num_tensor_parallel_workers,
                        total_combos[(model, num_tensor_parallel_workers)],
                        max_num_blocks_dict[(model, num_tensor_parallel_workers)],
                        model_dtypes[model],
                        pbar,
                        attestation_state=attestation_state,
                    )
                    result_df = pd.concat([result_df, standard_df])

                # Profile mixed-length batch prefill
                if args.enable_mixed_prefill:
                    mixed_df = profile_mixed_prefill(
                        args,
                        model,
                        num_tensor_parallel_workers,
                        filtered_mixed_combinations[(model, num_tensor_parallel_workers)],
                        max_num_blocks_dict[(model, num_tensor_parallel_workers)],
                        model_dtypes[model],
                        pbar,
                        attestation_state=attestation_state,
                    )
                    mixed_result_df = pd.concat([mixed_result_df, mixed_df])

                # Profile true mixed prefill+decode batches (co-location scenario)
                if args.enable_true_mixed:
                    true_mixed_df = profile_true_mixed_batches(
                        args,
                        model,
                        num_tensor_parallel_workers,
                        filtered_true_mixed_combinations[(model, num_tensor_parallel_workers)],
                        max_num_blocks_dict[(model, num_tensor_parallel_workers)],
                        model_dtypes[model],
                        pbar,
                        attestation_state=attestation_state,
                    )
                    true_mixed_result_df = pd.concat([true_mixed_result_df, true_mixed_df])

            model_output_dir = build_profile_method_output_path(
                output_root=args.output_dir,
                profiling_type="compute",
                hardware=args.device,
                model_name=model,
                op_name="attention",
                profile_method=args.profile_method,
            ).parent
            model_output_dir.mkdir(parents=True, exist_ok=True)
            with (Path(args.output_dir) / "compute" / args.device / "attention_config.yaml").open(
                "w",
                encoding="utf-8",
            ) as config_file:
                import yaml

                yaml.dump(vars(args), config_file)

            # Load model config for metadata columns
            model_config = model_configs[model]
            precision_str = model_precision_strs[model]
            model_arch = _resolve_model_arch_for_metadata(model_config)
            model_architecture_profile = (
                model_config.get_model_architecture_profile().profile_id
            )
            quant_signature = model_config.get_quant_signature()
            measurement_type = profile_method_to_measurement_type(args.profile_method).value

            emitted_csvs: list[Path] = []

            # Save standard attention results
            if not result_df.empty:
                result_df = _prepare_standard_attention_output_dataframe(
                    result_df,
                    precision_str=precision_str,
                    model_arch=model_arch,
                    model_architecture_profile=model_architecture_profile,
                    quant_signature=quant_signature,
                    measurement_type=measurement_type,
                )
                output_file = build_profile_method_output_path(
                    output_root=args.output_dir,
                    profiling_type="compute",
                    hardware=args.device,
                    model_name=model,
                    op_name="attention",
                    profile_method=args.profile_method,
                )
                result_df.to_csv(output_file, index=False)
                emitted_csvs.append(output_file)
                print(f"\nSaved standard attention results to {output_file}")

            # Save mixed-batch results separately
            if not mixed_result_df.empty:
                mixed_result_df = _attach_attention_output_metadata(
                    mixed_result_df,
                    precision_str=precision_str,
                    model_arch=model_arch,
                    model_architecture_profile=model_architecture_profile,
                    quant_signature=quant_signature,
                    measurement_type=measurement_type,
                )
                mixed_output_file = build_profile_method_output_path(
                    output_root=args.output_dir,
                    profiling_type="compute",
                    hardware=args.device,
                    model_name=model,
                    op_name="attention_mixed",
                    profile_method=args.profile_method,
                )
                mixed_result_df.to_csv(mixed_output_file, index=False)
                emitted_csvs.append(mixed_output_file)
                print(f"Saved mixed-batch attention results to {mixed_output_file}")

            # Save true mixed-batch results separately
            if not true_mixed_result_df.empty:
                true_mixed_result_df = _attach_attention_output_metadata(
                    true_mixed_result_df,
                    precision_str=precision_str,
                    model_arch=model_arch,
                    model_architecture_profile=model_architecture_profile,
                    quant_signature=quant_signature,
                    measurement_type=measurement_type,
                )
                true_mixed_output_file = build_profile_method_output_path(
                    output_root=args.output_dir,
                    profiling_type="compute",
                    hardware=args.device,
                    model_name=model,
                    op_name="attention_true_mixed",
                    profile_method=args.profile_method,
                )
                true_mixed_result_df.to_csv(true_mixed_output_file, index=False)
                emitted_csvs.append(true_mixed_output_file)
                print(
                    "Saved true mixed-batch attention results to "
                    f"{true_mixed_output_file}"
                )

            # Always export a combined file when any partition is available.
            combined_df = _build_attention_combined_df(
                result_df,
                mixed_result_df,
                true_mixed_result_df,
            )
            if not combined_df.empty:
                combined_output_file = build_profile_method_output_path(
                    output_root=args.output_dir,
                    profiling_type="compute",
                    hardware=args.device,
                    model_name=model,
                    op_name="attention_combined",
                    profile_method=args.profile_method,
                )
                combined_df.to_csv(combined_output_file, index=False)
                emitted_csvs.append(combined_output_file)
                print(f"Saved combined results to {combined_output_file}")

            if emitted_csvs and "last_receipts" in attestation_state:
                for csv_path in emitted_csvs:
                    _write_attention_sidecar(
                        primary_artifact_path=csv_path,
                        artifact_paths=tuple(emitted_csvs),
                        attestation_state=attestation_state,
                        args=args,
                        model_name=model,
                        model_architecture_profile=model_architecture_profile,
                        quant_signature=quant_signature,
                        precision_str=precision_str,
                        measurement_type=measurement_type,
                    )
    except _QuarantineWritten:
        return
    finally:
        pbar.close()
    print("\n=== Profiling Complete ===")


if __name__ == "__main__":
    main()
