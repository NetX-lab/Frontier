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
    write_verified_provenance_sidecar,
)
from frontier.profiling.attention.runners import (
    infer_attention_platform,
    inspect_attention_runner_spec,
    load_attention_runner,
    resolve_attention_runner_spec,
)
from frontier.profiling.attention.runners.v0_10_2_standalone import (
    _QuarantineWritten,
    _attest_ray_attention_wrappers,
)
from frontier.profiling.vllm_adapters import bind_vllm_op_adapter
from frontier.provenance import StagedGenerationPublisher
from frontier.provenance.contract import get_operation_contract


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
    sidecar_output_path: Optional[Path] = None,
):
    spec = resolve_attention_runner_spec(args.vllm_version, args.attention_backend)
    executed_provider = spec.executed_provider
    standalone_stamp = executed_provider if spec.execution_mode == "standalone" else None
    return write_verified_provenance_sidecar(
        primary_artifact_path=primary_artifact_path,
        artifact_paths=artifact_paths,
        vllm_version_label=args.vllm_version,
        platform=attestation_state["last_platform"],
        op_family="attention",
        producer_family="attention",
        execution_mode=spec.execution_mode,
        verification_status=("unverified_debug" if spec.execution_mode == "native" else "verified"),
        extra_metadata=({"attention_backend": spec.attention_backend,
                         "native_executor_backend": attestation_state["native_executor"],
                         "representative_global_rank": 0,
                         "native_worker_capacities": [
                             {key: worker[key] for key in ("num_blocks", "block_size")}
                             for worker in attestation_state["native_workers"]]}
                        if spec.execution_mode == "native" else None),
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
        sidecar_output_path=sidecar_output_path,
    )


def _write_diagnostic_tables(tables, attestation_state, args, model,
                             architecture, quant_signature, precision, measurement):
    """Write explicitly non-admitted evidence without a timing generation."""
    ensure_unverified_runtime_output_allowed(
        [path for path, _, _ in tables], allow_unverified_runtime=True)
    paths = tuple(path for path, _, _ in tables)
    for path, frame, _ in tables:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    evidence_paths = paths + (attestation_state["native_rank_evidence"],)
    for path in paths:
        _write_attention_sidecar(
            primary_artifact_path=path, artifact_paths=evidence_paths,
            attestation_state=attestation_state, args=args, model_name=model,
            model_architecture_profile=architecture, quant_signature=quant_signature,
            precision_str=precision, measurement_type=measurement)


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
    if str(args.attention_backend).upper() == AttentionBackend.NO_OP.value:
        raise ValueError(
            "--attention_backend NO_OP is retired and banned; select "
            "FLASHINFER, VLLM_ROCM, or FLASHINFER_MLA with --vllm_mla_cuda_op_log."
        )


def _validate_native_topology(args: argparse.Namespace, runner_spec: Any) -> None:
    """Require one physical native attention topology per invocation."""
    if runner_spec.execution_mode != "native":
        return
    if len(args.num_tensor_parallel_workers) != 1:
        raise ValueError(
            "Native attention diagnostics require one TP size per collection "
            "so every table has one physical worker topology"
        )
    tensor_parallel_size = args.num_tensor_parallel_workers[0]
    if args.num_gpus < tensor_parallel_size:
        raise ValueError("Native attention requires num_gpus >= tensor parallel size")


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

    publisher = StagedGenerationPublisher(output_file.parent, "attention")
    staged_output = publisher.register_artifact(
        output_file.name,
        output_file.name,
        measurement_type,
        flat_path=output_file,
    )
    staged_comparison = publisher.register_artifact(
        comparison_file.name,
        comparison_file.name,
        measurement_type,
        flat_path=comparison_file,
    )
    df.to_csv(staged_output, index=False)
    comparison_df.to_csv(staged_comparison, index=False)
    flat_sidecar = sidecar_path_for(output_file)
    staged_sidecar = publisher.staged_path(flat_sidecar.name)
    provenance_env, written_sidecar = write_offline_provenance_sidecar(
        primary_artifact_path=staged_output,
        artifact_paths=(staged_output, staged_comparison),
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
        sidecar_output_path=staged_sidecar,
    )
    publisher.register_mirror(written_sidecar.name, flat_sidecar)
    publisher.commit(
        provenance=provenance_env,
        expected_cases=(f"{model}:mla_import:{measurement_type}",),
        allow_extrapolated=(
            provenance_env.verification_status == "extrapolated"
            or provenance_env.extrapolation.has_extrapolated_rows
        ),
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


def _validate_sweep_args(args: argparse.Namespace) -> tuple[str, int]:
    spec = inspect_attention_runner_spec(args.vllm_version, args.attention_backend)
    single_target = len(args.models) == 1 and len(args.num_tensor_parallel_workers) == 1
    if spec.execution_mode == "native":
        if not single_target or args.num_gpus < args.num_tensor_parallel_workers[0]:
            raise ValueError("A native attention sweep requires one model, one TP size and num_gpus >= TP")
    elif not (args.disable_ray and args.num_gpus == 1 and single_target):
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
    runner_spec = inspect_attention_runner_spec(
        args.vllm_version,
        args.attention_backend,
    )
    _validate_native_topology(args, runner_spec)
    runner_metadata = {
        "runner_supported": runner_spec.supported,
        "runner_module": runner_spec.runner_module,
        "execution_mode": runner_spec.execution_mode,
        "executed_provider": runner_spec.executed_provider,
        "runner_blocked_reason": runner_spec.blocked_reason,
    }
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
            **runner_metadata,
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
            **runner_metadata,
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
        **runner_metadata,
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
    runner_spec = inspect_attention_runner_spec(args.vllm_version, args.attention_backend)
    executed_provider = runner_spec.executed_provider

    def _preflight_checks() -> None:
        detected = detect_platform(torch) if torch is not None else None
        contract_platform = infer_attention_platform(
            args.attention_backend,
            detected_platform=detected,
        )
        resolve_attention_runner_spec(
            args.vllm_version,
            args.attention_backend,
            platform=contract_platform,
        )
        contract = get_operation_contract(
            vllm_version_label=args.vllm_version, platform=contract_platform,
            op_family="attention", mode=runner_spec.execution_mode,
        )
        diagnostic = runner_spec.execution_mode == "native" and allow_unverified_runtime
        if not contract.admissible_for_timing and not diagnostic:
            raise RuntimeError(contract.blocked_reason)
        if args.attention_backend == AttentionBackend.FLASHINFER.value or diagnostic:
            require_profiling_dependencies("attention", ("torch", "vllm", "flashinfer"))
        else:
            require_profiling_dependencies("attention", ("torch",))
        check_vllm_version(args.vllm_version)

    quarantine_path = run_preflight_version_and_dependency_checks(
        allow_unverified_runtime=allow_unverified_runtime,
        target_path=target_path,
        default_stem="attention",
        vllm_version_label=args.vllm_version,
        producer_family="attention",
        op_family="attention",
        execution_mode=runner_spec.execution_mode,
        check_fn=_preflight_checks,
        executed_provider=executed_provider,
        suppressed_production_paths=suppressed_paths,
    )
    if quarantine_path is not None:
        return

    resolved_platform = infer_attention_platform(
        args.attention_backend,
        detected_platform=detect_platform(torch) if torch is not None else None,
    )
    runner = load_attention_runner(
        args.vllm_version,
        args.attention_backend,
        platform=resolved_platform,
    )
    bind_vllm_op_adapter(args.vllm_version)

    attestation_state: Dict[str, Any] = {
        "allow_unverified_runtime": allow_unverified_runtime,
        "target_path": target_path,
        "vllm_version": args.vllm_version,
        "attention_backend": args.attention_backend,
        "suppressed_paths": suppressed_paths,
    }

    # Display execution mode
    if runner_spec.execution_mode == "native":
        _validate_native_topology(args, runner_spec)
        print("Native vLLM attention diagnostic collection")
    elif args.disable_ray:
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
                rows = runner.profile_true_mixed_batches(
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
        finally:
            if runner_spec.execution_mode == "native":
                runner.close(attestation_state)
        from frontier.profiling.common.repeated_timing import check_repeated_timing
        timing_scopes = (("attn_prefill", "prefill_requests"), ("attn_decode", "decode_requests"))
        if runner_spec.execution_mode == "native":
            timing_scopes = (("attn_prefill", "prefill_requests"), ("attn_decode", "pure_decode_requests"))
            rows["pure_decode_requests"] = rows.decode_requests.where(rows.prefill_requests == 0, 0)
        for op, requests in timing_scopes:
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
        if runner_spec.execution_mode == "native":
            _write_diagnostic_tables([(path, rows, "")], attestation_state, args, model,
                                     model_architecture_profile, quant_signature,
                                     precision_str, measurement_type)
            return
        publisher = StagedGenerationPublisher(path.parent, "attention")
        staged_csv = publisher.register_artifact(
            path.name,
            path.name,
            measurement_type,
            flat_path=path,
        )
        rows.to_csv(staged_csv, index=False)
        flat_sidecar = sidecar_path_for(path)
        staged_sidecar = publisher.staged_path(flat_sidecar.name)
        provenance_env, written_sidecar = _write_attention_sidecar(
            primary_artifact_path=staged_csv,
            artifact_paths=(staged_csv,),
            attestation_state=attestation_state,
            args=args,
            model_name=model,
            model_architecture_profile=model_architecture_profile,
            quant_signature=quant_signature,
            precision_str=precision_str,
            measurement_type=measurement_type,
            sidecar_output_path=staged_sidecar,
        )
        publisher.register_mirror(written_sidecar.name, flat_sidecar)
        publisher.commit(
            provenance=provenance_env,
            expected_cases=(f"{model}:sweep:{measurement_type}",),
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

    if runner_spec.execution_mode == "native":
        # Native capacity is observed after initialization, separately for each model.
        targets = [(model, tp) for model in args.models for tp in args.num_tensor_parallel_workers]
        total_combos = {target: input_combinations for target in targets}
        filtered_mixed_combinations = {target: mixed_input_combinations for target in targets}
        filtered_true_mixed_combinations = {target: true_mixed_input_combinations for target in targets}
        max_num_blocks_dict = {}
        explicit_decode_kv_retained = set()
        standard_target_capacities = {}
    else:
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
                if runner_spec.execution_mode == "native":
                    target = (model, num_tensor_parallel_workers)
                    all_inputs = input_combinations + mixed_input_combinations + true_mixed_input_combinations
                    blocks = runner.prepare_collection(
                        args, model, num_tensor_parallel_workers, model_dtypes[model],
                        all_inputs, attestation_state)
                    max_num_blocks_dict[target] = blocks
                    standard_target_capacities[target] = blocks * args.block_size
                    total_combos[target], retained = _filter_standard_attention_inputs_by_memory(
                        input_combinations, blocks, args.block_size, model,
                        num_tensor_parallel_workers, args.decode_kv_cache_size_list)
                    explicit_decode_kv_retained.update(retained)
                    for label, inputs, filtered in (
                        ("standard", input_combinations, total_combos),
                        ("mixed", mixed_input_combinations, filtered_mixed_combinations),
                        ("true_mixed", true_mixed_input_combinations, filtered_true_mixed_combinations),
                    ):
                        if label != "standard":
                            filtered[target] = [item for item in inputs if item.is_under_memory_limit(blocks, args.block_size)]
                        skipped = len(inputs) - len(filtered[target])
                        pbar.total -= skipped
                        print(f"Native {model}/TP{num_tensor_parallel_workers} {label}: "
                              f"retained={len(filtered[target])}, skipped={skipped}, actual_kv_blocks={blocks}")
                # Profile standard attention (single-sequence prefill + decode)
                if not args.enable_mixed_prefill or not args.profile_only_prefill:
                    standard_df = runner.profile_model(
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
                    mixed_df = runner.profile_mixed_prefill(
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
                    true_mixed_df = runner.profile_true_mixed_batches(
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

            # Load model config for metadata columns
            model_config = model_configs[model]
            precision_str = model_precision_strs[model]
            model_arch = _resolve_model_arch_for_metadata(model_config)
            model_architecture_profile = (
                model_config.get_model_architecture_profile().profile_id
            )
            quant_signature = model_config.get_quant_signature()
            measurement_type = profile_method_to_measurement_type(args.profile_method).value

            staged_tables: list[tuple[Path, pd.DataFrame, str]] = []

            # Prepare standard attention results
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
                staged_tables.append(
                    (output_file, result_df, f"\nSaved standard attention results to {output_file}")
                )

            # Prepare mixed-batch results separately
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
                staged_tables.append(
                    (mixed_output_file, mixed_result_df, f"Saved mixed-batch attention results to {mixed_output_file}")
                )

            # Prepare true mixed-batch results separately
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
                staged_tables.append(
                    (
                        true_mixed_output_file,
                        true_mixed_result_df,
                        f"Saved true mixed-batch attention results to {true_mixed_output_file}",
                    )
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
                staged_tables.append(
                    (combined_output_file, combined_df, f"Saved combined results to {combined_output_file}")
                )

            if staged_tables and attestation_state.get("last_receipts") is not None:
                import yaml

                if runner_spec.execution_mode == "native":
                    _write_diagnostic_tables(staged_tables, attestation_state, args, model,
                                             model_architecture_profile, quant_signature,
                                             precision_str, measurement_type)
                    continue
                publisher = StagedGenerationPublisher(model_output_dir, "attention")
                config_flat = Path(args.output_dir) / "compute" / args.device / "attention_config.yaml"
                publisher.stage_text(
                    "attention_config.yaml",
                    yaml.dump(vars(args)),
                    logical_name="attention_config.yaml",
                    measurement_family=measurement_type,
                    flat_path=config_flat,
                )
                staged_csv_pairs: list[tuple[Path, Path]] = []
                for csv_path, df_to_write, _ in staged_tables:
                    staged_csv = publisher.register_artifact(
                        csv_path.name,
                        csv_path.name,
                        measurement_type,
                        flat_path=csv_path,
                    )
                    df_to_write.to_csv(staged_csv, index=False)
                    staged_csv_pairs.append((staged_csv, csv_path))
                staged_csv_paths = tuple(staged_csv for staged_csv, _ in staged_csv_pairs)
                commit_provenance = None
                for staged_csv, flat_csv in staged_csv_pairs:
                    flat_sidecar = sidecar_path_for(flat_csv)
                    staged_sidecar = publisher.staged_path(flat_sidecar.name)
                    provenance_env, written_sidecar = _write_attention_sidecar(
                        primary_artifact_path=staged_csv,
                        artifact_paths=staged_csv_paths,
                        attestation_state=attestation_state,
                        args=args,
                        model_name=model,
                        model_architecture_profile=model_architecture_profile,
                        quant_signature=quant_signature,
                        precision_str=precision_str,
                        measurement_type=measurement_type,
                        sidecar_output_path=staged_sidecar,
                    )
                    publisher.register_mirror(written_sidecar.name, flat_sidecar)
                    if commit_provenance is None:
                        commit_provenance = provenance_env
                publisher.commit(
                    provenance=commit_provenance,
                    expected_cases=tuple(
                        f"{model}:{flat_csv.stem}:{measurement_type}"
                        for _, flat_csv in staged_csv_pairs
                    ),
                )
                for _, _, message in staged_tables:
                    print(message)
            elif staged_tables:
                raise RuntimeError("Attention worker attestation did not produce participant receipts")
        if runner_spec.execution_mode == "native":
            _validate_explicit_decode_kv_coverage(
                args.decode_kv_cache_size_list, explicit_decode_kv_retained,
                standard_target_capacities)
    except _QuarantineWritten:
        return
    finally:
        if runner_spec.execution_mode == "native":
            runner.close(attestation_state)
        pbar.close()
    print("\n=== Profiling Complete ===")


if __name__ == "__main__":
    main()
