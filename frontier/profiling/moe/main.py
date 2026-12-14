"""
MoE profiling main entry point.

This script profiles MoE compute operations following the linear_op profiling module pattern.

Design principle: EP (expert_parallel_size) is a distribution parameter,
not a compute parameter. We use num_experts_per_device instead.

Usage:
    python -m frontier.profiling.moe.main \
        --models mixtral_8x7b_moe \
        --num_gpus 4 \
        --max_tokens 1024 \
        --num_tensor_parallel_workers 1 2 4 8 \
        --expert_parallel_sizes 1 2 4 8 \
        --device a100 \
        --output_dir data/profiling/vllm/v0.10.2

Multi-GPU modes:
    1. Ray mode (default): Uses Ray for distributed profiling across GPUs
    2. Non-Ray mode (--disable_ray): Uses torch.multiprocessing for multi-GPU support
       - When --num_gpus > 1: Spawns multiple processes, each bound to a different GPU
       - When --num_gpus = 1: Single GPU sequential execution (original behavior)
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import pandas as pd
import yaml
from tqdm import tqdm

try:
    import torch
except ImportError:
    torch = None

from frontier.profiling.common.version_args import add_vllm_version_argument, resolve_output_root
from frontier.profiling.common.vllm_compat import check_vllm_version
from frontier.config.precision_type import PrecisionType
from frontier.moe_routing_runtime import MOE_GATING_ROUTING_RUNTIME_PATHS
from frontier.moe_gating_runtime import (
    DEFAULT_MOE_GATING_RUNTIME_CONTEXT,
)
from frontier.operators.families import MOE_FAMILY, get_family_profiling_names
from frontier.operators.typed_contracts import serialize_typed_operator_contract_column
# Conditionally import ray - only needed when not using --disable_ray
try:
    import ray
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    ray = None

from frontier.attention.families import STEP5_ATTENTION_FAMILY
from frontier.attention.model_binding import resolve_runtime_attention_family
from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.common.accelerator import (
    get_available_gpu_ids,
    set_process_visible_device,
)
from frontier.profiling.common.runtime_identity import (
    step5_measurement_columns,
    validate_source_revision_token,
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
from frontier.profiling.vllm_adapters import bind_vllm_op_adapter
from frontier.provenance import StagedGenerationPublisher
from frontier.provenance.contract import LaunchTopology
from frontier.profiling.common.output_paths import build_profile_method_output_path
from frontier.profiling.common.profile_method import (
    EXPORTABLE_PROFILE_METHOD_CHOICES,
    normalize_profile_method,
    profile_method_to_measurement_type,
    require_profiling_dependencies,
)
from frontier.profiling.common.repeated_timing import check_repeated_timing
from frontier.profiling.common.token_grids import get_num_tokens_to_profile
from frontier.profiling.moe.moe_input import resolve_moe_expert_parallel_sizes
from frontier.profiling.moe.moe_profile_identity import balanced_routing_columns
from frontier.profiling.moe.route_sweep import RouteSweep
from frontier.profiling.moe.moe_rank_plan import (
    parse_dp_lane_local_rows,
    plan_dp_lane_rows,
    validate_lane_rows_args,
)
from frontier.profiling.moe.routed_layer_groups import (
    RoutedLayerGroup,
    resolve_routed_layer_groups,
)

MoEWrapper = None


def _ensure_torch_available():
    if torch is None:
        raise ImportError(
            "MoE profiling requires torch. Install the dedicated GPU profiling "
            "environment before running this entrypoint."
        )
    return torch


def _get_moe_wrapper_class():
    global MoEWrapper
    if MoEWrapper is None:
        from frontier.profiling.moe.moe_wrapper import MoEWrapper as _MoEWrapper

        MoEWrapper = _MoEWrapper
    return MoEWrapper


def _worker_init(gpu_id: int) -> None:
    """Initialize worker process with specific GPU binding."""
    import torch
    set_process_visible_device(gpu_id, torch_module=torch)
    torch.cuda.set_device(0)  # Device 0 within this process's visible devices


# Track CUDA initialization to prevent GPU reassignment within a worker
_CUDA_INITIALIZED = False
_CUDA_GPU_ID = None


def _worker_attest_moe_task(
    task_args: Tuple[int, int, Dict[str, Any], Dict[str, Any], str, bool]
) -> Dict[str, Any]:
    """Attest one ProcessPoolExecutor MoE worker process once outside timed spans."""
    torch_module = _ensure_torch_available()
    moe_wrapper_class = _get_moe_wrapper_class()
    global _CUDA_INITIALIZED, _CUDA_GPU_ID

    gpu_id, gpu_local_idx, model_config_dict, wrapper_args, vllm_version, allow_unverified = task_args
    if not _CUDA_INITIALIZED:
        torch_module.cuda.set_device(gpu_local_idx)
        _CUDA_INITIALIZED = True
        _CUDA_GPU_ID = gpu_id
    elif _CUDA_GPU_ID != gpu_id:
        raise RuntimeError(
            f"Worker initialized with GPU {_CUDA_GPU_ID} but received task for GPU {gpu_id}."
        )

    model_config = ModelConfig(**model_config_dict)
    if vllm_version is not None:
        bind_vllm_op_adapter(vllm_version)
    wrapper = moe_wrapper_class(
        model_config=model_config,
        num_tensor_parallel_workers=wrapper_args["num_tensor_parallel_workers"],
        expert_parallel_size=wrapper_args["expert_parallel_size"],
        profile_method=wrapper_args["profile_method"],
        rank=wrapper_args["rank"],
        output_dir=wrapper_args["output_dir"],
        use_vllm_kernel=wrapper_args["use_vllm_kernel"],
        use_fp8=wrapper_args.get("use_fp8", False),
        per_channel_quant=wrapper_args.get("per_channel_quant", False),
        block_shape=wrapper_args.get("block_shape", None),
        routing_runtime_path=wrapper_args.get("routing_runtime_path", "standard_fused_topk"),
        gating_runtime_context=wrapper_args.get(
            "gating_runtime_context", DEFAULT_MOE_GATING_RUNTIME_CONTEXT
        ),
        routed_layer_group=wrapper_args["routed_layer_group"],
        vllm_version=vllm_version,
        worker_kind="process_pool_worker",
        worker_global_rank=gpu_local_idx,
        worker_local_rank=gpu_local_idx,
        allow_unverified_runtime=allow_unverified,
    )
    return wrapper.get_worker_receipt() or {}


def _worker_profile_task(
    task_args: Tuple[int, int, Dict[str, Any], Dict[str, Any], Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Worker function for multiprocessing profiling.

    Args:
        task_args: Tuple of (gpu_id, model_config_dict, wrapper_args, profile_args)

    Returns:
        Profiling result dictionary
    """
    torch_module = _ensure_torch_available()
    moe_wrapper_class = _get_moe_wrapper_class()

    global _CUDA_INITIALIZED, _CUDA_GPU_ID

    gpu_id, gpu_local_idx, model_config_dict, wrapper_args, profile_args = task_args

    # Bind to the intended GPU within the current visible set without mutating environment
    if not _CUDA_INITIALIZED:
        torch_module.cuda.set_device(gpu_local_idx)
        _CUDA_INITIALIZED = True
        _CUDA_GPU_ID = gpu_id
    elif _CUDA_GPU_ID != gpu_id:
        raise RuntimeError(
            f"Worker initialized with GPU {_CUDA_GPU_ID} but received task for GPU {gpu_id}. "
            f"This indicates a task distribution bug."
        )

    # Reconstruct ModelConfig from dict
    model_config = ModelConfig(**model_config_dict)
    vllm_version = wrapper_args.get("vllm_version")
    allow_unverified = bool(wrapper_args.get("allow_unverified_runtime", False))
    if vllm_version is not None:
        bind_vllm_op_adapter(vllm_version)

    # Create wrapper and run profiling
    wrapper = moe_wrapper_class(
        model_config=model_config,
        num_tensor_parallel_workers=wrapper_args["num_tensor_parallel_workers"],
        expert_parallel_size=wrapper_args["expert_parallel_size"],
        profile_method=wrapper_args["profile_method"],
        rank=wrapper_args["rank"],
        output_dir=wrapper_args["output_dir"],
        use_vllm_kernel=wrapper_args["use_vllm_kernel"],
        use_fp8=wrapper_args.get("use_fp8", False),
        per_channel_quant=wrapper_args.get("per_channel_quant", False),
        block_shape=wrapper_args.get("block_shape", None),
        routing_runtime_path=wrapper_args.get(
            "routing_runtime_path", "standard_fused_topk"
        ),
        gating_runtime_context=wrapper_args.get(
            "gating_runtime_context", DEFAULT_MOE_GATING_RUNTIME_CONTEXT
        ),
        routed_layer_group=wrapper_args["routed_layer_group"],
        vllm_version=vllm_version,
        allow_unverified_runtime=allow_unverified,
    )

    result = wrapper.profile(**profile_args)

    return result


def parse_args():
    parser = argparse.ArgumentParser(description="MoE Profiling")
    add_vllm_version_argument(parser)
    parser.add_argument(
        "--disable_ray",
        action="store_true",
        help="Disable Ray",
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=8,
        help="Number of GPUs to use for profiling",
    )
    parser.add_argument(
        "--device",
        type=str,
        required=True,
        help="Device SKU (e.g., a100, h100, a40) - required for output path",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Root output directory (default: selected vLLM profiling directory)",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=[
            "mixtral_8x7b_moe",
            "qwen2_moe_example",
        ],
        help="MoE models to profile",
    )
    parser.add_argument(
        "--num_tensor_parallel_workers",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Number of tensor parallel workers to profile",
    )
    parser.add_argument(
        "--expert_parallel_sizes",
        type=int,
        nargs="+",
        default=None,
        help="Expert parallel sizes to profile (distribution parameter, not compute parameter). "
             "When omitted, profile every positive divisor of each model's num_experts. "
             "For each EP size, num_experts_per_device = num_experts / expert_parallel_size.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=4096,
        help="Maximum number of tokens to profile",
    )
    parser.add_argument(
        "--extra_num_tokens",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Additional explicit num_tokens points to include in profiling set. "
            "Useful for filling sparse runtime hotspots (e.g., 3 6 9 12 15)."
        ),
    )
    parser.add_argument(
        "--num_tokens_list",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Exact num_tokens points to profile. "
            "When provided, this bypasses the default max_tokens grid."
        ),
    )
    parser.add_argument(
        "--dp_lane_local_rows", type=parse_dp_lane_local_rows, nargs="+",
        help="One comma-separated SP-local row vector per forward, in DP lane order. "
             "Replaces the token grid and profiles every distinct rank class and gate width.",
    )
    parser.add_argument(
        "--profile_method",
        default="record_function",
        choices=EXPORTABLE_PROFILE_METHOD_CHOICES,
        help="Method to use for measuring time taken by operations (default: %(default)s)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        choices=list(PrecisionType.__members__.keys()),
        help="Profiling precision type. Defaults to model config dtype when not set.",
    )
    parser.add_argument(
        "--dtype",
        dest="precision",
        type=str,
        choices=list(PrecisionType.__members__.keys()),
        help="Alias for --precision.",
    )
    parser.add_argument(
        "--enable_load_imbalance",
        action="store_true",
        default=True,
        help="Enable load imbalance profiling (default: enabled). "
             "When enabled, uses vLLM fused_moe_kernel for accurate profiling.",
    )
    parser.add_argument(
        "--disable_load_imbalance",
        dest="enable_load_imbalance",
        action="store_false",
        help="Disable load imbalance profiling.",
    )
    parser.add_argument(
        "--load_distributions",
        nargs="+",
        default=["uniform"],
        choices=["uniform", "balanced", "skewed", "extremely_skewed"],
        help="Load distribution types to profile when --enable_load_imbalance is set "
             "(default: %(default)s)",
    )
    parser.add_argument(
        "--num_samples_per_distribution",
        type=int,
        default=3,
        help="Number of random samples per load distribution configuration "
             "(default: %(default)s)",
    )
    # FP8 quantization profiling arguments
    parser.add_argument(
        "--use_fp8",
        action="store_true",
        default=None,
        help="Enable FP8 W8A8 quantization profiling. Defaults to model config when not set.",
    )
    parser.add_argument(
        "--per_channel_quant",
        action="store_true",
        default=False,
        help="Use per-channel quantization instead of per-tensor (only effective with --use_fp8).",
    )
    parser.add_argument(
        "--block_shape",
        type=int,
        nargs=2,
        default=None,
        metavar=("HEIGHT", "WIDTH"),
        help="Block dimensions for block-wise quantization (e.g., --block_shape 128 128). "
             "Defaults to model config when FP8 is enabled.",
    )
    parser.add_argument(
        "--yes", "-y",
        action="store_true",
        dest="skip_confirmation",
        help="Skip interactive confirmation and proceed directly with profiling",
    )
    parser.add_argument(
        "--disable_replicated",
        action="store_true",
        help=(
            "Deprecated for MoE profiling. Canonical MoE profiling now always keeps "
            "all ops on the requested TP rows."
        ),
    )
    parser.add_argument(
        "--routing_runtime_path",
        type=str,
        default="standard_fused_topk",
        choices=sorted(MOE_GATING_ROUTING_RUNTIME_PATHS),
        help=(
            "Routing runtime path to profile for moe_gating_routing_topk. "
            "Use uniform_topk for runtime-equivalent uniform-routing profiling."
        ),
    )
    parser.add_argument("--routing_input_file", type=Path,
                        help="Position-cyclic source frames, or listed top-k routes with --profiled_ep_rank extremes")
    parser.add_argument(
        "--profiled_ep_rank",
        default="first",
        choices=["first", "last_routed", "extremes"],
        help=(
            "For a listed route, extremes measures the hottest and coldest ranks. "
            "For generated routing, select rank 0 or the rank of the "
            "highest routed expert. With balanced routing, last_routed measures the "
            "partly filled rank of a step whose tokens do not reach every rank."
        ),
    )
    parser.add_argument(
        "--gating_runtime_context",
        type=str,
        default=DEFAULT_MOE_GATING_RUNTIME_CONTEXT,
        choices=["standalone_legacy", "prefill_hot"],
        help=(
            "Runtime-context variant for moe_gating profiling. "
            "prefill_hot enables a prefill-only hot-context prefix before timing."
        ),
    )
    parser.add_argument(
        "--source_revision",
        default=None,
        help="Frontier source revision; attaches runtime identity columns.",
    )
    parser.add_argument(
        "--model_config_revision",
        default=None,
        help="Upstream model config revision; attaches runtime identity columns.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the profiling grid as JSON and exit without torch or GPUs.",
    )
    args = parser.parse_args()
    resolve_output_root(args)
    if (args.source_revision is None) != (args.model_config_revision is None):
        parser.error("--source_revision and --model_config_revision must be given together")
    if args.source_revision is not None:
        try:
            args.source_revision = validate_source_revision_token(args.source_revision)
        except ValueError as exc:
            parser.error(str(exc))
    if args.profiled_ep_rank == "extremes":
        if (not args.routing_input_file or args.routing_runtime_path != "standard_fused_topk"
                or args.dp_lane_local_rows or args.num_tokens_list or args.extra_num_tokens
                or not args.enable_load_imbalance):
            parser.error("extremes requires a route file, fused kernel and no other token or lane grid")
    elif (args.routing_runtime_path == "position_cyclic") != (args.routing_input_file is not None):
        parser.error("--routing_input_file requires position_cyclic or --profiled_ep_rank extremes")
    elif args.routing_input_file is not None and args.profiled_ep_rank != "first":
        parser.error("position_cyclic cells name their EP rank")
    if args.dp_lane_local_rows and args.profiled_ep_rank != "first":
        parser.error("--dp_lane_local_rows plans every EP rank; --profiled_ep_rank applies to generated routing")
    args.profile_method = normalize_profile_method(args.profile_method)
    try:
        validate_lane_rows_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    return args, args.enable_load_imbalance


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
) -> Tuple[torch.dtype, str]:
    config_precision = ModelConfig._dtype_to_str(model_config.dtype)
    if requested_precision is None:
        return model_config.dtype, config_precision
    requested = str(requested_precision).upper()
    if requested != config_precision:
        raise ValueError(
            f"Profiling precision mismatch for {model}: requested={requested}, model_config={config_precision}"
        )
    return _precision_to_torch_dtype(requested), config_precision


def _resolve_model_arch_for_metadata(model_config: ModelConfig) -> str:
    model_arch = getattr(model_config, "model_arch", None)
    if model_arch is None:
        return "generic"
    model_arch = str(model_arch).strip()
    if model_arch == "":
        return "generic"
    return model_arch


def _resolve_quant_signature_for_metadata(model_config: ModelConfig) -> str:
    quant_signature = model_config.get_quant_signature()
    if quant_signature is None:
        return "none"
    quant_signature = str(quant_signature).strip()
    if quant_signature == "":
        return "none"
    return quant_signature


def _attach_moe_output_metadata(
    df: pd.DataFrame,
    *,
    precision_str: str,
    model_arch: str,
    model_architecture_profile: str,
    quant_signature: str,
    measurement_type: str,
) -> pd.DataFrame:
    """Attach required profiling metadata columns to a MoE profiling dataframe."""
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


def _moe_required_target_columns() -> tuple[str, ...]:
    return tuple(
        f"time_stats.{operator_name}.median"
        for operator_name in get_family_profiling_names(MOE_FAMILY)
    )


MOE_REQUIRED_TARGET_COLUMNS = _moe_required_target_columns()


def _validate_canonical_moe_result_df(df: pd.DataFrame, *, model: str, operator_facts=None, expected_cells=None) -> None:
    if operator_facts is not None:
        from frontier.moe_routing_runtime import filter_moe_operator_rows
        if not operator_facts or not expected_cells:
            raise ValueError("Position MoE output requires selected bindings and the expected cell inventory")
        for facts in operator_facts.values():
            filter_moe_operator_rows(df, operator_facts=facts, requested_runtime_path="position_cyclic", source_name=model)
        keys = ["moe_input_id", "moe_layer_ids", "moe_frame_scope", "moe_source_lane_id", "moe_ep_rank"]
        actual = [tuple(None if pd.isna(value) else value for value in row)
                  for row in df[keys].itertuples(index=False, name=None)]
        if len(actual) != len(set(actual)) or set(actual) != set(expected_cells):
            raise ValueError("MoE output has missing, duplicate or unexpected physical cells")
        return
    if "routing_runtime_path" in df and df["routing_runtime_path"].eq("position_cyclic").any():
        raise ValueError("Position MoE output requires selected bindings before legacy target validation")
    required_target_columns = _moe_required_target_columns()
    missing_columns = [col for col in required_target_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "MoE profiling contract validation failed: canonical MoE profiling "
            f"must emit target columns {list(required_target_columns)}, but "
            f"model={model} is missing {missing_columns}. This usually indicates "
            "a legacy split-row path or broken profiling aggregation."
        )

    broken_mask = df[list(required_target_columns)].isna().any(axis=1)
    if not broken_mask.any():
        return

    broken_rows = df.loc[
        broken_mask,
        [
            "num_tensor_parallel_workers",
            "expert_parallel_size",
            "num_tokens",
            *required_target_columns,
        ],
    ].copy()
    broken_rows = broken_rows.sort_values(
        ["num_tensor_parallel_workers", "expert_parallel_size", "num_tokens"]
    )

    preview_lines = []
    for _, row in broken_rows.head(8).iterrows():
        missing_targets = [
            col.removeprefix("time_stats.").removesuffix(".median")
            for col in required_target_columns
            if pd.isna(row[col])
        ]
        preview_lines.append(
            f"tp={int(row['num_tensor_parallel_workers'])}, "
            f"ep={int(row['expert_parallel_size'])}, "
            f"tokens={int(row['num_tokens'])}, "
            f"missing={missing_targets}"
        )

    raise ValueError(
        "MoE profiling contract validation failed: canonical MoE profiling must "
        "emit all target columns on every row. Encountered NaN target values "
        f"for model={model}. This usually indicates a legacy split-row path or "
        "broken profiling aggregation. First broken rows: "
        + "; ".join(preview_lines)
    )


def _get_moe_cases_per_parallel_point(args: argparse.Namespace) -> int:
    if not args.enable_load_imbalance:
        return 1
    return len(args.load_distributions) * args.num_samples_per_distribution


def _routed_layer_groups_to_profile(
    model_config: ModelConfig,
) -> Tuple[Optional[RoutedLayerGroup], ...]:
    """Return the routed layer groups measured separately.

    ``None`` stands for the single model-wide setting of a model without groups.
    """
    return resolve_routed_layer_groups(model_config) or (None,)


def _count_moe_configurations(
    *,
    num_tokens_count: int,
    tensor_parallel_count: int,
    expert_parallel_count: int,
    routed_layer_group_count: int,
    cases_per_parallel_point: int,
    routing_inputs=None,
    expert_parallel_sizes=(),
) -> int:
    if isinstance(routing_inputs, RouteSweep):
        return tensor_parallel_count * routed_layer_group_count * sum(
            len(routing_inputs.rows) * (1 if ep == 1 else 2) for ep in expert_parallel_sizes)
    if routing_inputs is not None:
        return routed_layer_group_count * sum(len(_position_profile_cases(routing_inputs, size)) for size in expert_parallel_sizes)
    return (
        num_tokens_count
        * tensor_parallel_count
        * expert_parallel_count
        * routed_layer_group_count
        * cases_per_parallel_point
    )


def _build_moe_confirmation_sections(
    *,
    args: argparse.Namespace,
    model_configs: Dict[str, ModelConfig],
    resolved_ep_sizes_by_model: Dict[str, List[int]],
    num_tokens_count: int,
    use_vllm_kernel: bool,
):
    from frontier.profiling.common.confirmation import build_moe_config_sections

    first_model = args.models[0]
    first_model_config = model_configs[first_model]
    torch_dtype, precision_str = _resolve_precision_for_model(
        first_model_config,
        args.precision,
        first_model,
    )
    confirmation_args = argparse.Namespace(**vars(args))
    confirmation_args.expert_parallel_sizes = resolved_ep_sizes_by_model[
        first_model
    ]
    sections = build_moe_config_sections(
        args=confirmation_args,
        model_config=first_model_config,
        num_tokens_count=num_tokens_count,
        use_vllm_kernel=use_vllm_kernel,
        precision_str=precision_str,
        torch_dtype=torch_dtype,
    )

    cases_per_parallel_point = _get_moe_cases_per_parallel_point(args)
    per_model_rows = []
    total_configurations = 0
    for model in args.models:
        model_config = model_configs[model]
        ep_sizes = resolved_ep_sizes_by_model[model]
        layer_groups = _routed_layer_groups_to_profile(model_config)
        model_configurations = (
            len(_lane_rank_tasks(args, model_config))
            if getattr(args, "dp_lane_local_rows", None)
            else _count_moe_configurations(
                num_tokens_count=num_tokens_count,
                tensor_parallel_count=len(args.num_tensor_parallel_workers),
                expert_parallel_count=len(ep_sizes),
                routed_layer_group_count=len(layer_groups),
                cases_per_parallel_point=cases_per_parallel_point,
                routing_inputs=_routing_inputs_for_model(args, model_config),
                expert_parallel_sizes=ep_sizes,
            )
        )
        layer_group_text = ""
        if layer_groups != (None,):
            layer_group_text = (
                f"routed layer groups={[group.layer_range for group in layer_groups]}; "
            )
        total_configurations += model_configurations
        _, model_precision = _resolve_precision_for_model(
            model_config,
            args.precision,
            model,
        )
        per_model_rows.append(
            (
                model,
                f"{model_config.num_experts} experts; EP={ep_sizes}; "
                f"precision={model_precision}; {layer_group_text}"
                f"{model_configurations:,} configurations",
            )
        )

    load_distribution_index = next(
        (
            index
            for index, (section_name, _) in enumerate(sections)
            if section_name == "Load Distribution"
        ),
        len(sections),
    )
    sections.insert(
        load_distribution_index,
        ("Resolved Model Profiling Domains", per_model_rows),
    )

    for section_index, (section_name, rows) in enumerate(sections):
        if section_name != "Profiling Matrix":
            continue
        updated_rows = []
        for key, value in rows:
            if key == "Total Configurations":
                value = (
                    f"~{total_configurations:,}\n"
                    f"    ({len(args.models)} models with per-model EP domains)"
                )
            updated_rows.append((key, value))
        sections[section_index] = (section_name, updated_rows)
        break
    else:
        raise RuntimeError("MoE confirmation sections are missing Profiling Matrix.")

    return sections


def _lane_rank_tasks(args: argparse.Namespace, model_config: ModelConfig) -> list[dict]:
    sizes = resolve_moe_expert_parallel_sizes(model_config.num_experts, args.expert_parallel_sizes)
    return [task.to_dict() for task in plan_dp_lane_rows(
        args.dp_lane_local_rows, expert_parallel_size=sizes[0],
        num_experts=model_config.num_experts, router_topk=model_config.num_experts_per_tok,
    )]


def _num_tokens_for_args(args: argparse.Namespace) -> list[int]:
    if getattr(args, "profiled_ep_rank", None) == "extremes":
        return sorted({route["num_tokens"] for route in json.loads(args.routing_input_file.read_text())["routes"]})
    if args.dp_lane_local_rows:
        return sorted({
            task["num_tokens"] for model in args.models
            for task in _lane_rank_tasks(args, ModelConfig.from_model_name(model))
        })
    return get_num_tokens_to_profile(
        args.max_tokens, extra_num_tokens=args.extra_num_tokens,
        num_tokens_list=args.num_tokens_list,
    )


def _profile_cases(args, model_config, num_tokens_to_profile, routing_inputs, expert_parallel_size):
    """Return one EP size's cases; ``ep_rank`` is the rank of the wrapper that runs each."""
    if isinstance(routing_inputs, RouteSweep):
        return list(routing_inputs.cases(expert_parallel_size))
    if routing_inputs is not None:
        return [dict(case, ep_rank=0)
                for case in _position_profile_cases(routing_inputs, expert_parallel_size)]
    if getattr(args, "dp_lane_local_rows", None):
        return [dict(task, load_distribution="balanced", seed=0)
                for task in _lane_rank_tasks(args, model_config)]
    if args.enable_load_imbalance:
        return [dict(num_tokens=rows, load_distribution=distribution, seed=seed, ep_rank=0,
                     profiled_ep_rank=args.profiled_ep_rank)
                for rows in num_tokens_to_profile for distribution in args.load_distributions
                for seed in range(args.num_samples_per_distribution)]
    return [dict(num_tokens=rows, load_distribution="uniform", seed=None, ep_rank=0,
                 profiled_ep_rank=args.profiled_ep_rank)
            for rows in num_tokens_to_profile]


PROFILE_ARG_NAMES = (
    "num_tokens", "load_distribution", "seed", "gating_num_tokens", "routing_cell", "profiled_ep_rank", "route", "rank_role",
)


def _profile_args(test_case: dict) -> dict:
    """Select the ``MoEWrapper.profile`` arguments a case carries."""
    return {name: test_case[name] for name in PROFILE_ARG_NAMES if name in test_case}


def _validate_moe_worker_payloads(
    payloads: list[dict],
    *,
    attestation_state: Dict[str, Any] | None,
    launcher: str,
    world_size: int,
    tp_size: int,
    ep_size: int,
    platform: str,
    output_dir: str | Path,
) -> bool:
    """Validate MoE worker receipts or write quarantine artifact when unverified."""
    if attestation_state is None:
        return True
    topology = LaunchTopology(
        launcher=launcher,
        world_size=world_size,
        nnodes=1,
        nproc_per_node=world_size,
        tp_size=max(1, int(tp_size)),
        ep_size=max(1, int(ep_size)),
        logical_tp_emulation=(int(tp_size) > 1),
    )
    validated_receipts, quarantine_path = validate_worker_payloads_or_quarantine(
        payloads,
        allow_unverified_runtime=bool(attestation_state.get("allow_unverified_runtime", False)),
        target_path=output_dir,
        default_stem="moe",
        vllm_version_label=attestation_state["vllm_version"],
        platform=platform,
        producer_family="moe",
        op_family="moe",
        execution_mode="native",
        launch_topology=topology,
        suppressed_production_paths=(Path(output_dir) / "moe_config.yaml",),
        allow_shared_device_uuid=(world_size == 1),
    )
    if quarantine_path is not None:
        attestation_state["quarantine_path"] = quarantine_path
        return False
    attestation_state["last_receipts"] = validated_receipts
    attestation_state["last_topology"] = topology
    attestation_state["last_platform"] = platform
    return True


def profile_model(
    args: argparse.Namespace,
    model: str,
    num_tokens_to_profile: List[int],
    pbar: Any,
    use_vllm_kernel: bool,
    *,
    attestation_state: Dict[str, Any] | None = None,
):
    """
    Profile all MoE operations for a given model.

    This function performs grid-search profiling over:
    - Tensor parallel sizes (TP)
    - Expert parallel sizes (EP)
    - Token counts

    For each (TP, EP) combination, it calculates num_experts_per_device and profiles.

    Multi-GPU support:
    - Ray mode: Uses Ray actors for distributed profiling
    - Non-Ray mode with num_gpus > 1: Uses ProcessPoolExecutor for multi-GPU profiling
    - Non-Ray mode with num_gpus = 1: Sequential single-GPU profiling
    """
    from frontier.profiling.moe.moe_impl import get_routing_runtime_metadata
    if getattr(args, "vllm_version", None) is not None:
        bind_vllm_op_adapter(args.vllm_version)

    moe_wrapper_class = _get_moe_wrapper_class()

    model_config = ModelConfig.from_model_name(model)
    _, _ = _resolve_precision_for_model(model_config, args.precision, model)
    resolved_use_fp8, resolved_block_shape = _resolve_fp8_settings(
        model_config, args.use_fp8, args.block_shape, model
    )

    # Validate that this is a MoE model
    if not model_config.is_moe:
        raise ValueError(f"Model {model} is not a MoE model (is_moe=False)")

    expert_parallel_sizes = resolve_moe_expert_parallel_sizes(
        model_config.num_experts,
        args.expert_parallel_sizes,
    )
    routing_inputs = _routing_inputs_for_model(args, model_config)
    routed_layer_groups = _routed_layer_groups_to_profile(model_config)

    all_results = []
    measurement_type = profile_method_to_measurement_type(args.profile_method).value
    cases_per_parallel_point = _get_moe_cases_per_parallel_point(args)

    # Determine available GPUs for non-Ray mode
    available_gpus = _get_available_gpus(args.num_gpus)
    actual_num_gpus = len(available_gpus)
    if actual_num_gpus < args.num_gpus:
        raise RuntimeError(
            f"Requested {args.num_gpus} GPUs but only found {actual_num_gpus} visible "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}). "
            "Please adjust --num_gpus or CUDA_VISIBLE_DEVICES."
        )
    routing_runtime_path = getattr(args, "routing_runtime_path", "standard_fused_topk")
    routing_runtime_metadata = get_routing_runtime_metadata(routing_runtime_path)

    if args.disable_ray and actual_num_gpus > 1:
        print(f"  Multi-GPU mode: Using {actual_num_gpus} GPUs ({available_gpus})")
    elif args.disable_ray:
        print(f"  Single-GPU mode: Using GPU {available_gpus[0]}")

    # Create Ray actor factory if using Ray
    if not args.disable_ray:
        if not RAY_AVAILABLE:
            raise RuntimeError("Ray is not available. Use --disable_ray flag.")
        moe_wrapper_actor = ray.remote(
            num_cpus=1,
            num_gpus=1,
        )(
            moe_wrapper_class,
        ).options(runtime_env={"env_vars": {"KINETO_LOG_LEVEL": "5"}})
        ray_promises = []

    # Nested loop: TP x EP
    for num_tensor_parallel_workers in args.num_tensor_parallel_workers:
        if model_config.no_tensor_parallel and num_tensor_parallel_workers > 1:
            # Skip TP > 1 for models that don't support tensor parallelism
            pbar.update(
                _count_moe_configurations(
                    num_tokens_count=len(num_tokens_to_profile),
                    tensor_parallel_count=1,
                    expert_parallel_count=len(expert_parallel_sizes),
                    routed_layer_group_count=len(routed_layer_groups),
                    cases_per_parallel_point=cases_per_parallel_point,
                )
            )
            continue

        def _collect_result(result):
            """Append one canonical profiling result row."""
            result = dict(result)
            result["measurement_type"] = measurement_type
            all_results.append(result)

        for expert_parallel_size, routed_layer_group in itertools.product(
            expert_parallel_sizes, routed_layer_groups
        ):
            # Validate EP size
            if model_config.num_experts % expert_parallel_size != 0:
                raise ValueError(
                    f"num_experts ({model_config.num_experts}) must be divisible by "
                    f"expert_parallel_size ({expert_parallel_size})"
                )

            test_cases = _profile_cases(
                args, model_config, num_tokens_to_profile, routing_inputs, expert_parallel_size
            )
            cases_by_rank = {}
            for test_case in test_cases:
                cases_by_rank.setdefault(test_case["ep_rank"], []).append(test_case)

            for ep_rank, test_cases in sorted(cases_by_rank.items()):
                # Common wrapper arguments for this (TP, EP) combination
                wrapper_args = {
                    "num_tensor_parallel_workers": num_tensor_parallel_workers,
                    "expert_parallel_size": expert_parallel_size,
                    "rank": ep_rank,
                    "profile_method": args.profile_method,
                    "output_dir": args.output_dir,
                    "use_vllm_kernel": use_vllm_kernel,
                    "use_fp8": resolved_use_fp8,
                    "per_channel_quant": args.per_channel_quant,
                    "block_shape": resolved_block_shape,
                    "routed_layer_group": routed_layer_group,
                }
                if hasattr(args, "routing_runtime_path"):
                    wrapper_args["routing_runtime_path"] = args.routing_runtime_path
                if hasattr(args, "gating_runtime_context"):
                    wrapper_args["gating_runtime_context"] = args.gating_runtime_context
                if getattr(args, "vllm_version", None) is not None:
                    wrapper_args["vllm_version"] = args.vllm_version
                if hasattr(args, "allow_unverified_runtime"):
                    wrapper_args["allow_unverified_runtime"] = bool(
                        args.allow_unverified_runtime
                    )
                elif attestation_state is not None:
                    wrapper_args["allow_unverified_runtime"] = bool(
                        attestation_state.get("allow_unverified_runtime", False)
                    )

                # Convert model_config to dict for multiprocessing serialization
                model_config_dict = model_config.to_dict()

                if not args.disable_ray:
                    # Ray mode: create actors and submit tasks
                    model_wrappers = []
                    for rank_idx in range(args.num_gpus):
                        ray_wrapper_init_args = [
                            model_config,
                            num_tensor_parallel_workers,
                            expert_parallel_size,
                            args.profile_method,
                            ep_rank,
                            args.output_dir,
                            use_vllm_kernel,
                            resolved_use_fp8,
                            args.per_channel_quant,
                            resolved_block_shape,
                        ]
                        if hasattr(args, "routing_runtime_path"):
                            ray_wrapper_init_args.append(args.routing_runtime_path)
                        if hasattr(args, "gating_runtime_context"):
                            ray_wrapper_init_args.append(args.gating_runtime_context)
                        ray_actor_kwargs = {"routed_layer_group": routed_layer_group}
                        if attestation_state is not None:
                            ray_actor_kwargs.update(
                                vllm_version=attestation_state["vllm_version"],
                                worker_kind="ray_actor",
                                worker_global_rank=rank_idx,
                                worker_local_rank=rank_idx,
                                allow_unverified_runtime=attestation_state.get(
                                    "allow_unverified_runtime", False
                                ),
                            )
                        elif getattr(args, "vllm_version", None) is not None:
                            ray_actor_kwargs.update(
                                vllm_version=args.vllm_version,
                                allow_unverified_runtime=bool(
                                    getattr(args, "allow_unverified_runtime", False)
                                ),
                            )
                        # Ray appends positional init args, so the group goes by keyword.
                        model_wrappers.append(
                            moe_wrapper_actor.remote(
                                *ray_wrapper_init_args,
                                **ray_actor_kwargs,
                            )
                        )
                    if attestation_state is not None:
                        receipt_payloads = ray.get([w.get_worker_receipt.remote() for w in model_wrappers])
                        if not _validate_moe_worker_payloads(
                            receipt_payloads,
                            attestation_state=attestation_state,
                            launcher="ray",
                            world_size=args.num_gpus,
                            tp_size=num_tensor_parallel_workers,
                            ep_size=expert_parallel_size,
                            platform=detect_platform(torch),
                            output_dir=args.output_dir,
                        ):
                            return pd.DataFrame()

                    for test_case in test_cases:
                        worker_id = len(ray_promises) % args.num_gpus
                        promise = model_wrappers[worker_id].profile.remote(
                            **_profile_args(test_case),
                        )
                        ray_promises.append(promise)

                        if len(ray_promises) >= args.num_gpus:
                            results = ray.get(ray_promises)
                            for r in results:
                                _collect_result(r)
                            ray_promises = []
                        pbar.update(1)

                elif actual_num_gpus > 1:
                    # Non-Ray multi-GPU mode: use ProcessPoolExecutor
                    tasks_by_gpu = {gpu_id: [] for gpu_id in available_gpus}
                    for idx, test_case in enumerate(test_cases):
                        gpu_id = available_gpus[idx % actual_num_gpus]
                        gpu_local_idx = available_gpus.index(gpu_id)
                        tasks_by_gpu[gpu_id].append(
                            (gpu_id, gpu_local_idx, model_config_dict, wrapper_args,
                             _profile_args(test_case))
                        )

                    # One executor per GPU to keep worker-to-GPU affinity stable.
                    ctx = mp.get_context("spawn")
                    executors = {
                        gpu_id: ProcessPoolExecutor(max_workers=1, mp_context=ctx)
                        for gpu_id in available_gpus
                    }
                    futures = []
                    try:
                        if attestation_state is not None:
                            attest_futures = [
                                executors[gpu_id].submit(
                                    _worker_attest_moe_task,
                                    (
                                        gpu_id,
                                        gpu_local_idx,
                                        model_config_dict,
                                        wrapper_args,
                                        attestation_state["vllm_version"],
                                        attestation_state.get("allow_unverified_runtime", False),
                                    ),
                                )
                                for gpu_local_idx, gpu_id in enumerate(available_gpus)
                            ]
                            receipt_payloads = [future.result() for future in attest_futures]
                            if not _validate_moe_worker_payloads(
                                receipt_payloads,
                                attestation_state=attestation_state,
                                launcher="process_pool",
                                world_size=actual_num_gpus,
                                tp_size=num_tensor_parallel_workers,
                                ep_size=expert_parallel_size,
                                platform=detect_platform(torch),
                                output_dir=args.output_dir,
                            ):
                                return pd.DataFrame()
                        for gpu_id, gpu_tasks in tasks_by_gpu.items():
                            executor = executors[gpu_id]
                            for task in gpu_tasks:
                                futures.append(executor.submit(_worker_profile_task, task))
                        for future in as_completed(futures):
                            result = future.result()
                            _collect_result(result)
                            pbar.update(1)
                    finally:
                        for executor in executors.values():
                            executor.shutdown(wait=True)
                else:
                    # Single-GPU sequential mode
                    import torch
                    set_process_visible_device(available_gpus[0], torch_module=torch)
                    torch.cuda.set_device(0)

                    wrapper_kwargs = {
                        "model_config": model_config,
                        "num_tensor_parallel_workers": num_tensor_parallel_workers,
                        "expert_parallel_size": expert_parallel_size,
                        "profile_method": args.profile_method,
                        "rank": ep_rank,
                        "output_dir": args.output_dir,
                        "use_vllm_kernel": use_vllm_kernel,
                        "use_fp8": resolved_use_fp8,
                        "per_channel_quant": args.per_channel_quant,
                        "block_shape": resolved_block_shape,
                        "routed_layer_group": routed_layer_group,
                    }
                    if hasattr(args, "routing_runtime_path"):
                        wrapper_kwargs["routing_runtime_path"] = args.routing_runtime_path
                    if hasattr(args, "gating_runtime_context"):
                        wrapper_kwargs["gating_runtime_context"] = (
                            args.gating_runtime_context
                        )
                    if attestation_state is not None:
                        wrapper_kwargs.update(
                            vllm_version=attestation_state["vllm_version"],
                            worker_kind="driver",
                            worker_global_rank=0,
                            worker_local_rank=0,
                            allow_unverified_runtime=attestation_state.get(
                                "allow_unverified_runtime", False
                            ),
                        )
                    elif getattr(args, "vllm_version", None) is not None:
                        wrapper_kwargs.update(
                            vllm_version=args.vllm_version,
                            allow_unverified_runtime=bool(
                                getattr(args, "allow_unverified_runtime", False)
                            ),
                        )

                    wrapper = moe_wrapper_class(**wrapper_kwargs)
                    if attestation_state is not None:
                        if not _validate_moe_worker_payloads(
                            [wrapper.get_worker_receipt() or {}],
                            attestation_state=attestation_state,
                            launcher="single_process",
                            world_size=1,
                            tp_size=num_tensor_parallel_workers,
                            ep_size=expert_parallel_size,
                            platform=detect_platform(torch),
                            output_dir=args.output_dir,
                        ):
                            return pd.DataFrame()

                    for test_case in test_cases:
                        result = wrapper.profile(**_profile_args(test_case))
                        _collect_result(result)
                        pbar.update(1)

    # Collect remaining Ray results
    if not args.disable_ray and ray_promises:
        results = ray.get(ray_promises)
        for r in results:
            result = dict(r)
            result["measurement_type"] = measurement_type
            all_results.append(result)

    df = pd.DataFrame(all_results)
    # the time_stats column is a dict, so we need to expand it into columns recursively
    df = (
        pd.json_normalize(df["time_stats"])
        .add_prefix("time_stats.")
        .join(df.drop(columns=["time_stats"]))
    )
    if isinstance(routing_inputs, RouteSweep):
        for op in get_family_profiling_names(MOE_FAMILY):
            check_repeated_timing(df, op)
    df = serialize_typed_operator_contract_column(df)
    for key, value in routing_runtime_metadata.items():
        if key not in df.columns:
            df[key] = value
        else:
            df[key] = df[key].fillna(value)

    if routing_runtime_path == "position_cyclic":
        from types import SimpleNamespace
        from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts
        df = _attach_moe_output_metadata(df, precision_str=ModelConfig._dtype_to_str(model_config.dtype),
            model_arch=_resolve_model_arch_for_metadata(model_config), model_architecture_profile=model_config.get_model_architecture_profile().profile_id,
            quant_signature=_resolve_quant_signature_for_metadata(model_config), measurement_type=measurement_type)
        replica = SimpleNamespace(model_config=model_config, moe_tensor_parallel_size=1,
            moe_expert_parallel_size=expert_parallel_sizes[0])
        bindings = position_moe_operator_facts(df, replica)
        expected = {(case["routing_cell"]["routing_input"]["moe_input_id"], group.layer_range,
                     case["routing_cell"]["moe_frame_scope"], case["routing_cell"]["source_lane_id"], case["routing_cell"]["ep_id"])
                    for group in routed_layer_groups for case in _position_profile_cases(routing_inputs,expert_parallel_sizes[0])}
        for facts in bindings:
            _validate_canonical_moe_result_df(df, model=model, operator_facts=facts, expected_cells=expected)
    else:
        _validate_canonical_moe_result_df(df, model=model)
    return df


MOE_SCHEMA_VERSION = "moe.v1"


def _position_profile_cases(inputs, ep_size):
    from frontier.moe_routing_policy import source_lane_index_for_ep
    from frontier.profiling.moe.inputs import MoERoutingProfileCell
    cases = []
    for item in inputs:
        cells = [MoERoutingProfileCell(item, "source_local", frame.source_lane_id) for frame in item.source_frames]
        cells += [MoERoutingProfileCell(item, "dp_gathered", source_lane_index_for_ep(ep_id,
            attention_tp_size=ep_size // len(item.source_frames), source_lane_count=len(item.source_frames),
            participant_ep_ids=tuple(range(ep_size))), ep_id) for ep_id in range(ep_size)]
        cases.extend({"routing_cell": cell.to_json()} for cell in cells)
    return cases


def _routing_inputs_for_model(args, model_config):
    """Validate the same explicit input before either planning or native execution."""
    if getattr(args, "profiled_ep_rank", None) == "extremes":
        return RouteSweep.read(args.routing_input_file, model_config)
    if getattr(args, "routing_runtime_path", "standard_fused_topk") != "position_cyclic":
        return None
    from frontier.profiling.moe.inputs import read_routing_profile_inputs
    if (model_config.get_model_architecture_profile().profile_id != "step5"
            or args.num_tensor_parallel_workers != [1] or args.expert_parallel_sizes not in ([16], [32])):
        raise ValueError("position profiling requires Step/MoE-TP1 with one TP8/DP2/EP16 or TP8/DP4/EP32 geometry")
    inputs = read_routing_profile_inputs(args.routing_input_file)
    dp_size = args.expert_parallel_sizes[0] // 8
    if any(len(item.source_frames) != dp_size for item in inputs):
        raise ValueError(f"position profiling requires all {dp_size} explicit DP source frames")
    return inputs


def _dry_run(args: argparse.Namespace, num_tokens_to_profile: List[int]) -> Dict[str, Any]:
    lane_rows = getattr(args, "dp_lane_local_rows", None)
    cases_per_parallel_point = 1 if lane_rows else _get_moe_cases_per_parallel_point(args)
    models = {}
    for model in args.models:
        model_config = ModelConfig.from_model_name(model)
        if not model_config.is_moe:
            raise ValueError(f"Model {model} is not a MoE model (is_moe=False)")
        use_fp8, block_shape = _resolve_fp8_settings(
            model_config, args.use_fp8, args.block_shape, model
        )
        expert_parallel_sizes = resolve_moe_expert_parallel_sizes(
            model_config.num_experts, args.expert_parallel_sizes
        )
        routed_layer_groups = _routed_layer_groups_to_profile(model_config)
        routing_inputs = _routing_inputs_for_model(args, model_config)
        models[model] = {
            "gating_runtime_context": args.gating_runtime_context,
            "routing_runtime_path": args.routing_runtime_path,
            "num_experts": model_config.num_experts,
            "num_experts_per_tok": model_config.num_experts_per_tok,
            "hidden_dim": model_config.embedding_dim,
            "use_fp8": use_fp8,
            "block_shape": block_shape,
            "local_experts_by_expert_parallel_size": {
                str(size): model_config.num_experts // size for size in expert_parallel_sizes
            },
            "tensor_parallel_sizes": list(args.num_tensor_parallel_workers),
            "routed_layer_groups": [
                group.row_metadata()
                for group in routed_layer_groups
                if group is not None
            ],
            "profiled_steps": _count_moe_configurations(
                num_tokens_count=len(num_tokens_to_profile),
                tensor_parallel_count=len(args.num_tensor_parallel_workers),
                expert_parallel_count=len(expert_parallel_sizes),
                routed_layer_group_count=len(routed_layer_groups),
                cases_per_parallel_point=cases_per_parallel_point,
                routing_inputs=routing_inputs, expert_parallel_sizes=expert_parallel_sizes,
            ),
        }
        if lane_rows:
            tasks = _lane_rank_tasks(args, model_config)
            models[model]["rank_tasks"] = tasks
            models[model]["profiled_steps"] = len(tasks)
        if isinstance(routing_inputs, RouteSweep):
            models[model]["rank_tasks"] = [dict(case, expert_parallel_size=ep) for ep in expert_parallel_sizes
                                           for case in routing_inputs.cases(ep)]
        elif routing_inputs is not None:
            models[model]["routing_inputs"] = [item.to_json() for item in routing_inputs]
    result = {
        "profile_method": args.profile_method,
        "load_distributions": (
            list(args.load_distributions) if args.enable_load_imbalance else ["uniform"]
        ),
        "cases_per_parallel_point": cases_per_parallel_point,
        "num_tokens": list(num_tokens_to_profile),
        "profiled_ep_rank": args.profiled_ep_rank,
        "models": models,
    }
    if lane_rows:
        result["dp_lane_local_rows"] = [list(rows) for rows in lane_rows]
        result.update(balanced_routing_columns())
    return result


def _attach_runtime_identity(
    df: pd.DataFrame, args: argparse.Namespace, model: str, quant_signature: str
) -> pd.DataFrame:
    from frontier.profiling.common.runtime_identity import (
        attach_identity_columns,
        measure_runtime_identity,
    )

    identity = measure_runtime_identity(
        model_name=model,
        source_revision=args.source_revision,
        model_config_revision=args.model_config_revision,
        schema_version=MOE_SCHEMA_VERSION,
        quant_signature=quant_signature,
        parallel_groups={"engine_tensor_parallel": 1},
        graph_mode="eager",
    )
    return pd.DataFrame(attach_identity_columns(df.to_dict("records"), identity))


def _get_available_gpus(num_gpus: int) -> List[int]:
    """Discover GPUs without initializing torch in the parent process."""
    return get_available_gpu_ids(num_gpus)


def main():
    args, use_vllm_kernel_default = parse_args()
    if args.dry_run:
        num_tokens_to_profile = _num_tokens_for_args(args)
        print(json.dumps(_dry_run(args, num_tokens_to_profile), indent=2))
        return
    ensure_unverified_runtime_output_allowed(
        args.output_dir,
        allow_unverified_runtime=args.allow_unverified_runtime,
    )
    if not use_vllm_kernel_default:
        non_admissible_msg = (
            "MoE profiling with --disable_load_imbalance (frontier_loop) is "
            "non-admissible for native timing; remove --disable_load_imbalance "
            "or pass --allow_unverified_runtime for quarantined debug output."
        )
        if not args.allow_unverified_runtime:
            raise RuntimeError(non_admissible_msg)
        quarantine_path = write_unverified_debug_quarantine(
            target_path=args.output_dir,
            default_stem="moe",
            vllm_version_label=args.vllm_version,
            producer_family="moe",
            op_family="moe",
            execution_mode="native",
            executed_provider="frontier_loop",
            errors=(non_admissible_msg,),
            suppressed_production_paths=(
                Path(args.output_dir) / "compute" / args.device / "moe_config.yaml",
            ),
        )
        print(f"Quarantined unverified MoE debug run to: {quarantine_path}")
        return
    quarantine_path = run_preflight_version_and_dependency_checks(
        allow_unverified_runtime=args.allow_unverified_runtime,
        target_path=args.output_dir,
        default_stem="moe",
        vllm_version_label=args.vllm_version,
        producer_family="moe",
        op_family="moe",
        execution_mode="native",
        check_fn=lambda: (
            require_profiling_dependencies("moe", ("torch", "vllm", "triton")),
            check_vllm_version(args.vllm_version),
        ),
        suppressed_production_paths=(Path(args.output_dir) / "compute" / args.device / "moe_config.yaml",),
    )
    if quarantine_path is not None:
        print(f"Quarantined unverified MoE runtime check to: {quarantine_path}")
        return
    bind_vllm_op_adapter(args.vllm_version)
    ray_initialized_by_main = False

    try:
        # Display execution mode
        if args.disable_ray:
            print(f"\n🔧 Execution mode: Non-Ray (multiprocessing)")
            print(f"   Requested GPUs: {args.num_gpus}")
        else:
            print(f"\n🔧 Execution mode: Ray")
            print(f"   Requested GPUs: {args.num_gpus}")

            # Check Ray availability
            if not RAY_AVAILABLE:
                raise RuntimeError("Ray is not available. Use --disable_ray flag.")
            else:
                # Initialize Ray with dashboard disabled to avoid agent issues
                if not ray.is_initialized():
                    try:
                        ray.init(
                            include_dashboard=False,
                            configure_logging=False,
                            logging_level="warning",
                        )
                        ray_initialized_by_main = True
                        print("   ✓ Ray initialized successfully")
                    except Exception as e:
                        raise RuntimeError(
                            "Ray initialization failed. Use --disable_ray for explicit "
                            "non-Ray profiling mode after verifying that this mode is "
                            "intended for the run."
                        ) from e

            available_gpus = _get_available_gpus(args.num_gpus)
            actual_num_gpus = len(available_gpus)

            if actual_num_gpus < args.num_gpus:
                raise RuntimeError(
                    f"Requested {args.num_gpus} GPUs but only found {actual_num_gpus} visible (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}). "
                    "Please adjust --num_gpus or CUDA_VISIBLE_DEVICES."
                )

        # Create canonical output directory structure:
        # data/profiling/vllm/<version>/<type>/<hardware>/<model_name>/<op_name>.csv
        device_dir = Path(args.output_dir) / "compute" / args.device

        num_tokens_to_profile = _num_tokens_for_args(args)

        model_configs = {
            model: ModelConfig.from_model_name(model) for model in args.models
        }
        resolved_ep_sizes_by_model = {}
        for model, model_config in model_configs.items():
            if not model_config.is_moe:
                raise ValueError(f"Model {model} is not a MoE model (is_moe=False)")
            resolved_ep_sizes_by_model[model] = resolve_moe_expert_parallel_sizes(
                model_config.num_experts,
                args.expert_parallel_sizes,
            )

        # Interactive confirmation before profiling
        from frontier.profiling.common.confirmation import (
            confirm_profiling_execution,
        )

        config_sections = _build_moe_confirmation_sections(
            args=args,
            model_configs=model_configs,
            resolved_ep_sizes_by_model=resolved_ep_sizes_by_model,
            num_tokens_count=len(num_tokens_to_profile),
            use_vllm_kernel=use_vllm_kernel_default,
        )

        if not confirm_profiling_execution(
            module_name="MoE",
            config_sections=config_sections,
            skip_confirmation=args.skip_confirmation,
        ):
            sys.exit(0)

        # Calculate total combinations using each model's resolved EP domain.
        cases_per_parallel_point = _get_moe_cases_per_parallel_point(args)
        total_combos = sum(
            _count_moe_configurations(
                num_tokens_count=len(num_tokens_to_profile),
                tensor_parallel_count=len(args.num_tensor_parallel_workers),
                expert_parallel_count=len(resolved_ep_sizes_by_model[model]),
                routed_layer_group_count=len(
                    _routed_layer_groups_to_profile(model_configs[model])
                ),
                cases_per_parallel_point=cases_per_parallel_point,
                routing_inputs=_routing_inputs_for_model(args, model_configs[model]),
                expert_parallel_sizes=resolved_ep_sizes_by_model[model],
            )
            for model in args.models
        )
        if args.dp_lane_local_rows:
            total_combos = sum(len(_lane_rank_tasks(args, config))
                               for config in model_configs.values())
        pbar = tqdm(total=total_combos)

        config_written = False
        for model in args.models:
            # Load model config for metadata
            model_config = model_configs[model]
            _, precision_str = _resolve_precision_for_model(model_config, args.precision, model)
            attestation_state: Dict[str, Any] = {
                "vllm_version": args.vllm_version,
                "allow_unverified_runtime": args.allow_unverified_runtime,
                "quarantine_path": None,
                "last_receipts": None,
                "last_topology": None,
                "last_platform": None,
            }
            result_df = profile_model(
                args,
                model,
                num_tokens_to_profile,
                pbar,
                use_vllm_kernel_default,
                attestation_state=attestation_state,
            )
            if attestation_state["quarantine_path"] is not None:
                print(f"Quarantined unverified MoE run to: {attestation_state['quarantine_path']}")
                return
            output_file = build_profile_method_output_path(
                output_root=args.output_dir,
                profiling_type="compute",
                hardware=args.device,
                model_name=model,
                op_name="moe",
                profile_method=args.profile_method,
            )
            model_arch = _resolve_model_arch_for_metadata(model_config)
            model_architecture_profile = (
                model_config.get_model_architecture_profile().profile_id
            )
            quant_signature = _resolve_quant_signature_for_metadata(model_config)
            measurement_type = profile_method_to_measurement_type(
                args.profile_method
            ).value
            result_df = _attach_moe_output_metadata(
                result_df,
                precision_str=precision_str,
                model_arch=model_arch,
                model_architecture_profile=model_architecture_profile,
                quant_signature=quant_signature,
                measurement_type=measurement_type,
            )
            if resolve_runtime_attention_family(model_config).family_id == STEP5_ATTENTION_FAMILY.family_id:
                result_df = result_df.assign(**step5_measurement_columns())
            if args.source_revision is not None:
                result_df = _attach_runtime_identity(
                    result_df, args, model, quant_signature
                )
            if attestation_state["last_receipts"] is None:
                raise RuntimeError("MoE worker attestation did not produce participant receipts")
            publisher = StagedGenerationPublisher(output_file.parent, "moe")
            staged_csv = publisher.register_artifact(
                output_file.name,
                output_file.name,
                measurement_type,
                flat_path=output_file,
            )
            result_df.to_csv(staged_csv, index=False)
            if not config_written:
                config_payload = vars(args).copy()
                config_payload[
                    "resolved_expert_parallel_sizes_by_model"
                ] = resolved_ep_sizes_by_model
                publisher.stage_text(
                    "moe_config.yaml",
                    yaml.dump(config_payload),
                    logical_name="moe_config.yaml",
                    measurement_family=measurement_type,
                    flat_path=device_dir / "moe_config.yaml",
                )
            flat_sidecar = sidecar_path_for(output_file)
            staged_sidecar = publisher.staged_path(flat_sidecar.name)
            provenance_env, written_sidecar = write_verified_provenance_sidecar(
                primary_artifact_path=staged_csv,
                artifact_paths=(staged_csv,),
                vllm_version_label=args.vllm_version,
                platform=attestation_state["last_platform"],
                op_family="moe",
                producer_family="moe",
                execution_mode="native",
                measurement_family=measurement_type,
                launch_topology=attestation_state["last_topology"],
                participant_receipts=attestation_state["last_receipts"],
                device_sku=args.device,
                model_name=model,
                model_architecture_profile=model_architecture_profile,
                quant_signature=quant_signature,
                source_revision=args.source_revision,
                sidecar_output_path=staged_sidecar,
            )
            publisher.register_mirror(written_sidecar.name, flat_sidecar)
            publisher.commit(
                provenance=provenance_env,
                expected_cases=(f"{model}:{measurement_type}",),
            )
            config_written = True
            print(f"✓ Saved MoE profiling data to: {output_file}")
    finally:
        if ray_initialized_by_main and ray is not None and ray.is_initialized():
            print("[INFO] Shutting down Ray runtime for MoE profiling cleanup.")
            ray.shutdown()


if __name__ == "__main__":
    main()
