"""
Linear Operations Profiling Main Entry Point.

This module provides the main entry point for profiling linear operations
(MLP, LayerNorm, projections, etc.) for LLM inference simulation.

Multi-GPU modes:
    1. Ray mode (default): Uses Ray for distributed profiling across GPUs
    2. Non-Ray mode (--disable_ray): Uses torch.multiprocessing for multi-GPU support
       - When --num_gpus > 1: Spawns multiple processes, each bound to a different GPU
       - When --num_gpus = 1: Single GPU sequential execution (original behavior)

Usage:
    # Single GPU mode (recommended for small tasks)
    python -m frontier.profiling.linear_op.main \
        --models meta-llama/Llama-2-7b-hf \
        --num_gpus 1 \
        --disable_ray \
        --max_tokens 1024 \
        --num_tensor_parallel_workers 1 2

    # Multi-GPU mode with Ray
    python -m frontier.profiling.linear_op.main \
        --models meta-llama/Llama-2-7b-hf \
        --num_gpus 2 \
        --max_tokens 1024 \
        --num_tensor_parallel_workers 1 2

Note: When --is_moe is set, MLP-specific profiling operations are skipped
because MoE models use expert layers instead of dense MLP layers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, cast
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

from frontier.profiling.common.version_args import add_vllm_version_argument, resolve_output_root
from frontier.profiling.common.vllm_compat import check_vllm_version
from frontier.profiling.vllm_adapters import (
    bind_vllm_op_adapter,
    validate_supported_vllm_version,
)
from frontier.config.precision_type import PrecisionType
from frontier.profiling.linear_op.replicated_ops import (
    deduplicate_tp1_rows,
    split_replicated_result,
)
import pandas as pd
import yaml
from tqdm import tqdm

try:
    import torch
except ImportError:
    torch = None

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
    write_verified_provenance_sidecar,
)
from frontier.provenance import StagedGenerationPublisher
from frontier.provenance.contract import LaunchTopology
from frontier.profiling.linear_op.ray_setup_hook import (
    disable_ray_datasets_serializers,
)
from frontier.profiling.linear_op.profiling_plan import (
    build_profiling_plan,
    build_sequence_parallel_shared_expert_plan,
    tensor_parallel_sweep_exclusion,
)
from frontier.operators.typed_contracts import serialize_typed_operator_contract_column
from frontier.profiling.common.output_paths import build_profile_method_output_path
from frontier.profiling.common.profile_method import (
    EXPORTABLE_PROFILE_METHOD_CHOICES,
    normalize_profile_method,
    profile_method_to_measurement_type,
    require_profiling_dependencies,
)
from frontier.profiling.common.token_grids import get_num_tokens_to_profile


LINEAR_OP_SCHEMA_VERSION = "linear_op.v1"


def _ensure_torch_available():
    if torch is None:
        raise ImportError(
            "Linear-op profiling requires torch. Install the dedicated GPU profiling "
            "environment before running this entrypoint."
        )
    return torch


def _get_available_gpus(num_gpus: int) -> List[int]:
    """Discover GPUs without initializing torch in the parent process."""
    return get_available_gpu_ids(num_gpus)


# Global variable to track CUDA initialization and process-local attestation
_CUDA_INITIALIZED = False
_CUDA_GPU_ID = None
_CUDA_GPU_LOCAL_IDX = None
_PROCESS_ATTESTED_KEYS: set[tuple[Any, ...]] = set()


def _worker_attest_linear_op_task(
    task_args: Tuple[Dict[str, Any], int, int, str, bool]
) -> Dict[str, Any]:
    """Attest one ProcessPoolExecutor GPU worker process once outside timed spans."""
    global _CUDA_INITIALIZED, _CUDA_GPU_ID, _CUDA_GPU_LOCAL_IDX
    torch_module = _ensure_torch_available()
    from frontier.profiling.linear_op.linear_op_wrapper import linear_op_wrapper_class

    wrapper_args, gpu_id, gpu_local_idx, vllm_version, allow_unverified_runtime = task_args
    if not _CUDA_INITIALIZED:
        raise RuntimeError(
            f"Worker received linear-op attestation for GPU {gpu_id} before GPU initializer ran."
        )
    if _CUDA_GPU_ID != gpu_id or _CUDA_GPU_LOCAL_IDX != gpu_local_idx:
        raise RuntimeError(
            f"Worker initialized with GPU {_CUDA_GPU_ID}/{_CUDA_GPU_LOCAL_IDX}, got {gpu_id}/{gpu_local_idx}."
        )
    if torch_module.cuda.current_device() != gpu_local_idx:
        raise RuntimeError(
            f"Worker current device {torch_module.cuda.current_device()} does not match expected {gpu_local_idx}."
        )

    bind_vllm_op_adapter(vllm_version)
    model_config = ModelConfig(**wrapper_args["model_config_dict"])
    wrapper = linear_op_wrapper_class(wrapper_args.get("profiling_plan"))(
        model_config=model_config,
        num_tensor_parallel_workers=wrapper_args["num_tensor_parallel_workers"],
        profile_method=wrapper_args["profile_method"],
        rank=0,
        output_dir=wrapper_args["output_dir"],
        profiling_plan=wrapper_args.get("profiling_plan"),
        vllm_version=vllm_version,
        worker_kind="process_pool_worker",
        worker_global_rank=gpu_local_idx,
        worker_local_rank=gpu_local_idx,
        allow_unverified_runtime=allow_unverified_runtime,
    )
    _PROCESS_ATTESTED_KEYS.add(
        (os.getpid(), gpu_id, wrapper_args["num_tensor_parallel_workers"], vllm_version)
    )
    return wrapper.get_worker_receipt() or {}


def _worker_init(gpu_id: int, gpu_local_idx: int):
    """
    Initialize worker process with specific GPU binding.
    Called once when the worker is created.
    """
    global _CUDA_INITIALIZED, _CUDA_GPU_ID, _CUDA_GPU_LOCAL_IDX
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
    _CUDA_GPU_LOCAL_IDX = gpu_local_idx


def _worker_profile_linear_op_task(
    task_args: Tuple[Dict[str, Any], int, int, int]
) -> Dict[str, Any]:
    """
    Worker function for multiprocessing linear op profiling.

    Args:
        task_args: Tuple of (wrapper_args, num_tokens, gpu_id, gpu_local_idx)

    Returns:
        Profiling result dictionary
    """
    global _CUDA_INITIALIZED, _CUDA_GPU_ID, _CUDA_GPU_LOCAL_IDX
    torch_module = _ensure_torch_available()
    from frontier.profiling.linear_op.linear_op_wrapper import linear_op_wrapper_class

    wrapper_args, num_tokens, gpu_id, gpu_local_idx = task_args

    if not _CUDA_INITIALIZED:
        raise RuntimeError(
            f"Worker received linear-op task for GPU {gpu_id} before GPU initializer ran."
        )
    if _CUDA_GPU_ID != gpu_id:
        raise RuntimeError(
            f"Worker initialized with GPU {_CUDA_GPU_ID} but received task for GPU {gpu_id}. "
            f"This indicates a task distribution bug."
        )
    if _CUDA_GPU_LOCAL_IDX != gpu_local_idx:
        raise RuntimeError(
            f"Worker initialized with local index {_CUDA_GPU_LOCAL_IDX} but received task for local index {gpu_local_idx}."
        )
    if torch_module.cuda.current_device() != gpu_local_idx:
        raise RuntimeError(
            f"Worker current device {torch_module.cuda.current_device()} does not match expected local index {gpu_local_idx}."
        )

    # Reconstruct ModelConfig from dict
    vllm_version = wrapper_args.get("vllm_version")
    if vllm_version is not None:
        bind_vllm_op_adapter(vllm_version)
    model_config = ModelConfig(**wrapper_args["model_config_dict"])

    # Create wrapper and run profiling
    extra_wrapper_kwargs: Dict[str, Any] = {}
    if wrapper_args.get("allow_unverified_runtime"):
        extra_wrapper_kwargs["allow_unverified_runtime"] = True
    wrapper = linear_op_wrapper_class(wrapper_args.get("profiling_plan"))(
        model_config=model_config,
        num_tensor_parallel_workers=wrapper_args["num_tensor_parallel_workers"],
        profile_method=wrapper_args["profile_method"],
        rank=0,  # rank is 0 within this single-GPU process
        output_dir=wrapper_args["output_dir"],
        profiling_plan=wrapper_args.get("profiling_plan"),
        vllm_version=vllm_version,
        **extra_wrapper_kwargs,
    )

    result = wrapper.profile(num_tokens)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Linear Operations Profiling")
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
        "--output_dir",
        type=str,
        default=None,
        help="Root output directory (default: selected vLLM profiling directory)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="unknown",
        help="Hardware SKU for output path (e.g., a100, h100, a800, rtx_pro_6000)",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=[
            "microsoft/phi-2",
            "internlm/internlm-20b",
            "Qwen/Qwen-72B",
            "meta-llama/Llama-2-7b-hf",
            "codellama/CodeLlama-34b-Instruct-hf",
            "meta-llama/Llama-2-70b-hf",
            "meta-llama/Meta-Llama-3-8B",
            "meta-llama/Meta-Llama-3-70B",
        ],
        help="Models to profile",
    )
    parser.add_argument(
        "--num_tensor_parallel_workers",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Number of tensor parallel workers to profile",
    )
    parser.add_argument(
        "--attn_tp",
        type=int,
        nargs="+",
        default=None,
        help="Attention TP sizes to profile (defaults to --num_tensor_parallel_workers)",
    )
    parser.add_argument(
        "--ffn_tp",
        type=int,
        nargs="+",
        default=None,
        help="FFN TP sizes to profile (defaults to --num_tensor_parallel_workers)",
    )
    parser.add_argument(
        "--moe_tp",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Routed MoE TP sizes to profile (defaults to --ffn_tp or "
            "--num_tensor_parallel_workers)"
        ),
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
            "Useful for filling sparse runtime hotspots (e.g., 1032 1048)."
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
        "--deepseek_v4_operator_grid", type=str, default=None,
        help="JSON grid of SP-local, descriptor and logits rows for V4 standalone operators.",
    )
    parser.add_argument(
        "--include_target_embedded_mtp",
        action="store_true",
        help=(
            "Also profile target-embedded MTP compute families "
            "(mtp_fusion_proj, lm_head_linear)."
        ),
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
        "--use_fp8",
        action="store_true",
        default=None,
        help="Enable FP8 W8A8 quantization profiling. Defaults to model config when not set.",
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
        "--is_moe",
        action="store_true",
        help="Skip dense MLP ops profiling (MoE models use expert layers profiled by the MoE module)",
    )
    parser.add_argument(
        "--ray_enable_datasets_serializers",
        action="store_true",
        help=(
            "Enable Ray dataset serializers (imports pyarrow). "
            "Default behavior disables datasets serializers to avoid "
            "libstdc++/pyarrow conflicts in profiling."
        ),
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
            "Disable profiling for replicated ops "
            "(input_layernorm, post_attention_layernorm, add, emb)."
        ),
    )
    parser.add_argument(
        "--sequence_parallel_moe_topology",
        type=int,
        nargs=3,
        default=None,
        metavar=("ATTN_TP", "ATTN_DP", "EP"),
        help=(
            "Also profile TP=1 shared-expert rows with the replicated typed "
            "contract of this one-stage sequence-parallel MoE deployment."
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
        help="Print the profiling plans as JSON and exit without torch or GPUs.",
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
    args.profile_method = normalize_profile_method(args.profile_method)

    return args


def _resolve_tp_ranges(
    args: argparse.Namespace,
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """Resolve independent attention, FFN, MoE, and loop TP ranges."""
    attn_tp = args.attn_tp or args.num_tensor_parallel_workers
    ffn_tp = args.ffn_tp or args.num_tensor_parallel_workers
    configured_moe_tp = getattr(args, "moe_tp", None)
    moe_tp = ffn_tp if configured_moe_tp is None else configured_moe_tp
    all_tps = set(attn_tp + ffn_tp + moe_tp)
    return attn_tp, ffn_tp, moe_tp, sorted(all_tps)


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
    model_config: ModelConfig, requested_precision: str, model: str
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


def _attach_linear_op_output_metadata(
    df: pd.DataFrame,
    *,
    precision_str: str,
    model_arch: str,
    model_architecture_profile: str,
    quant_signature: str,
    measurement_type: str,
) -> pd.DataFrame:
    """Attach required profiling metadata columns to a linear-op dataframe."""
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


def _serialize_linear_op_output(df: pd.DataFrame) -> pd.DataFrame:
    """Serialize profile-owned typed contracts before writing a CSV."""

    return serialize_typed_operator_contract_column(df)


def _split_linear_op_result(
    result: Dict[str, Any],
    replicated_op_names: set[str],
    model_config: ModelConfig,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Split one result while preserving the selected typed width."""

    split_kwargs: Dict[str, Any] = {
        "unpadded_n_embd": model_config.embedding_dim,
    }
    if result.get("typed_operator_contracts") is None:
        split_kwargs["unpadded_n_expanded_embd"] = model_config.mlp_hidden_dim
    return split_replicated_result(
        result,
        replicated_op_names,
        **split_kwargs,
    )


def _materialize_profile_result_rows(
    result: Dict[str, Any],
    *,
    measurement_type: str,
    should_split: bool,
    replicated_op_names: set[str],
    model_config: ModelConfig,
) -> List[Dict[str, Any]]:
    """Materialize only profiling rows that contain measured operators."""

    materialized = dict(result)
    if "time_stats" not in materialized:
        raise KeyError("profiling result must contain a 'time_stats' mapping")
    materialized["measurement_type"] = measurement_type

    candidate_rows = (
        _split_linear_op_result(
            materialized,
            replicated_op_names,
            model_config,
        )
        if should_split
        else (materialized,)
    )
    rows = [dict(row) for row in candidate_rows if row.get("time_stats")]
    for row in rows:
        linear_backends = row.pop("linear_backends", None)
        if linear_backends is None:
            continue
        row_backends = {
            operator: names
            for operator, names in linear_backends.items()
            if operator in row["time_stats"]
        }
        if row_backends:
            row["linear_backends"] = json.dumps(row_backends, sort_keys=True)
    return rows


def _restrict_to_plan_operators(
    result: Dict[str, Any], profiling_plan: Dict[str, Any]
) -> Dict[str, Any]:
    """Keep only the plan's operators; other timed modules ran as shape context."""

    enabled_ops = list(profiling_plan["enabled_ops"])
    missing = [name for name in enabled_ops if name not in result["time_stats"]]
    if missing:
        raise RuntimeError(f"profiling result lacks planned operators {missing}")
    restricted = dict(result)
    restricted["time_stats"] = {
        name: result["time_stats"][name] for name in enabled_ops
    }
    return restricted


def _build_profiling_plans(
    args: argparse.Namespace, model_config: ModelConfig
) -> List[Dict[str, Any]]:
    """Return the TP-sweep plans followed by the optional sequence-parallel plan.

    Profiles that the generic TP sweep cannot represent contribute only the
    sequence-parallel shared-expert plan, so they require that topology.
    """

    if getattr(args, "deepseek_v4_operator_grid", None) is not None:
        if args.num_tokens_list is not None:
            raise ValueError("--deepseek_v4_operator_grid cannot be combined with --num_tokens_list")
        if args.sequence_parallel_moe_topology is not None:
            raise ValueError("--deepseek_v4_operator_grid cannot be combined with --sequence_parallel_moe_topology")
        from frontier.profiling.linear_op.deepseek_v4_plan import build_operator_plans, load_operator_grid

        return build_operator_plans(model_config, load_operator_grid(args.deepseek_v4_operator_grid))
    attn_tp, ffn_tp, moe_tp, all_tps = _resolve_tp_ranges(args)
    exclusion = tensor_parallel_sweep_exclusion(model_config)
    if exclusion is None:
        plans = [
            build_profiling_plan(
                model_config=model_config,
                tp_size=num_tensor_parallel_workers,
                attn_tp=attn_tp,
                ffn_tp=ffn_tp,
                moe_tp=moe_tp,
                disable_replicated=args.disable_replicated,
                is_moe=args.is_moe,
                include_target_embedded_mtp=args.include_target_embedded_mtp,
            )
            for num_tensor_parallel_workers in all_tps
        ]
    elif args.sequence_parallel_moe_topology is None:
        raise ValueError(
            f"{exclusion}; only its sequence-parallel shared-expert rows are "
            "supported, which requires --sequence_parallel_moe_topology"
        )
    else:
        print(f"[INFO] Skipping the TP sweep: {exclusion}", file=sys.stderr)
        plans = []
    if args.sequence_parallel_moe_topology is not None:
        attention_tp_size, attention_dp_size, expert_parallel_size = (
            args.sequence_parallel_moe_topology
        )
        plans.append(
            build_sequence_parallel_shared_expert_plan(
                model_config,
                attention_tp_size=attention_tp_size,
                attention_dp_size=attention_dp_size,
                expert_parallel_size=expert_parallel_size,
            )
        )
    for plan in plans:
        plan["num_tokens"] = get_num_tokens_to_profile(
            args.max_tokens, extra_num_tokens=args.extra_num_tokens,
            num_tokens_list=args.num_tokens_list,
        )
    return plans


def _plan_summary(plan: Dict[str, Any], num_tokens: List[int]) -> Dict[str, Any]:
    contracts = plan["typed_operator_contracts"]
    num_tokens = plan.get("num_tokens", num_tokens)
    summary = {
        "tp_size": plan["tp_size"],
        "sequence_parallel_moe_topology": plan.get("sequence_parallel_moe_topology"),
        "enabled_ops": list(plan["enabled_ops"]),
        "replicated_ops": list(plan["replicated_ops"]),
        "padded_n_embd": plan["padded_n_embd"],
        "padded_n_expanded_embd": plan["padded_n_expanded_embd"],
        "operator_contracts": {
            name: {
                "operator_family_id": contract["operator_family_id"],
                "tensor_parallel_mode": contract["tensor_parallel_mode"],
                "selected_tensor_parallel_size": contract["selected_tensor_parallel_size"],
                "effective_ffn_width": contract["effective_ffn_width"],
            }
            for name, contract in contracts.items()
        },
        "num_token_points": len(num_tokens) if plan["enabled_ops"] else 0,
        "skip_reasons": list(plan["skip_reasons"]),
    }
    if "row_axis" in plan:
        summary.update(plan_name=plan["plan_name"], row_axis=plan["row_axis"],
                       num_tokens=list(num_tokens), attention_tp_size=plan["attention_tp_size"])
        summary["operator_contracts"] = dict(contracts)
    return summary



def _dry_run(args: argparse.Namespace, num_tokens_to_profile: List[int]) -> Dict[str, Any]:
    models = {}
    for model in args.models:
        model_config = ModelConfig.from_model_name(model)
        plans = _build_profiling_plans(args, model_config)
        models[model] = {
            "attention_family": model_config.get_attention_family().family_id,
            "quantization": (
                None
                if model_config.quantization_config is None
                else {
                    "quant_method": model_config.quantization_config.quant_method,
                    "weight_block_size": model_config.quantization_config.weight_block_size,
                }
            ),
            "plans": [_plan_summary(plan, num_tokens_to_profile) for plan in plans],
            "profiled_steps": sum(
                len(plan["num_tokens"]) for plan in plans if plan["enabled_ops"]
            ),
        }
    if getattr(args, "deepseek_v4_operator_grid", None) is not None:
        num_tokens_to_profile = sorted({
            row for model in models.values() for plan in model["plans"] for row in plan["num_tokens"]
        })
    return {
        "profile_method": args.profile_method,
        "num_tokens": list(num_tokens_to_profile),
        "models": models,
    }


def _attach_runtime_identity(
    df: pd.DataFrame, args: argparse.Namespace, model: str, model_config: ModelConfig
) -> pd.DataFrame:
    from frontier.profiling.common.runtime_identity import (
        attach_identity_columns,
        measure_runtime_identity,
    )

    identity = measure_runtime_identity(
        model_name=model,
        source_revision=args.source_revision,
        model_config_revision=args.model_config_revision,
        schema_version=LINEAR_OP_SCHEMA_VERSION,
        quant_signature=model_config.get_quant_signature(),
        parallel_groups={"engine_tensor_parallel": 1},
        graph_mode="eager",
    )
    return pd.DataFrame(attach_identity_columns(df.to_dict("records"), identity))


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


def _validate_linear_op_worker_payloads(
    payloads: list[dict],
    *,
    attestation_state: Dict[str, Any] | None,
    launcher: str,
    world_size: int,
    tp_size: int,
    platform: str,
    output_dir: str | Path,
) -> bool:
    """Validate worker receipt payloads; return False if quarantined under --allow_unverified_runtime."""
    if attestation_state is None:
        return True
    topology = LaunchTopology(
        launcher=launcher,
        world_size=world_size,
        nnodes=1,
        nproc_per_node=world_size,
        tp_size=max(1, int(tp_size)),
        logical_tp_emulation=(int(tp_size) > 1),
    )
    validated_receipts, quarantine_path = validate_worker_payloads_or_quarantine(
        payloads,
        allow_unverified_runtime=bool(attestation_state.get("allow_unverified_runtime", False)),
        target_path=output_dir,
        default_stem="linear_op",
        vllm_version_label=attestation_state["vllm_version"],
        platform=platform,
        producer_family="linear_op",
        op_family="linear_op",
        execution_mode="native",
        launch_topology=topology,
        suppressed_production_paths=(Path(output_dir) / "linear_op_config.yaml",),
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
    *,
    attestation_state: Dict[str, Any] | None = None,
):
    """
    Profile linear operations for a given model.

    Multi-GPU support:
    - Ray mode: Uses Ray actors for distributed profiling
    - Non-Ray mode with num_gpus > 1: Uses ProcessPoolExecutor for multi-GPU profiling
    - Non-Ray mode with num_gpus = 1: Sequential single-GPU profiling
    """
    from frontier.profiling.linear_op.linear_op_wrapper import linear_op_wrapper_class

    model_config = ModelConfig.from_model_name(model)
    dtype, _ = _resolve_precision_for_model(model_config, args.precision, model)
    _resolve_fp8_settings(model_config, args.use_fp8, args.block_shape, model)

    all_results = []
    measurement_type = profile_method_to_measurement_type(args.profile_method).value

    # Determine available GPUs for non-Ray mode
    available_gpus = _get_available_gpus(args.num_gpus)
    actual_num_gpus = len(available_gpus)

    if actual_num_gpus < args.num_gpus:
        raise RuntimeError(
            f"Requested {args.num_gpus} GPUs but only found {actual_num_gpus} visible (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}). "
            "Please adjust --num_gpus or CUDA_VISIBLE_DEVICES."
        )

    # Convert model_config to dict for multiprocessing serialization
    model_config_dict = model_config.to_dict()
    model_output_dir = build_profile_method_output_path(
        output_root=args.output_dir,
        profiling_type="compute",
        hardware=args.device,
        model_name=model,
        op_name="linear_op",
        profile_method=args.profile_method,
    ).parent

    sequence_parallel_results: List[Dict[str, Any]] = []
    for profiling_plan in _build_profiling_plans(args, model_config):
        plan_num_tokens = profiling_plan["num_tokens"]
        num_tensor_parallel_workers = profiling_plan["tp_size"]
        is_sequence_parallel_plan = ("sequence_parallel_moe_topology" in profiling_plan
                                     or "row_axis" in profiling_plan)

        if not profiling_plan["enabled_ops"]:
            skip_reasons = profiling_plan.get("skip_reasons", [])
            reason_text = "; ".join(skip_reasons) if skip_reasons else "no enabled ops"
            print(
                f"[WARNING] Skipping TP={num_tensor_parallel_workers} for model {model}: {reason_text}"
            )
            pbar.update(len(plan_num_tokens))
            continue

        # Determine whether to split replicated ops into separate TP=1 rows.
        _replicated_op_names = set(
            cast(Iterable[str], profiling_plan.get("replicated_ops", []))
        )
        _should_split = bool(
            num_tensor_parallel_workers > 1
            and _replicated_op_names
            and not args.disable_replicated
        )

        def _collect_result(result):
            """Append result rows, splitting replicated ops if needed.

            Sequence-parallel shared-expert rows are TP=1 rows with their own
            typed contract, so they bypass the TP=1 deduplication.
            """
            if is_sequence_parallel_plan:
                sequence_parallel_results.extend(
                    _materialize_profile_result_rows(
                        _restrict_to_plan_operators(result, profiling_plan),
                        measurement_type=measurement_type,
                        should_split=False,
                        replicated_op_names=set(),
                        model_config=model_config,
                    )
                )
                return
            all_results.extend(
                _materialize_profile_result_rows(
                    result,
                    measurement_type=measurement_type,
                    should_split=_should_split,
                    replicated_op_names=_replicated_op_names,
                    model_config=model_config,
                )
            )

        profile_vllm_version = getattr(args, "vllm_version", None)
        if profile_vllm_version is not None:
            if "row_axis" in profiling_plan:
                from frontier.profiling.linear_op.deepseek_v4_operators import (
                    SUPPORTED_VLLM_VERSIONS as DSV4_SUPPORTED_VLLM_VERSIONS,
                )

                validate_supported_vllm_version(
                    profile_vllm_version,
                    DSV4_SUPPORTED_VLLM_VERSIONS,
                    component="DeepseekV4OperatorWrapper",
                )
            bind_vllm_op_adapter(profile_vllm_version)

        # Common wrapper arguments
        wrapper_args = {
            "model_config_dict": model_config_dict,
            "num_tensor_parallel_workers": num_tensor_parallel_workers,
            "profile_method": args.profile_method,
            "output_dir": str(model_output_dir),
            "profiling_plan": profiling_plan,
            "vllm_version": profile_vllm_version,
            "allow_unverified_runtime": bool(
                getattr(args, "allow_unverified_runtime", False)
            ),
        }

        if not args.disable_ray:
            # Ray mode
            if not RAY_AVAILABLE:
                raise RuntimeError("Ray is not available. Use --disable_ray flag.")

            promises = []
            runtime_env = {"env_vars": {"KINETO_LOG_LEVEL": "5"}}
            if not args.ray_enable_datasets_serializers:
                disable_ray_datasets_serializers()
                runtime_env["worker_process_setup_hook"] = (
                    "frontier.profiling.linear_op.ray_setup_hook."
                    "disable_ray_datasets_serializers"
                )
            model_wrapper_actor = ray.remote(
                num_cpus=1,
                num_gpus=1,
            )(
                linear_op_wrapper_class(profiling_plan),
            ).options(runtime_env=runtime_env)

            actor_kwargs = (
                {
                    "vllm_version": attestation_state["vllm_version"],
                    "worker_kind": "ray_actor",
                    "allow_unverified_runtime": attestation_state.get("allow_unverified_runtime", False),
                }
                if attestation_state is not None
                else {}
            )
            model_wrappers = [
                model_wrapper_actor.remote(
                    model_config,
                    num_tensor_parallel_workers,
                    args.profile_method,
                    rank,
                    str(model_output_dir),
                    profiling_plan,
                    **(
                        {
                            **actor_kwargs,
                            "worker_global_rank": rank,
                            "worker_local_rank": rank,
                        }
                        if actor_kwargs
                        else {}
                    ),
                )
                for rank in range(args.num_gpus)
            ]
            if attestation_state is not None:
                receipt_payloads = ray.get([w.get_worker_receipt.remote() for w in model_wrappers])
                if not _validate_linear_op_worker_payloads(
                    receipt_payloads,
                    attestation_state=attestation_state,
                    launcher="ray",
                    world_size=args.num_gpus,
                    tp_size=num_tensor_parallel_workers,
                    platform=detect_platform(torch),
                    output_dir=args.output_dir,
                ):
                    return pd.DataFrame()
            for num_tokens in plan_num_tokens:
                worker_id = len(promises)
                promise = model_wrappers[worker_id].profile.remote(
                    num_tokens,
                )
                promises.append(promise)

                if len(promises) >= args.num_gpus:
                    results = ray.get(promises)
                    for r in results:
                        _collect_result(r)
                    promises = []

                pbar.update(1)

            if promises:
                results = ray.get(promises)
                for r in results:
                    _collect_result(r)

        elif actual_num_gpus > 1:
            # Non-Ray multi-GPU mode: use multiple single-worker executors
            # Each executor is bound to a specific GPU
            gpu_local_idx_map = {
                gpu_id: local_idx for local_idx, gpu_id in enumerate(available_gpus)
            }

            # Distribute tasks across GPUs (round-robin)
            tasks_by_gpu = {gpu_id: [] for gpu_id in available_gpus}
            for idx, num_tokens in enumerate(plan_num_tokens):
                gpu_id = available_gpus[idx % actual_num_gpus]
                tasks_by_gpu[gpu_id].append(
                    (wrapper_args, num_tokens, gpu_id, gpu_local_idx_map[gpu_id])
                )

            ctx = mp.get_context('spawn')
            
            # Create one executor per GPU, each with a single worker
            executors = []
            all_futures = []
            future_to_task = {}
            try:
                attest_futures = []
                for local_idx, gpu_id in enumerate(available_gpus):
                    executor = ProcessPoolExecutor(
                        max_workers=1,
                        mp_context=ctx,
                        initializer=_worker_init,
                        initargs=(gpu_id, gpu_local_idx_map[gpu_id]),
                    )
                    executors.append(executor)
                    if attestation_state is not None:
                        attest_futures.append(
                            executor.submit(
                                _worker_attest_linear_op_task,
                                (
                                    wrapper_args,
                                    gpu_id,
                                    local_idx,
                                    attestation_state["vllm_version"],
                                    attestation_state.get("allow_unverified_runtime", False),
                                ),
                            )
                        )
                if attestation_state is not None:
                    receipt_payloads = [future.result() for future in attest_futures]
                    if not _validate_linear_op_worker_payloads(
                        receipt_payloads,
                        attestation_state=attestation_state,
                        launcher="process_pool",
                        world_size=actual_num_gpus,
                        tp_size=num_tensor_parallel_workers,
                        platform=detect_platform(torch),
                        output_dir=args.output_dir,
                    ):
                        return pd.DataFrame()

                for executor, gpu_id in zip(executors, available_gpus):
                    # Submit all tasks for this GPU to its dedicated executor
                    for task in tasks_by_gpu[gpu_id]:
                        future = executor.submit(_worker_profile_linear_op_task, task)
                        all_futures.append(future)
                        future_to_task[future] = task
                
                # Collect results
                for future in as_completed(all_futures):
                    task = future_to_task[future]
                    try:
                        result = future.result()
                        _collect_result(result)
                    except Exception as e:
                        raise RuntimeError(
                            f"Linear-op profiling task failed for num_tokens={task[1]}."
                        ) from e
                    pbar.update(1)
            except KeyboardInterrupt:
                print(
                    "[INFO] KeyboardInterrupt received in linear-op multi-GPU profiling. "
                    "Cleaning up worker processes..."
                )
                raise
            finally:
                for executor in executors:
                    executor.shutdown(wait=True, cancel_futures=True)
        else:
            # Single-GPU sequential mode
            torch_module = _ensure_torch_available()
            set_process_visible_device(available_gpus[0], torch_module=torch_module)
            torch_module.cuda.set_device(0)

            wrapper_kwargs = (
                {
                    "vllm_version": attestation_state["vllm_version"],
                    "worker_kind": "driver",
                    "worker_global_rank": 0,
                    "worker_local_rank": 0,
                    "allow_unverified_runtime": attestation_state.get("allow_unverified_runtime", False),
                }
                if attestation_state is not None
                else {}
            )
            wrapper = linear_op_wrapper_class(profiling_plan)(
                model_config=model_config,
                num_tensor_parallel_workers=num_tensor_parallel_workers,
                profile_method=args.profile_method,
                rank=0,
                output_dir=str(model_output_dir),
                profiling_plan=profiling_plan,
                **wrapper_kwargs,
            )
            if attestation_state is not None:
                receipt_payload = wrapper.get_worker_receipt() or {}
                if not _validate_linear_op_worker_payloads(
                    [receipt_payload],
                    attestation_state=attestation_state,
                    launcher="single_process",
                    world_size=1,
                    tp_size=num_tensor_parallel_workers,
                    platform=detect_platform(torch_module),
                    output_dir=args.output_dir,
                ):
                    return pd.DataFrame()

            for num_tokens in plan_num_tokens:
                result = wrapper.profile(num_tokens)
                _collect_result(result)
                pbar.update(1)

    # Deduplicate TP=1 replicated rows produced by multiple TP sizes.
    all_results = deduplicate_tp1_rows(
        all_results, tp1_key_fields=("num_tokens", "model_arch", "measurement_type")
    ) + sequence_parallel_results

    if not all_results:
        raise RuntimeError(
            "No profiling results collected. Ensure vLLM ops and FP8 kernels "
            "are available and retry."
        )
    df = pd.DataFrame(all_results)
    if "time_stats" not in df.columns:
        raise RuntimeError(
            f"Missing 'time_stats' column in profiling results for model '{model}'. "
            f"Available columns: {list(df.columns)}. "
            "This may indicate a profiling wrapper issue."
        )
    # the time_stats column is a dict, so we need to expand it into columns recursively and add prefix
    df = (
        pd.json_normalize(df["time_stats"])
        .add_prefix("time_stats.")
        .join(df.drop(columns=["time_stats"]))
    )

    return df


def filter_mlp_columns(df):
    """
    Filter out MLP-specific columns from the DataFrame.

    For MoE models, we want to keep only common linear operation columns
    and exclude MLP-specific columns (mlp_up_proj, mlp_down_proj, mlp_act).

    Args:
        df: Input DataFrame with all profiling data

    Returns:
        DataFrame with MLP-specific columns removed
    """
    mlp_patterns = ["mlp_up_proj", "mlp_down_proj", "mlp_act"]
    cols_to_drop = []

    for col in df.columns:
        for pattern in mlp_patterns:
            if pattern in col:
                cols_to_drop.append(col)
                break

    if cols_to_drop:
        print(f"Filtering out MLP-specific columns: {cols_to_drop}")
        return df.drop(columns=cols_to_drop)
    return df


def main():
    args = parse_args()
    if args.dry_run:
        num_tokens_to_profile = get_num_tokens_to_profile(
            args.max_tokens,
            extra_num_tokens=args.extra_num_tokens,
            num_tokens_list=args.num_tokens_list,
        )
        print(json.dumps(_dry_run(args, num_tokens_to_profile), indent=2))
        return
    if getattr(args, "deepseek_v4_operator_grid", None) is not None:
        from frontier.profiling.linear_op.deepseek_v4_operators import (
            SUPPORTED_VLLM_VERSIONS as DSV4_SUPPORTED_VLLM_VERSIONS,
        )

        validate_supported_vllm_version(
            args.vllm_version,
            DSV4_SUPPORTED_VLLM_VERSIONS,
            component="DeepseekV4OperatorWrapper",
        )
    ensure_unverified_runtime_output_allowed(
        args.output_dir,
        allow_unverified_runtime=args.allow_unverified_runtime,
    )
    quarantine_path = run_preflight_version_and_dependency_checks(
        allow_unverified_runtime=args.allow_unverified_runtime,
        target_path=args.output_dir,
        default_stem="linear_op",
        vllm_version_label=args.vllm_version,
        producer_family="linear_op",
        op_family="linear_op",
        execution_mode="native",
        check_fn=lambda: (
            require_profiling_dependencies("linear-op", ("torch", "vllm")),
            check_vllm_version(args.vllm_version),
        ),
        suppressed_production_paths=(Path(args.output_dir) / "compute" / args.device / "linear_op_config.yaml",),
    )
    if quarantine_path is not None:
        print(f"Quarantined unverified linear-op runtime check to: {quarantine_path}")
        return
    bind_vllm_op_adapter(args.vllm_version)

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

    # Check if is_moe flag is set
    if args.is_moe:
        print("=" * 60)
        print("NOTICE: --is_moe flag is set")
        print("Skipping dense MLP ops (mlp_up_proj, mlp_down_proj, mlp_act).")
        print("MoE expert layers are profiled separately by the MoE module.")
        print("=" * 60)

    num_tokens_to_profile = get_num_tokens_to_profile(
        args.max_tokens,
        extra_num_tokens=args.extra_num_tokens,
        num_tokens_list=args.num_tokens_list,
    )

    # Interactive confirmation before profiling
    from frontier.profiling.common.confirmation import (
        confirm_profiling_execution,
        build_linear_op_config_sections,
    )

    # Load first model config for confirmation display
    first_model = args.models[0]
    first_model_config = ModelConfig.from_model_name(first_model)
    torch_dtype, precision_str = _resolve_precision_for_model(
        first_model_config, args.precision, first_model
    )

    config_sections = build_linear_op_config_sections(
        args=args,
        model_config=first_model_config,
        num_tokens_count=len(num_tokens_to_profile),
        precision_str=precision_str,
        torch_dtype=torch_dtype,
    )

    if not confirm_profiling_execution(
        module_name="Linear Op",
        config_sections=config_sections,
        skip_confirmation=args.skip_confirmation,
    ):
        sys.exit(0)

    total_steps = sum(
        len(plan["num_tokens"])
        for model in args.models
        for plan in _build_profiling_plans(args, ModelConfig.from_model_name(model))
    )
    pbar = tqdm(total=total_steps)

    config_written = False
    for model in args.models:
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
            attestation_state=attestation_state,
        )
        if attestation_state["quarantine_path"] is not None:
            print(f"Quarantined unverified linear-op run to: {attestation_state['quarantine_path']}")
            return

        # Filter out MLP columns if is_moe is set
        if args.is_moe:
            result_df = filter_mlp_columns(result_df)

        model_config = ModelConfig.from_model_name(model)
        _, precision_str = _resolve_precision_for_model(model_config, args.precision, model)
        model_arch = _resolve_model_arch_for_metadata(model_config)
        measurement_type = profile_method_to_measurement_type(args.profile_method).value
        result_df = _attach_linear_op_output_metadata(
            result_df,
            precision_str=precision_str,
            model_arch=model_arch,
            model_architecture_profile=(
                model_config.get_model_architecture_profile().profile_id
            ),
            quant_signature=model_config.get_quant_signature(),
            measurement_type=measurement_type,
        )
        if resolve_runtime_attention_family(model_config).family_id == STEP5_ATTENTION_FAMILY.family_id:
            result_df = result_df.assign(**step5_measurement_columns())
        if args.source_revision is not None:
            result_df = _attach_runtime_identity(result_df, args, model, model_config)
        output_file = build_profile_method_output_path(
            output_root=args.output_dir,
            profiling_type="compute",
            hardware=args.device,
            model_name=model,
            op_name="linear_op",
            profile_method=args.profile_method,
        )
        result_df = _serialize_linear_op_output(result_df)
        if attestation_state["last_receipts"] is None:
            raise RuntimeError("Linear-op worker attestation did not produce participant receipts")
        publisher = StagedGenerationPublisher(output_file.parent, "linear_op")
        staged_csv = publisher.register_artifact(
            output_file.name,
            output_file.name,
            measurement_type,
            flat_path=output_file,
        )
        result_df.to_csv(staged_csv, index=False)
        if not config_written:
            config_dir = Path(args.output_dir) / "compute" / args.device
            publisher.stage_text(
                "linear_op_config.yaml",
                yaml.dump(vars(args)),
                logical_name="linear_op_config.yaml",
                measurement_family=measurement_type,
                flat_path=config_dir / "linear_op_config.yaml",
            )
        flat_sidecar = sidecar_path_for(output_file)
        staged_sidecar = publisher.staged_path(flat_sidecar.name)
        provenance_env, written_sidecar = write_verified_provenance_sidecar(
            primary_artifact_path=staged_csv,
            artifact_paths=(staged_csv,),
            vllm_version_label=args.vllm_version,
            platform=attestation_state["last_platform"],
            op_family="linear_op",
            producer_family="linear_op",
            execution_mode="native",
            measurement_family=measurement_type,
            launch_topology=attestation_state["last_topology"],
            participant_receipts=attestation_state["last_receipts"],
            device_sku=args.device,
            model_name=model,
            model_architecture_profile=model_config.get_model_architecture_profile().profile_id,
            quant_signature=model_config.get_quant_signature(),
            source_revision=args.source_revision,
            sidecar_output_path=staged_sidecar,
        )
        publisher.register_mirror(written_sidecar.name, flat_sidecar)
        publisher.commit(
            provenance=provenance_env,
            expected_cases=(f"{model}:{measurement_type}",),
        )
        config_written = True
        print(f"✓ Saved linear-op profiling data to: {output_file}")


if __name__ == "__main__":
    main()
