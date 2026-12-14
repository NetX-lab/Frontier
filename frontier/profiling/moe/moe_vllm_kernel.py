"""Shared MoE profiling shape/quantization helpers and runner delegation.

This shell contains pure workload/shape/timing utilities shared across MoE
profiling versions and delegates runtime kernel execution cleanly through
``frontier.profiling.moe.runners.get_active_moe_runner(vllm_version)``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from frontier.profiling.common.accelerator import accelerator_platform
from frontier.profiling.common.timer_stats_store import TimerStatsStore
from frontier.profiling.moe.routed_layer_groups import SILU_ACTIVATION
from frontier.profiling.moe.runners import (
    get_active_moe_runner,
    resolve_moe_runner_spec,
)

# Kernel identity entries of the returned stats, and the MoE row column each
# one is reported under. They describe the measured kernel, not its timing.
KERNEL_IDENTITY_COLUMNS = {
    "native_backend": "moe_native_backend",
    "native_experts_class": "moe_native_experts_class",
    "triton_tuning_config": "moe_triton_tuning_config",
}

# FP8 E4M3 max value
FP8_E4M3_MAX = 448.0

MXFP4_WEIGHT_SOURCES = ("checkpoint", "online")

ROUTING_ID_DTYPE_NAMES = {
    "balanced_topk": "int64",
    "grouped_topk_sigmoid": "int32",
    "standard_fused_topk": "int32",
    "uniform_topk": "int32",
}


def get_routing_id_dtype(
    routing_runtime_path: str, *, torch_module: Any = None
) -> Any:
    """Return the native top-k expert-id dtype for a routing runtime path."""

    dtype_name = ROUTING_ID_DTYPE_NAMES[routing_runtime_path]
    resolved_torch = _get_torch() if torch_module is None else torch_module
    return getattr(resolved_torch, dtype_name)


def _get_torch() -> Any:
    override = globals().get("torch")
    if override is not None:
        return override
    import torch as torch_module

    return torch_module


def validate_moe_quantization_mode(*, use_fp8: bool, use_mxfp4: bool) -> str:
    """Return the selected grouped-GEMM quantization mode.

    The standard MoE producer has one physical weight path per measurement.
    FP8 W8A8 and MXFP4/AITER therefore cannot be enabled for the same run.
    Keeping this validation independent of vLLM makes invalid CLI/configuration
    combinations fail on the CPU master before a worker is allocated.
    """

    if use_fp8 and use_mxfp4:
        raise ValueError("use_fp8 and use_mxfp4 are mutually exclusive.")
    if use_mxfp4:
        return "mxfp4"
    if use_fp8:
        return "fp8"
    return "bf16"


def prepared_moe_profile_scopes(
    native: Any,
    source_hidden: Any,
    gathered_hidden: Any,
    scales: Any,
    weights: Any,
    ids: Any,
    expert_map: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Disjoint original-native callables consumed by the selected cell timer."""
    from frontier.operators.families import get_moe_profiling_operators

    context = native.prepared_context(
        gathered_hidden, scales, topk_ids=ids, expert_map=expert_map
    )
    context.update(
        model_architecture_profile="step5",
        routing_runtime_path="position_cyclic",
    )
    scopes: Dict[str, Any] = {
        "moe_grouped_gemm": lambda: native.apply_prepared(
            gathered_hidden,
            scales,
            weights,
            ids,
            expert_map,
            in_dtype=source_hidden.dtype,
        )
    }
    if any(op.name == "moe_input_quantize" for op in get_moe_profiling_operators(context)):
        scopes["moe_input_quantize"] = lambda: native.prepare_source(source_hidden)
    return scopes, context


def plan_mxfp4_weight_layout(
    *,
    num_experts: int,
    hidden_dim: int,
    expert_hidden_dim: int,
    use_gated: bool,
    group_size: int = 32,
) -> Dict[str, object]:
    """Describe the physical MXFP4/AITER expert-weight representation.

    MXFP4 stores two 4-bit values in each byte. E8M0 carries one byte per
    group of ``group_size`` input values. The returned shapes are a CPU-safe
    planning contract; modular runners materialize the packed tensors on GPU.
    """

    dimensions = {
        "num_experts": num_experts,
        "hidden_dim": hidden_dim,
        "expert_hidden_dim": expert_hidden_dim,
        "group_size": group_size,
    }
    for name, value in dimensions.items():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if group_size != 32:
        raise ValueError(f"MXFP4 profiling requires group_size=32, got {group_size}")
    if hidden_dim % 2:
        raise ValueError("hidden_dim must be divisible by 2 for packed FP4 weights")
    if expert_hidden_dim % 2:
        raise ValueError(
            "expert_hidden_dim must be divisible by 2 for packed FP4 weights"
        )
    if hidden_dim % group_size:
        raise ValueError("hidden_dim must be divisible by group_size")
    if expert_hidden_dim % group_size:
        raise ValueError("expert_hidden_dim must be divisible by group_size")

    w13_rows = expert_hidden_dim * (2 if use_gated else 1)
    return {
        "weight_dtype": "uint8",
        "scale_dtype": "uint8",
        "scale_format": "E8M0",
        "packing": "two_fp4_values_per_byte",
        "group_size": group_size,
        "w13_shape": (num_experts, w13_rows, hidden_dim // 2),
        "w2_shape": (num_experts, hidden_dim, expert_hidden_dim // 2),
        "w13_scale_shape": (num_experts, w13_rows, hidden_dim // group_size),
        "w2_scale_shape": (
            num_experts,
            hidden_dim,
            expert_hidden_dim // group_size,
        ),
    }


def _validate_block_shape(
    block_shape: Optional[List[int]],
) -> Optional[Tuple[int, int]]:
    if block_shape is None:
        return None
    if len(block_shape) != 2:
        raise ValueError(
            f"block_shape must have 2 elements, got {len(block_shape)}."
        )
    block_n, block_k = block_shape
    if block_n <= 0 or block_k <= 0:
        raise ValueError(
            f"block_shape must be positive, got {block_shape}."
        )
    return block_n, block_k


def quantize_weights_to_fp8(
    weights: Any,
    per_channel: bool = False,
    block_shape: Optional[List[int]] = None,
    *,
    vllm_version: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Convert weights to FP8 and compute scales."""

    torch_module = _get_torch()
    block_dims = _validate_block_shape(block_shape)
    if block_dims is not None:
        if per_channel:
            raise ValueError(
                "Block-wise FP8 quantization does not support per-channel quantization."
            )
        per_block_cast_to_fp8 = get_active_moe_runner(
            vllm_version
        ).load_per_block_cast_to_fp8()
        block_n, block_k = block_dims
        if weights.ndim == 2:
            w_fp8, w_scale = per_block_cast_to_fp8(
                weights, block_size=[block_n, block_k]
            )
            return w_fp8, w_scale
        if weights.ndim != 3:
            raise ValueError(
                f"Expected 2D or 3D weight tensor, got shape {tuple(weights.shape)}."
            )
        w_list = []
        s_list = []
        for expert_idx in range(weights.size(0)):
            w_fp8, w_scale = per_block_cast_to_fp8(
                weights[expert_idx].contiguous(),
                block_size=[block_n, block_k],
            )
            w_list.append(w_fp8)
            s_list.append(w_scale)
        return torch_module.stack(w_list), torch_module.stack(s_list)
    if per_channel:
        absmax = weights.abs().amax(dim=-1, keepdim=True)
        scale = absmax / FP8_E4M3_MAX
        scale = torch_module.where(scale == 0, torch_module.ones_like(scale), scale)
        w_fp8 = (weights / scale).clamp(
            -FP8_E4M3_MAX, FP8_E4M3_MAX
        ).to(torch_module.float8_e4m3fn)
        return w_fp8, scale.squeeze(-1)

    absmax = weights.abs().amax(dim=(-2, -1), keepdim=True)
    scale = absmax / FP8_E4M3_MAX
    scale = torch_module.where(scale == 0, torch_module.ones_like(scale), scale)
    w_fp8 = (weights / scale).clamp(
        -FP8_E4M3_MAX, FP8_E4M3_MAX
    ).to(torch_module.float8_e4m3fn)
    return w_fp8, scale.squeeze(-1).squeeze(-1)


def quantize_activations_to_fp8(
    activations: Any,
    per_channel_quant: bool,
    block_shape: Optional[List[int]],
    *,
    vllm_version: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Quantize one expert GEMM input to FP8 with dynamic scales, as vLLM does."""

    torch_module = _get_torch()
    moe_kernel_quantize_input = get_active_moe_runner(
        vllm_version
    ).load_moe_kernel_quantize_input()
    return moe_kernel_quantize_input(
        activations,
        None,
        torch_module.float8_e4m3fn,
        per_channel_quant,
        block_shape,
    )


def validate_mxfp4_quantization(
    *, use_mxfp4: bool, mxfp4_weight_source: Optional[str]
) -> None:
    """Require a weight source exactly when the experts are MXFP4."""

    if use_mxfp4 != (mxfp4_weight_source is not None):
        raise ValueError(
            "mxfp4_weight_source must be given exactly when use_mxfp4 is set; "
            f"got use_mxfp4={use_mxfp4}, mxfp4_weight_source={mxfp4_weight_source!r}"
        )
    if mxfp4_weight_source is not None and mxfp4_weight_source not in MXFP4_WEIGHT_SOURCES:
        raise ValueError(
            f"mxfp4_weight_source must be one of {MXFP4_WEIGHT_SOURCES}, "
            f"got {mxfp4_weight_source!r}"
        )


def validate_mxfp4_runtime(
    *,
    model_type: Optional[str],
    mxfp4_weight_source: Optional[str] = "online",
    vllm_version: Optional[str] = None,
) -> None:
    """Admit only the model/platform/version each MXFP4 weight source implements."""

    from frontier.model_architectures import MODEL_ARCHITECTURE_REGISTRY

    torch_module = _get_torch()
    if mxfp4_weight_source == "checkpoint":
        if accelerator_platform(torch_module) != "cuda":
            raise ValueError("Checkpoint-MXFP4/MARLIN profiling requires CUDA")
        spec = resolve_moe_runner_spec(vllm_version)
        if not spec.supports_mxfp4:
            raise NotImplementedError(
                "MXFP4 profiling requires current vLLM's modular fused MoE API."
            )
        return
    if not MODEL_ARCHITECTURE_REGISTRY.supports_mxfp4_moe(model_type):
        raise ValueError("MXFP4 profiling requires model_type='qwen3_5_moe_text'")
    if accelerator_platform(torch_module) != "rocm":
        raise ValueError("MXFP4/AITER profiling requires ROCm")
    spec = resolve_moe_runner_spec(vllm_version)
    if not spec.supports_mxfp4:
        raise NotImplementedError(
            "MXFP4 profiling requires current vLLM's modular fused MoE API."
        )


def validate_mxfp4_materialized_layout(layer: Any, layout: Dict[str, object]) -> None:
    """Check packed storage after native quantization, allowing AITER reshapes."""

    for name, shape_key in (
        ("w13_weight", "w13_shape"),
        ("w2_weight", "w2_shape"),
        ("w13_weight_scale", "w13_scale_shape"),
        ("w2_weight_scale", "w2_scale_shape"),
    ):
        tensor = getattr(layer, name, None)
        expected_bytes = math.prod(layout[shape_key])
        if (
            tensor is None
            or tensor.element_size() != 1
            or tensor.numel() != expected_bytes
        ):
            raise ValueError(
                f"MXFP4 materialized {name} must contain {expected_bytes} packed bytes"
            )


def _collect_cuda_event_stats(step_fn: Any, active_steps: int) -> Dict[str, Any]:
    """Collect device-event samples through PyTorch's CUDA-compatible HIP API."""

    torch_module = _get_torch()
    evict_factory = globals().get("l2_cache_eviction")
    if evict_factory is None:
        from frontier.profiling.common.l2_cache import (
            l2_cache_eviction as evict_factory,
        )
    times = []
    evict_l2 = evict_factory()
    for _ in range(active_steps):
        start_event = torch_module.cuda.Event(enable_timing=True)
        end_event = torch_module.cuda.Event(enable_timing=True)
        evict_l2()
        start_event.record()
        step_fn()
        end_event.record()
        torch_module.cuda.synchronize()
        elapsed_ms = float(start_event.elapsed_time(end_event))
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0.0:
            raise ValueError(f"Invalid device-event timing sample: {elapsed_ms!r}")
        times.append(elapsed_ms)

    summary = TimerStatsStore.get_stats_from_times({"moe_grouped_gemm": times})[
        "moe_grouped_gemm"
    ]
    result = {name: float(value) for name, value in summary.items() if name != "count"}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Non-finite device-event timing statistics")
    result["count"] = summary["count"]
    return result


def _collect_record_function_stats(
    step_fn: Any,
    active_steps: int,
    output_dir: Optional[str],
    operation_name: str,
) -> Dict[str, Any]:
    if not output_dir:
        raise ValueError(
            "output_dir is required for record_function profiling of fused MoE grouped GEMM."
        )

    from frontier.profiling.common.trace.record_function_tracer import (
        RecordFunctionTracer,
    )

    torch_module = _get_torch()
    tracer = RecordFunctionTracer(output_dir)
    with tracer:
        for _ in range(active_steps):
            with torch_module.profiler.record_function(f"vidur_{operation_name}"):
                step_fn()

    time_stats = tracer.get_operation_time_stats()
    if operation_name not in time_stats:
        raise ValueError(
            f"RecordFunctionTracer did not capture '{operation_name}' in fused MoE profiling."
        )
    return time_stats[operation_name]


def block_size_m_ranges(
    *,
    w1_shape: Tuple[int, ...],
    w2_shape: Tuple[int, ...],
    top_k: int,
    dtype: Optional[str],
    block_shape: Optional[List[int]],
    max_tokens: int,
    vllm_version: Optional[str] = None,
) -> List[List[int]]:
    """``[first_num_tokens, last_num_tokens, block_size_m]`` ranges of vLLM's kernel config."""

    return get_active_moe_runner(vllm_version).block_size_m_ranges(
        w1_shape=w1_shape,
        w2_shape=w2_shape,
        top_k=top_k,
        dtype=dtype,
        block_shape=block_shape,
        max_tokens=max_tokens,
    )


def profile_fused_moe_kernel(
    num_tokens: int,
    num_experts: int,
    hidden_dim: int,
    expert_hidden_dim: int,
    top_k: int,
    topk_weights: Any,
    topk_ids: Any,
    tensor_parallel_size: int = 1,
    dtype: Any = None,
    warmup_steps: int = 2,
    active_steps: int = 20,
    use_fp8: bool = False,
    use_mxfp4: bool = False,
    mxfp4_weight_source: Optional[str] = None,
    swiglu_limit: Optional[float] = None,
    per_channel_quant: bool = False,
    block_shape: Optional[List[int]] = None,
    profile_method: str = "cuda_event",
    output_dir: Optional[str] = None,
    global_num_experts: Optional[int] = None,
    expert_map: Optional[Any] = None,
    model_type: Optional[str] = None,
    routing_runtime_path: str = "standard_fused_topk",
    activation: str = SILU_ACTIVATION,
    vllm_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Delegate fused MoE kernel profiling to the active versioned MoE runner."""

    torch_module = _get_torch()
    if dtype is None:
        dtype = torch_module.float16
    runner = get_active_moe_runner(vllm_version)
    return runner.profile_fused_moe_kernel(
        num_tokens=num_tokens,
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        expert_hidden_dim=expert_hidden_dim,
        top_k=top_k,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        tensor_parallel_size=tensor_parallel_size,
        dtype=dtype,
        warmup_steps=warmup_steps,
        active_steps=active_steps,
        use_fp8=use_fp8,
        use_mxfp4=use_mxfp4,
        mxfp4_weight_source=mxfp4_weight_source,
        swiglu_limit=swiglu_limit,
        per_channel_quant=per_channel_quant,
        block_shape=block_shape,
        profile_method=profile_method,
        output_dir=output_dir,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        model_type=model_type,
        routing_runtime_path=routing_runtime_path,
        activation=activation,
    )


def generate_expert_weights(
    num_experts: int,
    hidden_dim: int,
    expert_hidden_dim: int,
    dtype: Any = None,
    use_gated: bool = True,
) -> Tuple[Any, Any]:
    """Generate random expert weights for profiling."""

    torch_module = _get_torch()
    if dtype is None:
        dtype = torch_module.float16
    device = "cuda"
    if use_gated:
        w1 = torch_module.randn(
            num_experts,
            2 * expert_hidden_dim,
            hidden_dim,
            dtype=dtype,
            device=device,
        )
    else:
        w1 = torch_module.randn(
            num_experts,
            expert_hidden_dim,
            hidden_dim,
            dtype=dtype,
            device=device,
        )
    w2 = torch_module.randn(
        num_experts,
        hidden_dim,
        expert_hidden_dim,
        dtype=dtype,
        device=device,
    )
    return w1, w2


__all__ = [
    "FP8_E4M3_MAX",
    "KERNEL_IDENTITY_COLUMNS",
    "MXFP4_WEIGHT_SOURCES",
    "ROUTING_ID_DTYPE_NAMES",
    "_collect_cuda_event_stats",
    "_collect_record_function_stats",
    "_validate_block_shape",
    "block_size_m_ranges",
    "generate_expert_weights",
    "get_routing_id_dtype",
    "plan_mxfp4_weight_layout",
    "prepared_moe_profile_scopes",
    "profile_fused_moe_kernel",
    "quantize_activations_to_fp8",
    "quantize_weights_to_fp8",
    "validate_moe_quantization_mode",
    "validate_mxfp4_materialized_layout",
    "validate_mxfp4_quantization",
    "validate_mxfp4_runtime",
]
