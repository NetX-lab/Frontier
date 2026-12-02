"""vLLM v0.10.2 Triton fused-MoE runner.

Isolated exclusively to legacy vLLM ``v0.10.2`` fused MoE kernels, alignment,
quantization, and routing symbols. Forbidden from importing modular oracle or
later vLLM runner modules.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from frontier.profiling.common.accelerator import accelerator_platform
from frontier.profiling.common.profile_method import (
    normalize_profile_method,
    validate_profile_method_platform,
)
from frontier.profiling.moe.routed_layer_groups import SILU_ACTIVATION
from frontier.profiling.moe.runners import MoERunner


def _load_triton_language() -> Any:
    try:
        import triton.language as tl
    except ImportError as exc:
        raise ImportError(
            "triton.language is required for vLLM v0.10.2 fused MoE kernel profiling."
        ) from exc
    return tl


def _load_v0102_fused_moe_ops() -> Tuple[Any, Any, Any, Any, Any]:
    try:
        from vllm import _custom_ops as vllm_custom_ops
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            get_config_dtype_str,
            invoke_fused_moe_kernel,
            moe_align_block_size,
            try_get_optimal_moe_config,
        )
    except ImportError as exc:
        raise ImportError(
            "vLLM v0.10.2 fused_moe kernel APIs "
            "(invoke_fused_moe_kernel, moe_align_block_size, "
            "try_get_optimal_moe_config, get_config_dtype_str, vllm._custom_ops) "
            "are required."
        ) from exc
    return (
        invoke_fused_moe_kernel,
        moe_align_block_size,
        try_get_optimal_moe_config,
        get_config_dtype_str,
        vllm_custom_ops,
    )


def _load_v0102_moe_kernel_quantize_input() -> Any:
    try:
        from vllm.model_executor.layers.fused_moe.utils import (
            moe_kernel_quantize_input,
        )
    except ImportError as exc:
        raise ImportError(
            "vLLM v0.10.2 FP8 activation quantization utility "
            "vllm.model_executor.layers.fused_moe.utils.moe_kernel_quantize_input "
            "is required."
        ) from exc
    return moe_kernel_quantize_input


def _load_v0102_per_block_cast_to_fp8() -> Any:
    try:
        from vllm.utils.deep_gemm import per_block_cast_to_fp8
    except ImportError as exc:
        raise ImportError(
            "vLLM v0.10.2 block FP8 helper vllm.utils.deep_gemm.per_block_cast_to_fp8 "
            "is required."
        ) from exc
    return per_block_cast_to_fp8


def _invoke_kernel(
    A: Any,
    B: Any,
    C: Any,
    topk_weights: Any,
    sorted_token_ids: Any,
    expert_ids: Any,
    num_tokens_post_padded: Any,
    mul_routed_weight: bool,
    top_k: int,
    config: Dict[str, Any],
    A_scale: Optional[Any] = None,
    B_scale: Optional[Any] = None,
    use_fp8: bool = False,
    per_channel_quant: bool = False,
    block_shape: Optional[List[int]] = None,
    *,
    invoke_fused_moe_kernel_fn: Optional[Any] = None,
) -> None:
    """Invoke vLLM 0.10.x ``invoke_fused_moe_kernel`` with dtype-matched compute_type."""

    import torch

    tl = _load_triton_language()
    if invoke_fused_moe_kernel_fn is None:
        invoke_fused_moe_kernel_fn, _, _, _, _ = _load_v0102_fused_moe_ops()

    dtype = C.dtype
    if dtype == torch.bfloat16:
        compute_type = tl.bfloat16
    elif dtype == torch.float16:
        compute_type = tl.float16
    elif dtype == torch.float32:
        compute_type = tl.float32
    else:
        raise ValueError(f"Unsupported dtype for fused MoE compute_type: {dtype}")

    invoke_fused_moe_kernel_fn(
        A=A,
        B=B,
        C=C,
        A_scale=A_scale,
        B_scale=B_scale,
        B_zp=None,
        topk_weights=topk_weights,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=mul_routed_weight,
        top_k=top_k,
        config=config,
        compute_type=compute_type,
        use_fp8_w8a8=use_fp8,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=per_channel_quant,
        block_shape=block_shape,
        B_bias=None,
    )


def _run_fused_moe_iteration(
    A: Any,
    w1: Any,
    w2: Any,
    intermediate_cache1: Any,
    intermediate_cache2: Any,
    intermediate_cache3: Any,
    out_hidden_states: Any,
    topk_weights: Any,
    sorted_token_ids: Any,
    expert_ids: Any,
    num_tokens_post_padded: Any,
    top_k: int,
    config: Dict[str, Any],
    w1_scale: Optional[Any] = None,
    w2_scale: Optional[Any] = None,
    use_fp8: bool = False,
    per_channel_quant: bool = False,
    block_shape: Optional[List[int]] = None,
    *,
    quantize_activations_fn: Optional[Any] = None,
    moe_sum_fn: Optional[Any] = None,
    invoke_kernel_fn: Optional[Any] = None,
) -> None:
    """Run one local MoE computation step through the v0.10.2 Triton kernels."""

    import torch

    if invoke_kernel_fn is None:
        invoke_kernel_fn = _invoke_kernel
    if moe_sum_fn is None:
        _, _, _, _, vllm_custom_ops = _load_v0102_fused_moe_ops()
        moe_sum_fn = vllm_custom_ops.moe_sum
    if use_fp8 and quantize_activations_fn is None:
        quantize_fn = _load_v0102_moe_kernel_quantize_input()

        def quantize_activations_fn(
            activations: Any,
            per_channel: bool,
            blk_shape: Optional[List[int]],
        ) -> Tuple[Any, Any]:
            return quantize_fn(
                activations, None, torch.float8_e4m3fn, per_channel, blk_shape
            )

    first_input, first_A_scale = A.contiguous(), None
    if use_fp8:
        first_input, first_A_scale = quantize_activations_fn(
            first_input, per_channel_quant, block_shape
        )

    invoke_kernel_fn(
        A=first_input,
        B=w1.contiguous(),
        C=intermediate_cache1,
        topk_weights=topk_weights.contiguous(),
        sorted_token_ids=sorted_token_ids.contiguous(),
        expert_ids=expert_ids.contiguous(),
        num_tokens_post_padded=num_tokens_post_padded.contiguous(),
        mul_routed_weight=False,
        top_k=top_k,
        config=config,
        A_scale=first_A_scale,
        B_scale=w1_scale,
        use_fp8=use_fp8,
        per_channel_quant=per_channel_quant,
        block_shape=block_shape,
    )

    torch.ops._C.silu_and_mul(
        intermediate_cache2,
        intermediate_cache1.view(-1, intermediate_cache1.shape[-1]),
    )
    second_input, second_A_scale = intermediate_cache2, None
    if use_fp8:
        second_input, second_A_scale = quantize_activations_fn(
            second_input, per_channel_quant, block_shape
        )

    invoke_kernel_fn(
        A=second_input,
        B=w2.contiguous(),
        C=intermediate_cache3,
        topk_weights=topk_weights.contiguous(),
        sorted_token_ids=sorted_token_ids.contiguous(),
        expert_ids=expert_ids.contiguous(),
        num_tokens_post_padded=num_tokens_post_padded.contiguous(),
        mul_routed_weight=True,
        top_k=1,
        config=config,
        A_scale=second_A_scale,
        B_scale=w2_scale,
        use_fp8=use_fp8,
        per_channel_quant=per_channel_quant,
        block_shape=block_shape,
    )

    moe_sum_fn(intermediate_cache3, out_hidden_states)


class Vllm0102MoERunner(MoERunner):
    """MoE profiling runner bound exclusively to vLLM v0.10.2 APIs."""

    def load_replicated_linear(self) -> Any:
        try:
            from vllm.model_executor.layers.linear import ReplicatedLinear
        except ImportError as exc:
            raise ImportError(
                "vllm.model_executor.layers.linear.ReplicatedLinear is required "
                "for vllm_version='v0.10.2'."
            ) from exc
        return ReplicatedLinear

    def load_fused_topk(self) -> Any:
        try:
            from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk
        except ImportError as exc:
            raise ImportError(
                "vllm.model_executor.layers.fused_moe.fused_moe.fused_topk is "
                "required for vllm_version='v0.10.2'."
            ) from exc
        return fused_topk

    def load_gate_linear(self) -> Any:
        raise NotImplementedError(
            "GateLinear routing requires vLLM >= v0.28.0; unsupported for "
            "vllm_version='v0.10.2'."
        )

    def load_grouped_topk(self) -> Any:
        raise NotImplementedError(
            "grouped_topk_sigmoid routing requires vLLM >= v0.28.0; unsupported "
            "for vllm_version='v0.10.2'."
        )

    def load_moe_align_block_size(self) -> Any:
        _, moe_align_block_size, _, _, _ = _load_v0102_fused_moe_ops()
        return moe_align_block_size

    def load_get_config_dtype_str(self) -> Any:
        _, _, _, get_config_dtype_str, _ = _load_v0102_fused_moe_ops()
        return get_config_dtype_str

    def load_try_get_optimal_moe_config(self) -> Any:
        _, _, try_get_optimal_moe_config, _, _ = _load_v0102_fused_moe_ops()
        return try_get_optimal_moe_config

    def load_moe_kernel_quantize_input(self) -> Any:
        return _load_v0102_moe_kernel_quantize_input()

    def load_per_block_cast_to_fp8(self) -> Any:
        return _load_v0102_per_block_cast_to_fp8()

    def block_size_m_ranges(
        self,
        *,
        w1_shape: Tuple[int, ...],
        w2_shape: Tuple[int, ...],
        top_k: int,
        dtype: Optional[str],
        block_shape: Optional[List[int]],
        max_tokens: int,
    ) -> List[List[int]]:
        try_get_optimal_moe_config = self.load_try_get_optimal_moe_config()
        ranges: List[List[int]] = []
        for num_tokens in range(1, max_tokens + 1):
            block_size_m = try_get_optimal_moe_config(
                w1_shape=w1_shape,
                w2_shape=w2_shape,
                top_k=top_k,
                dtype=dtype,
                M=num_tokens,
                block_shape=block_shape,
            )["BLOCK_SIZE_M"]
            if ranges and ranges[-1][2] == block_size_m:
                ranges[-1][1] = num_tokens
            else:
                ranges.append([num_tokens, num_tokens, block_size_m])
        return ranges

    def profile_fused_moe_kernel(
        self,
        *,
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
    ) -> Dict[str, Any]:
        import torch
        from frontier.operator_work.grouped_gemm import (
            BLOCK_SIZE_M_COLUMN,
            LOCAL_PADDED_ROWS_COLUMN,
            NUM_TOKENS_POST_PADDED_COLUMN,
        )
        from frontier.profiling.moe.route_sweep import local_block_rows
        from frontier.profiling.moe.moe_vllm_kernel import (
            _collect_cuda_event_stats,
            _collect_record_function_stats,
            _validate_block_shape,
            quantize_weights_to_fp8,
            validate_moe_quantization_mode,
        )

        if dtype is None:
            dtype = torch.float16
        if use_mxfp4 or mxfp4_weight_source is not None:
            raise NotImplementedError(
                "MXFP4 profiling requires vLLM >= v0.28.0 modular fused MoE API; "
                "unsupported for vllm_version='v0.10.2'."
            )
        if activation != SILU_ACTIVATION:
            raise NotImplementedError(
                f"MoE activation {activation!r} needs modular vLLM native BF16 or "
                "block-FP8 experts; vllm_version='v0.10.2' runs SiLU only."
            )

        quantization_mode = validate_moe_quantization_mode(
            use_fp8=use_fp8,
            use_mxfp4=False,
        )
        if type(active_steps) is not int or active_steps <= 0:
            raise ValueError("active_steps must be a positive integer")
        if type(warmup_steps) is not int or warmup_steps < 0:
            raise ValueError("warmup_steps must be a non-negative integer")
        profile_method = normalize_profile_method(profile_method)
        if profile_method not in {"cuda_event", "device_event", "record_function"}:
            raise ValueError(
                "profile_fused_moe_kernel only supports 'cuda_event', 'device_event', "
                f"and 'record_function'. Got profile_method={profile_method!r}."
            )
        validate_profile_method_platform(profile_method, accelerator_platform(torch))

        align_num_experts = (
            int(global_num_experts)
            if global_num_experts is not None
            else int(num_experts)
        )
        if align_num_experts <= 0:
            raise ValueError(f"global_num_experts must be positive, got {align_num_experts}")
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        if expert_map is not None:
            if expert_map.numel() != align_num_experts:
                raise ValueError(
                    "expert_map size must match global_num_experts. "
                    f"Got expert_map.numel()={expert_map.numel()}, global_num_experts={align_num_experts}"
                )
            expert_map = expert_map.to(device=topk_ids.device, dtype=torch.int32)

        device = "cuda"
        if type(tensor_parallel_size) is not int or tensor_parallel_size < 1:
            raise ValueError("tensor_parallel_size must be a positive integer")
        expert_hidden_dim_per_partition = expert_hidden_dim // tensor_parallel_size
        if expert_hidden_dim % tensor_parallel_size != 0:
            raise ValueError(
                f"expert_hidden_dim ({expert_hidden_dim}) must be divisible by "
                f"tensor_parallel_size ({tensor_parallel_size})"
            )

        _validate_block_shape(block_shape)
        base_dtype = torch.bfloat16 if quantization_mode == "fp8" else dtype
        A = torch.randn(num_tokens, hidden_dim, dtype=base_dtype, device=device)

        w1 = torch.randn(
            num_experts,
            2 * expert_hidden_dim_per_partition,
            hidden_dim,
            dtype=base_dtype,
            device=device,
        )
        w2 = torch.randn(
            num_experts,
            hidden_dim,
            expert_hidden_dim_per_partition,
            dtype=base_dtype,
            device=device,
        )
        w1_scale = None
        w2_scale = None
        if use_fp8:
            w1, w1_scale = quantize_weights_to_fp8(
                w1,
                per_channel=per_channel_quant,
                block_shape=block_shape,
                vllm_version=self.vllm_version,
            )
            w2, w2_scale = quantize_weights_to_fp8(
                w2,
                per_channel=per_channel_quant,
                block_shape=block_shape,
                vllm_version=self.vllm_version,
            )

        get_config_dtype_str = self.load_get_config_dtype_str()
        try_get_optimal_moe_config = self.load_try_get_optimal_moe_config()
        moe_align_block_size = self.load_moe_align_block_size()
        _, _, _, _, vllm_custom_ops = _load_v0102_fused_moe_ops()

        config_dtype = get_config_dtype_str(base_dtype, use_fp8_w8a8=use_fp8)
        config = try_get_optimal_moe_config(
            w1_shape=w1.shape,
            w2_shape=w2.shape,
            top_k=top_k,
            dtype=config_dtype,
            M=num_tokens,
            block_shape=block_shape,
        )

        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            config["BLOCK_SIZE_M"],
            align_num_experts,
            expert_map=expert_map,
        )

        output_dtype = base_dtype
        intermediate_cache1 = torch.empty(
            num_tokens,
            top_k,
            w1.shape[1],
            device=device,
            dtype=output_dtype,
        )
        intermediate_cache2 = torch.empty(
            num_tokens * top_k,
            expert_hidden_dim_per_partition,
            device=device,
            dtype=output_dtype,
        )
        intermediate_cache3 = torch.empty(
            num_tokens,
            top_k,
            hidden_dim,
            device=device,
            dtype=output_dtype,
        )
        out_hidden_states = torch.empty(
            num_tokens,
            hidden_dim,
            device=device,
            dtype=output_dtype,
        )

        quantize_activations_fn = None
        if use_fp8:
            from frontier.profiling.moe.moe_vllm_kernel import (
                quantize_activations_to_fp8,
            )

            def quantize_activations_fn(
                acts: Any, per_channel: bool, blk_shape: Optional[List[int]]
            ) -> Tuple[Any, Any]:
                return quantize_activations_to_fp8(
                    acts,
                    per_channel,
                    blk_shape,
                    vllm_version=self.vllm_version,
                )

        def _step() -> None:
            _run_fused_moe_iteration(
                A=A,
                w1=w1,
                w2=w2,
                intermediate_cache1=intermediate_cache1,
                intermediate_cache2=intermediate_cache2,
                intermediate_cache3=intermediate_cache3,
                out_hidden_states=out_hidden_states,
                topk_weights=topk_weights,
                sorted_token_ids=sorted_token_ids,
                expert_ids=expert_ids,
                num_tokens_post_padded=num_tokens_post_padded,
                top_k=top_k,
                config=config,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                use_fp8=use_fp8,
                per_channel_quant=per_channel_quant,
                block_shape=block_shape,
                quantize_activations_fn=quantize_activations_fn,
                moe_sum_fn=vllm_custom_ops.moe_sum,
            )

        for _ in range(warmup_steps):
            _step()
        torch.cuda.synchronize()

        if profile_method == "record_function":
            stats = _collect_record_function_stats(
                step_fn=_step,
                active_steps=active_steps,
                output_dir=output_dir,
                operation_name="moe_grouped_gemm",
            )
        else:
            stats = _collect_cuda_event_stats(
                step_fn=_step,
                active_steps=active_steps,
            )
        block_size = config["BLOCK_SIZE_M"]
        padded = int(num_tokens_post_padded.item())
        stats[LOCAL_PADDED_ROWS_COLUMN.rsplit(".", 1)[1]] = local_block_rows(
            expert_ids, padded, block_size
        )
        stats[BLOCK_SIZE_M_COLUMN.rsplit(".", 1)[1]] = block_size
        stats[NUM_TOKENS_POST_PADDED_COLUMN.rsplit(".", 1)[1]] = padded
        stats["block_size_m_ranges"] = json.dumps(
            self.block_size_m_ranges(
                w1_shape=w1.shape,
                w2_shape=w2.shape,
                top_k=top_k,
                dtype=config_dtype,
                block_shape=block_shape,
                max_tokens=num_tokens,
            )
        )
        return stats


__all__ = [
    "Vllm0102MoERunner",
    "_invoke_kernel",
    "_run_fused_moe_iteration",
]
