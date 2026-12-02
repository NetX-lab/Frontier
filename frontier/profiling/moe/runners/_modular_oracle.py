"""Shared modular MoE oracle and MXFP4 routed-expert helpers (v0.28.0 & step-5-preview).

This module isolates modern vLLM modular routed-expert builders (`NativeRoutedExperts`,
`Mxfp4MarlinRoutedExperts`, online MXFP4 AITER state, and modular timing helpers)
strictly for ``v0.28.0`` and ``step-5-preview`` runners. ``v0.10.2`` must never
import this module.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from frontier.profiling.common.accelerator import accelerator_platform
from frontier.profiling.common.profile_method import (
    normalize_profile_method,
    validate_profile_method_platform,
)
from frontier.profiling.common.vllm_compat import vllm_config_context
from frontier.profiling.moe.routed_layer_groups import SILU_ACTIVATION
from frontier.profiling.moe.runners import MoERunner, resolve_moe_runner_spec

SUPPORTED_EXPERT_BACKENDS = {
    "fp8": frozenset({"FLASHINFER_CUTLASS", "DEEPGEMM", "TRITON"}),
    "bf16": frozenset({"TRITON"}),
}

# Reported when the Triton experts find no tuned config file for the layout.
DEFAULT_TRITON_TUNING_CONFIG = "default"

SUPPORTED_MXFP4_BACKEND = "MARLIN"

_ROUTED_EXPERTS: Dict[Tuple[Any, ...], "NativeRoutedExperts"] = {}
_MXFP4_MARLIN_EXPERTS: Dict[Tuple[Any, ...], "Mxfp4MarlinRoutedExperts"] = {}
_FUNCTIONAL_MXFP4_STATES: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


def _resolve_override(module_names: Sequence[str], attr_name: str, default_obj: Any) -> Any:
    """Honor test monkeypatches applied to compatibility facades or kernel shell."""

    for module_name in module_names:
        module = sys.modules.get(module_name)
        if module is not None:
            candidate = getattr(module, attr_name, default_obj)
            if candidate is not default_obj:
                return candidate
    return default_obj


def expert_parallel_layout(
    expert_map: Optional[Any],
    *,
    num_local_experts: int,
    global_num_experts: int,
) -> Tuple[int, int]:
    """Return ``(ep_size, ep_rank)`` for a contiguous global-to-local expert map."""

    import torch

    if expert_map is None:
        if num_local_experts != global_num_experts:
            raise ValueError(
                "an expert_map is required when local experts "
                f"({num_local_experts}) differ from global experts ({global_num_experts})"
            )
        return 1, 0
    if global_num_experts % num_local_experts != 0:
        raise ValueError(
            f"global experts ({global_num_experts}) must be a multiple of "
            f"local experts ({num_local_experts})"
        )
    owned = torch.nonzero(expert_map.cpu() >= 0).flatten()
    if owned.numel() != num_local_experts:
        raise ValueError(
            f"expert_map owns {owned.numel()} experts, expected {num_local_experts}"
        )
    start = int(owned[0])
    expected = torch.full((global_num_experts,), -1, dtype=torch.int64)
    expected[start : start + num_local_experts] = torch.arange(num_local_experts)
    if start % num_local_experts != 0 or not torch.equal(expert_map.cpu().long(), expected):
        raise ValueError("expert_map must assign one contiguous, aligned block of experts")
    return global_num_experts // num_local_experts, start // num_local_experts


def _random_weight(shape: Sequence[int], *, dtype: Any, device: Any) -> Any:
    import torch

    weight = torch.empty(tuple(shape), dtype=torch.bfloat16, device=device)
    return weight.normal_(mean=0.0, std=0.02).to(dtype)


def _block_scale(
    shape: Sequence[int], block_shape: Sequence[int], *, device: Any
) -> Any:
    import torch

    experts, rows, cols = shape
    block_n, block_k = block_shape
    grid = (experts, math.ceil(rows / block_n), math.ceil(cols / block_k))
    return torch.ones(grid, dtype=torch.float32, device=device)


@dataclass(frozen=True)
class NativeRoutedExperts:
    """A native modular MoE kernel of one EP rank plus the weights it consumes."""

    backend: str
    experts_class: str
    triton_tuning_config: Optional[str]
    kernel: Any
    w13: Any
    w2: Any
    activation: Any
    global_num_experts: int

    def prepare_source(self, hidden_states: Any) -> Tuple[Any, Any]:
        """Actual naive source quantization seam; caller times only a reached scope."""

        try:
            from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
                _quantize_and_setup_dispatch,
            )
        except ImportError as exc:
            raise ImportError(
                "vLLM naive_dp_ep _quantize_and_setup_dispatch is required for "
                "NativeRoutedExperts.prepare_source."
            ) from exc

        activation, _, scale = _quantize_and_setup_dispatch(
            hidden_states,
            self.kernel.fused_experts.quant_config,
            self.kernel.fused_experts.expects_unquantized_inputs,
        )
        return activation, scale

    def prepared_context(
        self,
        hidden_states: Any,
        scales: Any,
        *,
        topk_ids: Any = None,
        expert_map: Any = None,
        source_tensors: Any = None,
    ) -> Dict[str, Any]:
        """Inspect the native per-shape selector outside the measured expert scope."""

        experts = self.kernel.fused_experts
        selector = getattr(experts, "_select_experts_impl", None)
        selected = experts if selector is None else selector(hidden_states, self.w13, self.w2)
        quant = experts.quant_config.quant_dtype

        def tensor_layout(tensor: Any) -> Optional[Dict[str, Any]]:
            return (
                None
                if tensor is None
                else dict(
                    shape=list(tensor.shape),
                    stride=list(tensor.stride()),
                    dtype=str(tensor.dtype).removeprefix("torch."),
                    element_size=tensor.element_size(),
                )
            )

        context: Dict[str, Any] = dict(
            quant_dtype=None if quant is None else str(quant).removeprefix("torch."),
            defer_input_quant=bool(experts.expects_unquantized_inputs),
            backend=self.backend,
            experts_class=type(selected).__name__,
            activation_layout=tensor_layout(hidden_states),
            scale_layout=tensor_layout(scales),
            physical_scope="native_experts_inclusive",
        )
        if source_tensors is not None:
            context.update(
                source_activation_layout=tensor_layout(source_tensors[0]),
                source_scale_layout=tensor_layout(source_tensors[1]),
            )
        if topk_ids is not None:
            M, topk, local = topk_ids.shape[0], topk_ids.shape[1], self.w13.shape[0]
            context["workspace_shapes"] = experts.workspace_shapes(
                M,
                self.w13.shape[1],
                self.w13.shape[2],
                topk,
                self.global_num_experts,
                local,
                None,
                self.activation,
            )
            try:
                from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
                    DeepGemmExperts,
                )
                from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
                    TritonExperts,
                )
            except ImportError as exc:
                raise ImportError(
                    "vLLM DeepGemmExperts and TritonExperts are required to inspect "
                    "modular MoE padding context."
                ) from exc

            if isinstance(selected, DeepGemmExperts):
                try:
                    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
                        compute_aligned_M_and_alignment,
                    )
                    from vllm.utils.deep_gemm import (
                        get_mk_alignment_for_contiguous_layout,
                    )
                except ImportError as exc:
                    raise ImportError(
                        "vLLM DeepGEMM alignment helpers are required to inspect "
                        "DeepGemmExperts padding context."
                    ) from exc

                capacity, alignment = compute_aligned_M_and_alignment(
                    M,
                    topk,
                    local,
                    get_mk_alignment_for_contiguous_layout()[0],
                    None,
                )
                context["native_padding"] = dict(
                    scheme="deepgemm_physical_capacity",
                    alignment=alignment,
                    capacity_rows=capacity,
                    expert_tokens_meta="absent",
                )
            elif isinstance(selected, TritonExperts):
                try:
                    from vllm.model_executor.layers.fused_moe.fused_moe import (
                        _prepare_expert_assignment,
                        try_get_optimal_moe_config,
                    )
                except ImportError as exc:
                    raise ImportError(
                        "vLLM Triton MoE config helpers are required to inspect "
                        "TritonExperts padding context."
                    ) from exc

                config = try_get_optimal_moe_config(
                    self.w13.shape,
                    self.w2.shape,
                    topk,
                    selected.quant_config.config_name(hidden_states.dtype),
                    M,
                    selected.block_shape,
                )
                global_scale = (
                    selected.quant_dtype is not None
                    and selected.a2_scale is None
                    and selected.block_shape is None
                    and (not selected.per_act_token_quant or selected.quantization_emulation)
                )
                skip = expert_map is not None and selected._lora_context is None and not global_scale
                _, _, padded = _prepare_expert_assignment(
                    topk_ids,
                    config,
                    M,
                    topk,
                    local if expert_map is None else self.global_num_experts,
                    expert_map,
                    use_int8_w8a16=selected.quant_config.use_int8_w8a16,
                    use_int4_w4a16=selected.quant_config.use_int4_w4a16,
                    block_shape=selected.block_shape,
                    ignore_invalid_experts=skip,
                )
                context["native_padding"] = dict(
                    scheme="triton_expert_assignment",
                    alignment=config["BLOCK_SIZE_M"],
                    num_tokens_post_padded=int(padded.item()),
                    ignore_invalid_experts=skip,
                    config=config,
                )
            else:
                raise ValueError(
                    "Selected native expert has no admitted position padding schema"
                )
        return context

    def apply_prepared(
        self,
        hidden_states: Any,
        scales: Any,
        topk_weights: Any,
        topk_ids: Any,
        expert_map: Any,
        *,
        in_dtype: Any,
    ) -> Any:
        """Inclusive native experts plus local finalization, excluding source prepare/CC."""

        import torch

        output = torch.empty(
            (hidden_states.shape[0], self.w2.shape[1]),
            dtype=in_dtype,
            device=hidden_states.device,
        )
        fused = self.kernel.impl._fused_experts(
            in_dtype=in_dtype,
            a1q=hidden_states,
            a1q_scale=scales,
            w1=self.w13,
            w2=self.w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=self.activation,
            global_num_experts=self.global_num_experts,
            local_num_experts=self.w13.shape[0],
            expert_map=expert_map,
            apply_router_weight_on_input=False,
            expert_tokens_meta=None,
            output_alias=output,
        )
        self.kernel.prepare_finalize.finalize(
            output,
            fused,
            topk_weights,
            topk_ids,
            False,
            self.kernel.fused_experts.finalize_weight_and_reduce_impl(),
        )
        return output

    def apply(
        self,
        hidden_states: Any,
        topk_weights: Any,
        topk_ids: Any,
        expert_map: Optional[Any],
    ) -> Any:
        import torch

        output = self.kernel.apply(
            hidden_states=hidden_states,
            w1=self.w13,
            w2=self.w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=self.activation,
            global_num_experts=self.global_num_experts,
            expert_map=expert_map,
            apply_router_weight_on_input=False,
        )
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                f"FusedMoEKernel.apply returned {type(output).__name__}; the profiler "
                "times the finalized routed-expert output"
            )
        return output


def _triton_tuning_config(
    experts_cls: Any, *, w2: Any, quant_config: Any, in_dtype: Any
) -> Optional[str]:
    """Return the tuned Triton config file the experts load, or ``"default"``.

    Returns ``None`` when the selected experts never run the Triton kernel.
    """

    try:
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            TritonExperts,
        )
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            get_config_file_name,
            get_moe_configs,
        )
    except ImportError as exc:
        raise ImportError(
            "vLLM TritonExperts and tuning config helpers are required."
        ) from exc

    get_clses = getattr(experts_cls, "get_clses", None)
    classes = get_clses() if get_clses is not None else (experts_cls,)
    if not any(issubclass(cls, TritonExperts) for cls in classes):
        return None
    num_experts, _, intermediate = w2.shape
    dtype = quant_config.config_name(in_dtype)
    block_shape = quant_config.block_shape
    block_n = block_shape[0] if block_shape else 0
    block_k = block_shape[1] if block_shape else 0
    if get_moe_configs(num_experts, intermediate, dtype, block_n, block_k) is None:
        return DEFAULT_TRITON_TUNING_CONFIG
    return get_config_file_name(num_experts, intermediate, dtype, block_shape)


def _require_supported_backend(
    backend: str, quantization_mode: str, activation: Any
) -> None:
    supported = SUPPORTED_EXPERT_BACKENDS[quantization_mode]
    if backend not in supported:
        raise RuntimeError(
            f"vLLM selected the {backend} {quantization_mode} MoE backend for "
            f"activation {activation.value}; this profiler supports "
            f"{sorted(supported)} for {quantization_mode} routed experts."
        )


def _build_native_routed_experts(
    *,
    quantization_mode: str,
    activation: str,
    num_local_experts: int,
    global_num_experts: int,
    hidden_dim: int,
    intermediate_dim: int,
    top_k: int,
    block_shape: Optional[Sequence[int]],
    expert_parallel_size: int,
    expert_parallel_rank: int,
    dtype: Any,
    model_type: str,
    device: Any,
) -> NativeRoutedExperts:
    import torch

    try:
        from vllm.config import get_current_vllm_config
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig,
            FusedMoEParallelConfig,
            FusedMoEQuantConfig,
            RoutingMethodType,
        )
        from vllm.v1.worker.workspace import (
            init_workspace_manager,
            is_workspace_manager_initialized,
        )
    except ImportError as exc:
        raise ImportError(
            "vLLM modular MoE config and workspace APIs are required to build "
            "NativeRoutedExperts."
        ) from exc

    if quantization_mode not in SUPPORTED_EXPERT_BACKENDS:
        raise ValueError(
            f"Native routed experts support quantization modes "
            f"{sorted(SUPPORTED_EXPERT_BACKENDS)}, got {quantization_mode!r}"
        )
    if quantization_mode == "fp8" and block_shape is None:
        raise ValueError("FP8 routed experts require a weight block shape")

    moe_activation = MoEActivation(activation)
    model_config = SimpleNamespace(
        dtype=dtype,
        hf_config=SimpleNamespace(model_type=model_type),
        hf_text_config=SimpleNamespace(model_type=model_type),
    )
    with vllm_config_context(model_config=model_config):
        if not is_workspace_manager_initialized():
            init_workspace_manager(device)
        parallel_config = FusedMoEParallelConfig(
            tp_size=1,
            pcp_size=1,
            dp_size=1,
            ep_size=expert_parallel_size,
            tp_rank=0,
            pcp_rank=0,
            dp_rank=0,
            ep_rank=expert_parallel_rank,
            sp_size=1,
            use_ep=expert_parallel_size > 1,
            all2all_backend=get_current_vllm_config().parallel_config.all2all_backend,
            enable_eplb=False,
        )
        moe_config = FusedMoEConfig(
            num_experts=global_num_experts,
            experts_per_token=top_k,
            hidden_dim=hidden_dim,
            intermediate_size=intermediate_dim,
            num_local_experts=num_local_experts,
            num_logical_experts=global_num_experts,
            activation=moe_activation,
            device=device,
            routing_method=RoutingMethodType.Unspecified,
            moe_parallel_config=parallel_config,
            in_dtype=dtype,
        )
        w13_shape = (num_local_experts, 2 * intermediate_dim, hidden_dim)
        w2_shape = (num_local_experts, hidden_dim, intermediate_dim)

        if quantization_mode == "fp8":
            try:
                from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
                    convert_to_fp8_moe_kernel_format,
                    make_fp8_moe_kernel,
                    make_fp8_moe_quant_config,
                    select_fp8_moe_backend,
                )
                from vllm.model_executor.layers.quantization.utils.quant_utils import (
                    GroupShape,
                    create_fp8_quant_key,
                    kFp8Dynamic128Sym,
                )
            except ImportError as exc:
                raise ImportError(
                    "vLLM FP8 MoE oracle helpers are required for block-FP8 "
                    "routed experts."
                ) from exc

            backend, experts_cls = select_fp8_moe_backend(
                config=moe_config,
                weight_key=create_fp8_quant_key(
                    static=True, group_shape=GroupShape(*block_shape)
                ),
                activation_key=kFp8Dynamic128Sym,
                allow_vllm_cutlass=False,
            )
            _require_supported_backend(backend.value, quantization_mode, moe_activation)
            layer = SimpleNamespace(
                moe_config=moe_config,
                weight_block_size=list(block_shape),
                activation=moe_activation,
            )
            w13, w2, w13_scale, w2_scale = convert_to_fp8_moe_kernel_format(
                fp8_backend=backend,
                layer=layer,
                w13=_random_weight(w13_shape, dtype=torch.float8_e4m3fn, device=device),
                w2=_random_weight(w2_shape, dtype=torch.float8_e4m3fn, device=device),
                w13_scale=_block_scale(w13_shape, block_shape, device=device),
                w2_scale=_block_scale(w2_shape, block_shape, device=device),
                w13_input_scale=None,
                w2_input_scale=None,
            )
            quant_config = make_fp8_moe_quant_config(
                fp8_backend=backend,
                w1_scale=w13_scale,
                w2_scale=w2_scale,
                a1_scale=None,
                a2_scale=None,
                block_shape=list(block_shape),
            )
            kernel = make_fp8_moe_kernel(
                moe_quant_config=quant_config,
                moe_config=moe_config,
                experts_cls=experts_cls,
                fp8_backend=backend,
            )
        else:
            try:
                from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
                    convert_to_unquantized_kernel_format,
                    make_unquantized_moe_kernel,
                    select_unquantized_moe_backend,
                )
            except ImportError as exc:
                raise ImportError(
                    "vLLM unquantized MoE oracle helpers are required for "
                    "BF16 routed experts."
                ) from exc

            backend, experts_cls = select_unquantized_moe_backend(moe_config)
            _require_supported_backend(backend.value, quantization_mode, moe_activation)
            w13, w2 = convert_to_unquantized_kernel_format(
                unquantized_backend=backend,
                moe_config=moe_config,
                w13_weight=_random_weight(w13_shape, dtype=dtype, device=device),
                w2_weight=_random_weight(w2_shape, dtype=dtype, device=device),
            )
            quant_config = FusedMoEQuantConfig.make()
            kernel = make_unquantized_moe_kernel(
                quant_config=quant_config,
                moe_config=moe_config,
                backend=backend,
                experts_cls=experts_cls,
            )
        triton_tuning_config = _triton_tuning_config(
            experts_cls, w2=w2, quant_config=quant_config, in_dtype=dtype
        )
    return NativeRoutedExperts(
        backend=backend.value,
        experts_class=experts_cls.__name__,
        triton_tuning_config=triton_tuning_config,
        kernel=kernel,
        w13=w13,
        w2=w2,
        activation=moe_activation,
        global_num_experts=global_num_experts,
    )


def get_native_routed_experts(**kwargs: Any) -> NativeRoutedExperts:
    """Build the experts once per layout; a new layout frees the previous one."""

    override = _resolve_override(
        ("frontier.profiling.moe.fp8_block_experts",),
        "get_native_routed_experts",
        get_native_routed_experts,
    )
    if override is not get_native_routed_experts:
        return override(**kwargs)

    import torch

    if kwargs["block_shape"] is not None:
        kwargs["block_shape"] = tuple(kwargs["block_shape"])
    device = torch.device("cuda", torch.cuda.current_device())
    key = (device, *sorted(kwargs.items()))
    cached = _ROUTED_EXPERTS.get(key)
    if cached is not None:
        return cached
    if _ROUTED_EXPERTS:
        _ROUTED_EXPERTS.clear()
        torch.cuda.empty_cache()
    builder = _resolve_override(
        ("frontier.profiling.moe.fp8_block_experts",),
        "_build_native_routed_experts",
        _build_native_routed_experts,
    )
    experts = builder(device=device, **kwargs)
    _ROUTED_EXPERTS[key] = experts
    return experts


def _unit_e8m0_scale(shape: Tuple[int, ...], *, device: Any) -> Any:
    """Scales of 2**0 in E8M0, stored as the uint8 bytes a checkpoint holds."""

    import torch

    scale = torch.ones(shape, dtype=torch.float32, device=device)
    return scale.to(torch.float8_e8m0fnu).view(torch.uint8)


@dataclass(frozen=True)
class Mxfp4MarlinRoutedExperts:
    """vLLM experts of one EP rank plus the weights their ``apply`` consumes."""

    backend: str
    experts: Any
    w13: Any
    w2: Any
    activation: Any
    global_num_experts: int
    expert_map: Optional[Any]

    def workspaces(self, hidden_states: Any, topk_ids: Any) -> Tuple[Any, Any]:
        """Return ``(workspace13, workspace2)`` laid out as vLLM's kernel does."""

        import torch

        try:
            from vllm.model_executor.layers.fused_moe.utils import _resize_cache
        except ImportError as exc:
            raise ImportError(
                "vLLM fused_moe.utils._resize_cache is required for MXFP4 workspaces."
            ) from exc

        _, num_tokens, intermediate_dim, hidden_dim, top_k = (
            self.experts.moe_problem_size(hidden_states, self.w13, self.w2, topk_ids)
        )
        workspace13_shape, workspace2_shape, output_shape = (
            self.experts.workspace_shapes(
                num_tokens,
                intermediate_dim,
                hidden_dim,
                top_k,
                self.global_num_experts,
                self.w13.size(0),
                None,
                self.activation,
            )
        )
        dtype = self.experts.workspace_dtype(hidden_states.dtype)
        shared = torch.empty(
            (max(math.prod(workspace13_shape), math.prod(output_shape)),),
            dtype=dtype,
            device=hidden_states.device,
        )
        workspace2 = torch.empty(
            workspace2_shape, dtype=dtype, device=hidden_states.device
        )
        return _resize_cache(shared, workspace13_shape), workspace2

    def apply(
        self,
        output: Any,
        hidden_states: Any,
        topk_weights: Any,
        topk_ids: Any,
        workspace13: Any,
        workspace2: Any,
    ) -> None:
        self.experts.apply(
            output,
            hidden_states,
            self.w13,
            self.w2,
            topk_weights,
            topk_ids,
            activation=self.activation,
            global_num_experts=self.global_num_experts,
            expert_map=self.expert_map,
            a1q_scale=None,
            a2_scale=None,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )


def _build_mxfp4_marlin_routed_experts(
    *,
    num_local_experts: int,
    global_num_experts: int,
    hidden_dim: int,
    intermediate_dim: int,
    top_k: int,
    swiglu_limit: Optional[float],
    expert_parallel_size: int,
    expert_parallel_rank: int,
    expert_map: Optional[Any],
    dtype: Any,
    model_type: str,
    device: Any,
) -> Mxfp4MarlinRoutedExperts:
    import torch

    try:
        from vllm.config import get_current_vllm_config
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig,
            FusedMoEParallelConfig,
            RoutingMethodType,
        )
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
            convert_weight_to_mxfp4_moe_kernel_format,
            make_mxfp4_moe_quant_config,
            select_deepseek_v4_mxfp4_moe_backend,
        )
    except ImportError as exc:
        raise ImportError(
            "vLLM MXFP4 MoE oracle and config APIs are required to build "
            "Mxfp4MarlinRoutedExperts."
        ) from exc

    from frontier.profiling.moe.moe_vllm_kernel import plan_mxfp4_weight_layout

    layout = plan_mxfp4_weight_layout(
        num_experts=num_local_experts,
        hidden_dim=hidden_dim,
        expert_hidden_dim=intermediate_dim,
        use_gated=True,
    )
    model_config = SimpleNamespace(
        dtype=dtype,
        hf_config=SimpleNamespace(model_type=model_type),
        hf_text_config=SimpleNamespace(model_type=model_type),
    )
    with vllm_config_context(model_config=model_config):
        parallel_config = FusedMoEParallelConfig(
            tp_size=1,
            pcp_size=1,
            dp_size=1,
            ep_size=expert_parallel_size,
            tp_rank=0,
            pcp_rank=0,
            dp_rank=0,
            ep_rank=expert_parallel_rank,
            sp_size=1,
            use_ep=expert_parallel_size > 1,
            all2all_backend=get_current_vllm_config().parallel_config.all2all_backend,
            enable_eplb=False,
        )
        moe_config = FusedMoEConfig(
            num_experts=global_num_experts,
            experts_per_token=top_k,
            hidden_dim=hidden_dim,
            intermediate_size=intermediate_dim,
            num_local_experts=num_local_experts,
            num_logical_experts=global_num_experts,
            activation=MoEActivation.SILU,
            device=device,
            routing_method=RoutingMethodType.Unspecified,
            moe_parallel_config=parallel_config,
            in_dtype=dtype,
            swiglu_limit=swiglu_limit,
        )
        backend, experts_cls = select_deepseek_v4_mxfp4_moe_backend(moe_config)
        if backend.value != SUPPORTED_MXFP4_BACKEND:
            raise RuntimeError(
                f"vLLM selected the {backend.value} MXFP4 MoE backend for EP="
                f"{expert_parallel_size}; this profiler supports only "
                f"{SUPPORTED_MXFP4_BACKEND}, which vLLM selects on Hopper for "
                "checkpoint-MXFP4 experts."
            )

        def packed_fp4(shape: Tuple[int, ...]) -> Any:
            return torch.randint(0, 256, shape, dtype=torch.uint8, device=device)

        w13, w2, w13_scale, w2_scale, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=backend,
            layer=SimpleNamespace(params_dtype=dtype),
            w13_weight=packed_fp4(layout["w13_shape"]),
            w2_weight=packed_fp4(layout["w2_shape"]),
            w13_weight_scale=_unit_e8m0_scale(layout["w13_scale_shape"], device=device),
            w2_weight_scale=_unit_e8m0_scale(layout["w2_scale_shape"], device=device),
            activation=MoEActivation.SILU,
        )
        quant_config = make_mxfp4_moe_quant_config(
            mxfp4_backend=backend,
            w1_scale=w13_scale,
            w2_scale=w2_scale,
            swiglu_limit=swiglu_limit,
        )
        experts = experts_cls(moe_config=moe_config, quant_config=quant_config)
    return Mxfp4MarlinRoutedExperts(
        backend=backend.value,
        experts=experts,
        w13=w13,
        w2=w2,
        activation=MoEActivation.SILU,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
    )


def get_mxfp4_marlin_routed_experts(**kwargs: Any) -> Mxfp4MarlinRoutedExperts:
    """Build the experts once per layout; a new layout frees the previous one."""

    override = _resolve_override(
        ("frontier.profiling.moe.mxfp4_marlin_experts",),
        "get_mxfp4_marlin_routed_experts",
        get_mxfp4_marlin_routed_experts,
    )
    if override is not get_mxfp4_marlin_routed_experts:
        return override(**kwargs)

    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    key = (device, *sorted((k, v) for k, v in kwargs.items() if k != "expert_map"))
    cached = _MXFP4_MARLIN_EXPERTS.get(key)
    if cached is not None:
        return cached
    if _MXFP4_MARLIN_EXPERTS:
        _MXFP4_MARLIN_EXPERTS.clear()
        torch.cuda.empty_cache()
    builder = _resolve_override(
        ("frontier.profiling.moe.mxfp4_marlin_experts",),
        "_build_mxfp4_marlin_routed_experts",
        _build_mxfp4_marlin_routed_experts,
    )
    experts = builder(device=device, **kwargs)
    _MXFP4_MARLIN_EXPERTS[key] = experts
    return experts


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


def validate_mxfp4_runtime(
    *,
    model_type: Optional[str],
    mxfp4_weight_source: Optional[str] = "online",
    vllm_version: Optional[str] = None,
) -> None:
    """Admit only the model/platform/version each MXFP4 weight source implements."""

    import torch
    from frontier.model_architectures import MODEL_ARCHITECTURE_REGISTRY

    if mxfp4_weight_source == "checkpoint":
        if accelerator_platform(torch) != "cuda":
            raise ValueError("Checkpoint-MXFP4/MARLIN profiling requires CUDA")
        spec = resolve_moe_runner_spec(vllm_version)
        if not spec.supports_mxfp4:
            raise NotImplementedError(
                "MXFP4 profiling requires current vLLM's modular fused MoE API."
            )
        return
    if not MODEL_ARCHITECTURE_REGISTRY.supports_mxfp4_moe(model_type):
        raise ValueError("MXFP4 profiling requires model_type='qwen3_5_moe_text'")
    if accelerator_platform(torch) != "rocm":
        raise ValueError("MXFP4/AITER profiling requires ROCm")
    spec = resolve_moe_runner_spec(vllm_version)
    if not spec.supports_mxfp4:
        raise NotImplementedError(
            "MXFP4 profiling requires current vLLM's modular fused MoE API."
        )


def _get_functional_mxfp4_state(
    *,
    num_experts: int,
    hidden_dim: int,
    expert_hidden_dim: int,
    top_k: int,
    dtype: Any,
    model_type: str,
) -> Dict[str, Any]:
    """Build and cache current-vLLM's online MXFP4 AITER expert kernel."""

    import torch
    from frontier.profiling.moe.moe_vllm_kernel import plan_mxfp4_weight_layout

    cache_key = (
        torch.cuda.current_device(),
        num_experts,
        hidden_dim,
        expert_hidden_dim,
        top_k,
        dtype,
        model_type,
    )
    cached = _FUNCTIONAL_MXFP4_STATES.get(cache_key)
    if cached is not None:
        return cached

    if _FUNCTIONAL_MXFP4_STATES:
        _FUNCTIONAL_MXFP4_STATES.clear()
        torch.cuda.empty_cache()

    try:
        from vllm.config.quantization import QuantizationConfigArgs
        from vllm.model_executor.layers.fused_moe import FusedMoEFactory
        from vllm.model_executor.layers.quantization.online.base import (
            OnlineQuantizationConfig,
        )
        from vllm.v1.worker.workspace import (
            init_workspace_manager,
            is_workspace_manager_initialized,
        )
    except ImportError as exc:
        raise ImportError(
            "vLLM online MXFP4 quantization and FusedMoEFactory APIs are required."
        ) from exc

    quantization_args = QuantizationConfigArgs(moe="mxfp4")
    standalone_model_config = SimpleNamespace(
        dtype=dtype,
        hf_config=SimpleNamespace(model_type=model_type),
        quantization_config=quantization_args,
    )
    with vllm_config_context(model_config=standalone_model_config):
        if not is_workspace_manager_initialized():
            init_workspace_manager(torch.device("cuda"))
        quantization_config = OnlineQuantizationConfig(quantization_args)
        runner = FusedMoEFactory(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_dim,
            intermediate_size=expert_hidden_dim,
            params_dtype=dtype,
            quant_config=quantization_config,
            tp_size=1,
            dp_size=1,
            pcp_size=1,
            prefix=(
                f"frontier_mxfp4_e{num_experts}_h{hidden_dim}_"
                f"i{expert_hidden_dim}_k{top_k}"
            ),
        )
        layer = runner.routed_experts
        layer.w13_weight = torch.nn.Parameter(
            torch.empty(
                layer.w13_weight.shape,
                device="cuda",
                dtype=dtype,
            ).normal_(mean=0.0, std=0.02),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.empty(
                layer.w2_weight.shape,
                device="cuda",
                dtype=dtype,
            ).normal_(mean=0.0, std=0.02),
            requires_grad=False,
        )
        quant_method = layer.quant_method
        quant_method.process_weights_after_loading(layer)

    backend = str(getattr(quant_method, "mxfp4_backend", "unknown"))
    if not backend.rsplit(".", 1)[-1].startswith("AITER"):
        raise RuntimeError(
            "MXFP4 profiling on ROCm did not select an AITER backend. Set "
            "VLLM_ROCM_USE_AITER=1 and VLLM_ROCM_USE_AITER_MOE=1 before "
            f"starting Frontier. Selected backend: {backend}."
        )

    layout = plan_mxfp4_weight_layout(
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        expert_hidden_dim=expert_hidden_dim,
        use_gated=True,
        group_size=32,
    )
    validate_mxfp4_materialized_layout(layer, layout)
    state = {
        "backend": backend,
        "layer": layer,
        "quant_method": quant_method,
        "layout": layout,
    }
    _FUNCTIONAL_MXFP4_STATES[cache_key] = state
    return state


def block_size_m_ranges_modular(
    *,
    w1_shape: Tuple[int, ...],
    w2_shape: Tuple[int, ...],
    top_k: int,
    dtype: Optional[str],
    block_shape: Optional[List[int]],
    max_tokens: int,
    try_get_optimal_moe_config_fn: Optional[Any] = None,
) -> List[List[int]]:
    """``[first_num_tokens, last_num_tokens, block_size_m]`` ranges for modular MoE."""

    if try_get_optimal_moe_config_fn is None:
        try:
            from vllm.model_executor.layers.fused_moe.fused_moe import (
                try_get_optimal_moe_config as try_get_optimal_moe_config_fn,
            )
        except ImportError as exc:
            raise ImportError(
                "vLLM try_get_optimal_moe_config is required for block_size_m_ranges."
            ) from exc

    ranges: List[List[int]] = []
    for num_tokens in range(1, max_tokens + 1):
        block_size_m = try_get_optimal_moe_config_fn(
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


def profile_fused_moe_modular(
    *,
    runner: "ModularMoERunnerBase",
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
    """Execute modular BF16, block-FP8, or MXFP4 MoE expert timing."""

    import torch
    from frontier.profiling.moe.moe_impl import get_routing_id_dtype
    from frontier.profiling.moe.moe_vllm_kernel import (
        _collect_cuda_event_stats,
        _collect_record_function_stats,
        _validate_block_shape,
        plan_mxfp4_weight_layout,
        validate_moe_quantization_mode,
        validate_mxfp4_quantization,
    )

    if dtype is None:
        dtype = torch.float16

    quantization_mode = validate_moe_quantization_mode(
        use_fp8=use_fp8,
        use_mxfp4=use_mxfp4,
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

    validate_mxfp4_quantization(
        use_mxfp4=use_mxfp4,
        mxfp4_weight_source=mxfp4_weight_source,
    )
    if use_mxfp4:
        validate_mxfp4_runtime(
            model_type=model_type,
            mxfp4_weight_source=mxfp4_weight_source,
            vllm_version=runner.vllm_version,
        )
    native_experts = not use_mxfp4
    if activation != SILU_ACTIVATION and not native_experts:
        raise NotImplementedError(
            f"MoE activation {activation!r} needs current vLLM's native BF16 or "
            "block-FP8 experts; the vLLM 0.10.x and MXFP4 paths run SiLU only."
        )
    if activation != SILU_ACTIVATION and not runner.spec.supports_swiglustep:
        raise NotImplementedError(
            f"MoE activation {activation!r} is unsupported for "
            f"vllm_version={runner.vllm_version!r}."
        )
    shards_by_expert_parallelism = (
        native_experts and use_fp8
    ) or mxfp4_weight_source == "checkpoint"
    if shards_by_expert_parallelism and tensor_parallel_size != 1:
        raise ValueError(
            "Block-FP8 and checkpoint-MXFP4 expert profiling with current vLLM "
            "shards experts by expert parallelism only; got "
            f"tensor_parallel_size={tensor_parallel_size}."
        )
    if native_experts and use_fp8:
        if per_channel_quant or block_shape is None:
            raise NotImplementedError(
                "FP8 profiling with current vLLM supports block-scaled weights "
                "only; per-tensor and per-channel FP8 experts have no adapter."
            )
        _validate_block_shape(block_shape)

    align_num_experts = (
        int(global_num_experts) if global_num_experts is not None else int(num_experts)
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
    if use_mxfp4:
        if swiglu_limit is not None and mxfp4_weight_source != "checkpoint":
            raise ValueError(
                "swiglu_limit is only wired for checkpoint-MXFP4 experts; "
                "the online MXFP4 adapter does not carry a clamp limit."
            )
        plan_mxfp4_weight_layout(
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            expert_hidden_dim=expert_hidden_dim_per_partition,
            use_gated=True,
        )

    base_dtype = torch.bfloat16 if quantization_mode in {"fp8", "mxfp4"} else dtype
    A = torch.randn(num_tokens, hidden_dim, dtype=base_dtype, device=device)

    functional_topk_weights = topk_weights.to(
        device=device,
        dtype=torch.float32,
    ).contiguous()
    functional_topk_ids = topk_ids.to(
        device=device,
        dtype=get_routing_id_dtype(routing_runtime_path),
    ).contiguous()

    if mxfp4_weight_source == "checkpoint":
        ep_size, ep_rank = expert_parallel_layout(
            expert_map,
            num_local_experts=num_experts,
            global_num_experts=align_num_experts,
        )
        routed_experts = get_mxfp4_marlin_routed_experts(
            num_local_experts=num_experts,
            global_num_experts=align_num_experts,
            hidden_dim=hidden_dim,
            intermediate_dim=expert_hidden_dim_per_partition,
            top_k=top_k,
            swiglu_limit=swiglu_limit,
            expert_parallel_size=ep_size,
            expert_parallel_rank=ep_rank,
            expert_map=expert_map,
            dtype=base_dtype,
            model_type=model_type,
        )
        routed_output = torch.empty_like(A)
        workspace13, workspace2 = routed_experts.workspaces(A, functional_topk_ids)

        def _step() -> None:
            routed_experts.apply(
                routed_output,
                A,
                functional_topk_weights,
                functional_topk_ids,
                workspace13,
                workspace2,
            )

        kernel_identity: Dict[str, Any] = {"native_backend": routed_experts.backend}
    elif use_mxfp4:
        mxfp4_state = _get_functional_mxfp4_state(
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            expert_hidden_dim=expert_hidden_dim_per_partition,
            top_k=top_k,
            dtype=base_dtype,
            model_type=model_type,
        )
        mxfp4_layer = mxfp4_state["layer"]
        mxfp4_method = mxfp4_state["quant_method"]

        def _step() -> None:
            mxfp4_method.moe_kernel.apply(
                A,
                mxfp4_layer.w13_weight,
                mxfp4_layer.w2_weight,
                functional_topk_weights,
                functional_topk_ids,
                activation=mxfp4_layer.activation,
                global_num_experts=align_num_experts,
                expert_map=expert_map,
                apply_router_weight_on_input=False,
                shared_experts=None,
                shared_experts_input=None,
            )

        kernel_identity = {"native_backend": mxfp4_state["backend"]}
    else:
        ep_size, ep_rank = expert_parallel_layout(
            expert_map,
            num_local_experts=num_experts,
            global_num_experts=align_num_experts,
        )
        routed_experts = runner.get_native_routed_experts(
            quantization_mode=quantization_mode,
            activation=activation,
            num_local_experts=num_experts,
            global_num_experts=align_num_experts,
            hidden_dim=hidden_dim,
            intermediate_dim=expert_hidden_dim_per_partition,
            top_k=top_k,
            block_shape=block_shape,
            expert_parallel_size=ep_size,
            expert_parallel_rank=ep_rank,
            dtype=base_dtype,
            model_type=model_type,
        )

        def _step() -> None:
            routed_experts.apply(
                A,
                functional_topk_weights,
                functional_topk_ids,
                expert_map,
            )

        kernel_identity = {
            "native_backend": routed_experts.backend,
            "native_experts_class": routed_experts.experts_class,
        }
        if routed_experts.triton_tuning_config is not None:
            kernel_identity["triton_tuning_config"] = (
                routed_experts.triton_tuning_config
            )

    with vllm_config_context():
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
    stats.update(kernel_identity)
    return stats


class ModularMoERunnerBase(MoERunner):
    """Shared modular runner implementation for v0.28.0 and step-5-preview."""

    def load_replicated_linear(self) -> Any:
        try:
            from vllm.model_executor.layers.linear import ReplicatedLinear
        except ImportError as exc:
            raise ImportError(
                "vllm.model_executor.layers.linear.ReplicatedLinear is required "
                f"for vllm_version={self.vllm_version!r}."
            ) from exc
        return ReplicatedLinear

    def load_fused_topk(self) -> Any:
        try:
            from vllm.model_executor.layers.fused_moe import fused_topk
        except ImportError as exc:
            raise ImportError(
                "vllm.model_executor.layers.fused_moe.fused_topk is required "
                f"for vllm_version={self.vllm_version!r}."
            ) from exc
        return fused_topk

    def load_gate_linear(self) -> Any:
        try:
            from vllm.model_executor.layers.fused_moe import GateLinear
        except ImportError as exc:
            raise ImportError(
                "vllm.model_executor.layers.fused_moe.GateLinear is required "
                f"for vllm_version={self.vllm_version!r}."
            ) from exc
        return GateLinear

    def load_grouped_topk(self) -> Any:
        try:
            from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
                grouped_topk,
            )
        except ImportError as exc:
            raise ImportError(
                "vllm.model_executor.layers.fused_moe.router.grouped_topk_router."
                f"grouped_topk is required for vllm_version={self.vllm_version!r}."
            ) from exc
        return grouped_topk

    def load_moe_align_block_size(self) -> Any:
        try:
            from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
                moe_align_block_size,
            )
        except ImportError as exc:
            raise ImportError(
                "vllm.model_executor.layers.fused_moe.moe_align_block_size."
                f"moe_align_block_size is required for vllm_version={self.vllm_version!r}."
            ) from exc
        return moe_align_block_size

    def load_get_config_dtype_str(self) -> Any:
        try:
            from vllm.model_executor.layers.fused_moe.config import (
                _get_config_dtype_str,
            )
        except ImportError as exc:
            raise ImportError(
                "vllm.model_executor.layers.fused_moe.config._get_config_dtype_str "
                f"is required for vllm_version={self.vllm_version!r}."
            ) from exc
        return _get_config_dtype_str

    def load_try_get_optimal_moe_config(self) -> Any:
        try:
            from vllm.model_executor.layers.fused_moe.fused_moe import (
                try_get_optimal_moe_config,
            )
        except ImportError as exc:
            raise ImportError(
                "vllm.model_executor.layers.fused_moe.fused_moe."
                f"try_get_optimal_moe_config is required for vllm_version={self.vllm_version!r}."
            ) from exc
        return try_get_optimal_moe_config

    def load_moe_kernel_quantize_input(self) -> Any:
        try:
            from vllm.model_executor.layers.fused_moe.utils import (
                moe_kernel_quantize_input,
            )
        except ImportError as exc:
            raise ImportError(
                "vllm.model_executor.layers.fused_moe.utils."
                f"moe_kernel_quantize_input is required for vllm_version={self.vllm_version!r}."
            ) from exc
        return moe_kernel_quantize_input

    def load_per_block_cast_to_fp8(self) -> Any:
        try:
            from vllm.utils.deep_gemm import per_block_cast_to_fp8
        except ImportError as exc:
            raise ImportError(
                "vllm.utils.deep_gemm.per_block_cast_to_fp8 is required for "
                f"vllm_version={self.vllm_version!r}."
            ) from exc
        return per_block_cast_to_fp8

    def get_native_routed_experts(self, **kwargs: Any) -> NativeRoutedExperts:
        activation = kwargs.get("activation", SILU_ACTIVATION)
        if activation != SILU_ACTIVATION and not self.spec.supports_swiglustep:
            raise NotImplementedError(
                f"MoE activation {activation!r} is unsupported for "
                f"vllm_version={self.vllm_version!r}."
            )
        return get_native_routed_experts(**kwargs)

    def get_mxfp4_marlin_routed_experts(
        self, **kwargs: Any
    ) -> Mxfp4MarlinRoutedExperts:
        return get_mxfp4_marlin_routed_experts(**kwargs)

    def validate_mxfp4_runtime(
        self, *, model_type: Optional[str], mxfp4_weight_source: Optional[str] = "online"
    ) -> None:
        validate_mxfp4_runtime(
            model_type=model_type,
            mxfp4_weight_source=mxfp4_weight_source,
            vllm_version=self.vllm_version,
        )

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
        return block_size_m_ranges_modular(
            w1_shape=w1_shape,
            w2_shape=w2_shape,
            top_k=top_k,
            dtype=dtype,
            block_shape=block_shape,
            max_tokens=max_tokens,
            try_get_optimal_moe_config_fn=self.load_try_get_optimal_moe_config(),
        )

    def profile_fused_moe_kernel(self, **kwargs: Any) -> Dict[str, Any]:
        return profile_fused_moe_modular(runner=self, **kwargs)


__all__ = [
    "DEFAULT_TRITON_TUNING_CONFIG",
    "ModularMoERunnerBase",
    "Mxfp4MarlinRoutedExperts",
    "NativeRoutedExperts",
    "SUPPORTED_EXPERT_BACKENDS",
    "SUPPORTED_MXFP4_BACKEND",
    "_FUNCTIONAL_MXFP4_STATES",
    "_MXFP4_MARLIN_EXPERTS",
    "_ROUTED_EXPERTS",
    "_build_mxfp4_marlin_routed_experts",
    "_build_native_routed_experts",
    "_get_functional_mxfp4_state",
    "_require_supported_backend",
    "_triton_tuning_config",
    "_unit_e8m0_scale",
    "block_size_m_ranges_modular",
    "expert_parallel_layout",
    "get_mxfp4_marlin_routed_experts",
    "get_native_routed_experts",
    "profile_fused_moe_modular",
    "validate_mxfp4_materialized_layout",
    "validate_mxfp4_runtime",
]
