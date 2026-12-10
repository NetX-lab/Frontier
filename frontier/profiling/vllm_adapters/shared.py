"""Shared base contract and ContextVar binding for per-version vLLM adapters.

This module intentionally avoids top-level GPU/framework imports (``torch``,
``vllm``, ``flashinfer``, ``ray``) so pure-CPU control paths and dry-runs work
in minimal environments.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import importlib
import threading
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional, Sequence

from frontier.config.vllm_versions import resolve_vllm_version

_DISTRIBUTED_INIT_LOCK = threading.Lock()
_ACTIVE_VLLM_OP_ADAPTER: ContextVar[Optional["VllmOpAdapter"]] = ContextVar(
    "frontier_active_vllm_op_adapter",
    default=None,
)
VLLM_ADAPTER_REGISTRY: dict[str, "VllmOpAdapter"] = {}


def _build_rope_parameters(
    *,
    head_size: int,
    rotary_dim: int,
    base: float,
    rope_scaling: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Build vLLM >= v0.28.0 ``rope_parameters`` from Frontier's flat RoPE args."""
    rope_parameters: dict[str, Any] = dict(rope_scaling or {})
    rope_parameters.setdefault("rope_type", "default")
    rope_parameters["rope_theta"] = base
    if rotary_dim != head_size:
        rope_parameters["rope_dim"] = rotary_dim
    return rope_parameters


def call_vllm_get_rope_with_parameters(
    adapter: "VllmOpAdapter",
    *,
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    is_neox_style: bool,
    rope_scaling: Optional[dict[str, Any]],
    dtype: Any,
) -> Any:
    """Call modern vLLM ``get_rope`` passing ``rope_parameters`` directly."""
    try:
        from vllm.model_executor.layers.rotary_embedding import (
            get_rope as vllm_get_rope,
        )
    except ImportError as exc:
        if getattr(exc, "name", None) in {
            "vllm",
            "vllm.model_executor",
            "vllm.model_executor.layers",
            "vllm.model_executor.layers.rotary_embedding",
        }:
            raise ImportError(
                "vLLM rotary embedding factory "
                "'vllm.model_executor.layers.rotary_embedding.get_rope' is required "
                "for RoPE profiling; pure-PyTorch RoPE fallback is disabled."
            ) from exc
        raise

    if not callable(vllm_get_rope):
        raise RuntimeError(
            "vLLM rotary embedding factory 'get_rope' is not callable."
        )

    rope_parameters = _build_rope_parameters(
        head_size=head_size,
        rotary_dim=rotary_dim,
        base=base,
        rope_scaling=rope_scaling,
    )

    def create_rope() -> Any:
        return vllm_get_rope(
            head_size=head_size,
            max_position=max_position,
            is_neox_style=is_neox_style,
            rope_parameters=rope_parameters,
            dtype=dtype,
        )

    if getattr(vllm_get_rope, "__module__", "").startswith("vllm."):
        with adapter.vllm_config_context():
            return create_rope()
    return create_rope()


@contextmanager
def enter_vllm_config_context(*, model_config: Any = None) -> Iterator[None]:
    """Enter ``vllm.config.set_current_vllm_config`` only when none is active."""
    try:
        from vllm.config import (
            VllmConfig,
            get_current_vllm_config_or_none,
            set_current_vllm_config,
        )
    except ImportError as exc:
        raise ImportError(
            "vLLM config utilities (vllm.config.VllmConfig, "
            "get_current_vllm_config_or_none, set_current_vllm_config) are "
            "required for vllm_config_context()."
        ) from exc

    if (
        VllmConfig is None
        or not callable(get_current_vllm_config_or_none)
        or not callable(set_current_vllm_config)
    ):
        raise ImportError(
            "vllm.config is missing required symbols (VllmConfig, "
            "get_current_vllm_config_or_none, set_current_vllm_config)."
        )

    if get_current_vllm_config_or_none() is not None:
        yield
        return

    standalone_config = VllmConfig()
    if model_config is not None:
        standalone_config.model_config = model_config
    with set_current_vllm_config(standalone_config):
        yield


def ensure_single_rank_parallel_state_with_port(
    get_open_port_fn: Callable[[], int],
) -> None:
    """Initialize single-rank vLLM distributed/model-parallel state idempotently."""
    torch = importlib.import_module("torch")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.platforms import current_platform

    open_port = get_open_port_fn()

    with _DISTRIBUTED_INIT_LOCK:
        with set_current_vllm_config(VllmConfig()):
            if not torch.distributed.is_initialized():
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    distributed_init_method=f"tcp://127.0.0.1:{open_port}",
                    local_rank=(
                        torch.cuda.current_device()
                        if current_platform.is_cuda_alike()
                        else 0
                    ),
                    backend=current_platform.dist_backend,
                )
            ensure_model_parallel_initialized(1, 1)


def resolve_checkpoint_quantization_strict(quant_config: Any) -> Any:
    """Resolve checkpoint quantization explicitly without silent probing."""
    from vllm.config.model import ModelConfig as VllmModelConfig
    from vllm.model_executor.layers.quantization import get_quantization_config

    if hasattr(quant_config, "quantization_config"):
        hf_config = quant_config
        checkpoint = hf_config.quantization_config
    else:
        checkpoint = quant_config
        hf_config = SimpleNamespace(quantization_config=checkpoint)

    state = SimpleNamespace(
        quantization=None,
        hf_config=hf_config,
        allow_deprecated_quantization=False,
        model_arch_config=SimpleNamespace(quantization_config=checkpoint),
    )
    VllmModelConfig._verify_quantization(state)
    return (
        state.quantization,
        get_quantization_config(state.quantization).from_config(checkpoint),
    )


def build_fp8_linear_method_kernels_via_adapter(
    adapter: "VllmOpAdapter",
    model: Any,
    *,
    model_config: Any,
    layers: Optional[Sequence[Any]] = None,
) -> None:
    """Materialize ``Fp8LinearMethodKernel`` bindings on block-FP8 linear layers."""
    fp8_mod = importlib.import_module(
        "frontier.profiling.common.parallel_utils.fp8_block_linear"
    )
    kernel_cls = getattr(fp8_mod, "Fp8LinearMethodKernel", None)
    if kernel_cls is None:
        raise RuntimeError(
            "Fp8LinearMethodKernel is unavailable for non-legacy block-FP8 linear profiling."
        )

    if layers is None:
        tp_mod = importlib.import_module(
            "frontier.profiling.common.parallel_utils.tensor_parallel_layers"
        )
        tp_types = (
            getattr(tp_mod, "ReplicatedLinear"),
            getattr(tp_mod, "ColumnParallelLinear"),
            getattr(tp_mod, "RowParallelLinear"),
        )
        replicated_cls = tp_types[0]
        from frontier.config import PrecisionType

        target_layers = [
            module
            for module in model.modules()
            if isinstance(module, tp_types)
            and module._fp8_block_size_list is not None
            and module._get_precision() == PrecisionType.FP8
        ]
    else:
        tp_mod = importlib.import_module(
            "frontier.profiling.common.parallel_utils.tensor_parallel_layers"
        )
        replicated_cls = getattr(tp_mod, "ReplicatedLinear")
        target_layers = list(layers)

    if not target_layers:
        return

    adapter.ensure_vllm_single_rank_parallel_state()
    from frontier.profiling.common.fp8_quantization import checkpoint_hf_config

    hf_config = checkpoint_hf_config(model_config)
    with adapter.vllm_config_context(model_config=hf_config):
        _, quant_config = adapter.resolve_checkpoint_quantization(
            hf_config.hf_config
        )
        for layer in target_layers:
            layer._fp8_linear_method_kernel = kernel_cls(
                weight=layer.weight.data,
                quant_config=quant_config,
                logical_widths=[layer.weight.shape[0]],
                input_size=layer.input_size,
                output_size=layer.output_size,
                tensor_parallel_size=(
                    1 if isinstance(layer, replicated_cls) else layer.world_size
                ),
            )


@dataclass(frozen=True)
class MoERunnerSpec:
    """Static capability and isolation metadata for one vLLM MoE runner."""

    vllm_version: str
    runner_id: str
    module_path: str
    symbol_name: str
    supports_bf16: bool = True
    supports_block_fp8: bool = True
    supports_mxfp4: bool = False
    supports_position_cyclic: bool = False
    supports_sigmoid_bias_gating: bool = False
    supports_swiglustep: bool = False
    isolation_boundary: str = ""


class VllmOpAdapter:
    """Base per-version operator adapter. Concrete subclasses isolate imports."""

    vllm_version: str = ""
    moe_runner_spec: MoERunnerSpec
    uses_legacy_block_fp8_op: bool = False
    uses_custom_rms_norm_ops: bool = False

    def get_open_port(self) -> int:
        raise NotImplementedError

    @contextmanager
    def vllm_config_context(self, *, model_config: Any = None) -> Iterator[None]:
        with enter_vllm_config_context(model_config=model_config):
            yield

    def ensure_vllm_single_rank_parallel_state(self) -> None:
        ensure_single_rank_parallel_state_with_port(self.get_open_port)

    def resolve_checkpoint_quantization(self, quant_config: Any) -> Any:
        return resolve_checkpoint_quantization_strict(quant_config)

    def apply_block_fp8_linear(
        self,
        input_tensor: Any,
        weight: Any,
        block_size: Sequence[int],
        weight_scale: Any,
        input_scale: Any = None,
        bias: Any = None,
        *,
        kernel: Any = None,
    ) -> Any:
        raise NotImplementedError

    def build_fp8_linear_method_kernels(
        self,
        model: Any,
        *,
        model_config: Any,
        layers: Optional[Sequence[Any]] = None,
    ) -> None:
        raise NotImplementedError

    def load_custom_rms_norm_ops(self) -> tuple[Any, Any]:
        raise RuntimeError(
            f"vllm._custom_ops RMSNorm kernels are only used by vllm_version='v0.10.2', "
            f"not {self.vllm_version!r}."
        )

    def load_rms_norm_cls(self) -> Any:
        norm_mod = importlib.import_module("vllm.model_executor.layers.layernorm")
        rms_norm_cls = getattr(norm_mod, "RMSNorm", None)
        if rms_norm_cls is None:
            raise ImportError(
                f"vllm.model_executor.layers.layernorm.RMSNorm is missing for "
                f"vllm_version={self.vllm_version!r}."
            )
        return rms_norm_cls

    def load_gemma_rms_norm_cls(self) -> Any:
        norm_mod = importlib.import_module("vllm.model_executor.layers.layernorm")
        gemma_cls = getattr(norm_mod, "GemmaRMSNorm", None)
        if gemma_cls is None:
            raise ImportError(
                f"vllm.model_executor.layers.layernorm.GemmaRMSNorm is missing for "
                f"vllm_version={self.vllm_version!r}."
            )
        return gemma_cls

    def make_step5_rms_norm(
        self,
        hidden_size: int,
        *,
        eps: float,
        zero_centered: bool,
        dtype: Any,
        fp32_residual_connection: bool = False,
    ) -> Any:
        del hidden_size, eps, zero_centered, dtype, fp32_residual_connection
        raise RuntimeError(
            f"Step5 native RMSNorm requires vllm_version='step-5-preview', "
            f"got {self.vllm_version!r}."
        )

    def get_rope(
        self,
        *,
        head_size: int,
        rotary_dim: int,
        max_position: int,
        base: float,
        is_neox_style: bool = True,
        rope_scaling: Optional[dict[str, Any]] = None,
        dtype: Any = None,
    ) -> Any:
        raise NotImplementedError

    def load_silu_and_mul_op(self) -> Any:
        torch = importlib.import_module("torch")
        op = getattr(getattr(torch.ops, "_C", None), "silu_and_mul", None)
        if not callable(op):
            raise ImportError(
                "vLLM silu_and_mul kernel is unavailable for profiling."
            )
        return op

    def load_silu_and_mul_with_clamp_op(self) -> Any:
        torch = importlib.import_module("torch")
        op = getattr(getattr(torch.ops, "_C", None), "silu_and_mul_with_clamp", None)
        if not callable(op):
            raise ImportError(
                "vLLM silu_and_mul_with_clamp kernel is unavailable for profiling."
            )
        return op

    def load_silu_and_mul_cls(self) -> Any:
        act_mod = importlib.import_module("vllm.model_executor.layers.activation")
        cls = getattr(act_mod, "SiluAndMul", None)
        if cls is None:
            raise ImportError(
                f"vllm.model_executor.layers.activation.SiluAndMul is missing for "
                f"vllm_version={self.vllm_version!r}."
            )
        return cls

    def load_silu_and_mul_with_clamp_cls(self) -> Any:
        act_mod = importlib.import_module("vllm.model_executor.layers.activation")
        cls = getattr(act_mod, "SiluAndMulWithClamp", None)
        if cls is None:
            raise ImportError(
                f"vllm.model_executor.layers.activation.SiluAndMulWithClamp is missing "
                f"for vllm_version={self.vllm_version!r}."
            )
        return cls

    def load_swiglustep_and_mul_triton(self) -> Any:
        raise RuntimeError(
            f"swiglustep_and_mul_triton requires vllm_version='step-5-preview', "
            f"got {self.vllm_version!r}."
        )

    def step5_ffn_merge(
        self,
        hidden_states: Any,
        residual: Any,
    ) -> Any:
        raise RuntimeError(
            f"step5_ffn_merge requires vllm_version='step-5-preview', "
            f"got {self.vllm_version!r}."
        )

    def load_dsv4_tilelang_backend(self) -> dict[str, Any]:
        raise RuntimeError(
            f"DeepSeek-V4 tilelang/ir backend requires vllm_version='v0.28.0', "
            f"got {self.vllm_version!r}."
        )


def validate_supported_vllm_version(
    vllm_version: str,
    supported_versions: Sequence[str],
    *,
    component: str,
) -> str:
    """Validate ``vllm_version`` against ``supported_versions`` and normalize it."""
    normalized = resolve_vllm_version(vllm_version)
    allowed = tuple(resolve_vllm_version(version) for version in supported_versions)
    if normalized not in allowed:
        raise ValueError(
            f"{component} does not support vllm_version={normalized!r}; "
            f"supported versions: {', '.join(allowed)}."
        )
    return normalized


def get_vllm_op_adapter(vllm_version: str) -> VllmOpAdapter:
    """Return the registered ``VllmOpAdapter`` for ``vllm_version``."""
    normalized = resolve_vllm_version(vllm_version)
    adapter = VLLM_ADAPTER_REGISTRY.get(normalized)
    if adapter is None:
        raise KeyError(
            f"No vLLM operator adapter is registered for vllm_version={normalized!r}."
        )
    return adapter


def bind_vllm_op_adapter(vllm_version: str) -> VllmOpAdapter:
    """Bind the active ContextVar adapter to ``vllm_version`` and return it."""
    adapter = get_vllm_op_adapter(vllm_version)
    _ACTIVE_VLLM_OP_ADAPTER.set(adapter)
    return adapter


def reset_active_vllm_op_adapter() -> None:
    """Clear any currently bound ContextVar vLLM operator adapter."""
    _ACTIVE_VLLM_OP_ADAPTER.set(None)


def get_active_vllm_op_adapter(
    vllm_version: Optional[str] = None,
) -> VllmOpAdapter:
    """Return the explicit or ContextVar-bound adapter; fail closed if unbound."""
    if vllm_version is not None:
        return get_vllm_op_adapter(vllm_version)
    adapter = _ACTIVE_VLLM_OP_ADAPTER.get()
    if adapter is None:
        raise RuntimeError(
            "No active vLLM operator adapter is bound; pass vllm_version or "
            "bind one via bind_vllm_op_adapter() / vllm_op_adapter_context()."
        )
    return adapter


@contextmanager
def vllm_op_adapter_context(vllm_version: str) -> Iterator[VllmOpAdapter]:
    """Temporarily bind ``vllm_version``'s adapter and restore prior state on exit."""
    adapter = get_vllm_op_adapter(vllm_version)
    token = _ACTIVE_VLLM_OP_ADAPTER.set(adapter)
    try:
        yield adapter
    finally:
        _ACTIVE_VLLM_OP_ADAPTER.reset(token)


__all__ = [
    "VLLM_ADAPTER_REGISTRY",
    "VllmOpAdapter",
    "bind_vllm_op_adapter",
    "build_fp8_linear_method_kernels_via_adapter",
    "enter_vllm_config_context",
    "ensure_single_rank_parallel_state_with_port",
    "get_active_vllm_op_adapter",
    "get_vllm_op_adapter",
    "reset_active_vllm_op_adapter",
    "resolve_checkpoint_quantization_strict",
    "validate_supported_vllm_version",
    "vllm_op_adapter_context",
]
