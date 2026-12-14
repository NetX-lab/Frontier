"""vLLM ``v0.10.2`` operator adapter.

Strictly isolated to ``v0.10.2`` native interfaces. Imports no sibling
version adapters and avoids top-level ``torch``/``vllm`` imports.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional, Sequence

from frontier.profiling.vllm_adapters.shared import MoERunnerSpec, VllmOpAdapter


class Vllm0102OpAdapter(VllmOpAdapter):
    """Operator adapter targeting vLLM ``v0.10.2``."""

    vllm_version = "v0.10.2"
    moe_runner_spec = MoERunnerSpec(
        vllm_version=vllm_version,
        runner_id="v0.10.2_triton_moe",
        module_path="frontier.profiling.moe.runners.v0_10_2",
        symbol_name="Vllm0102MoERunner",
        isolation_boundary=(
            "Owns v0.10.2 Triton fused_moe kernel, alignment, config lookup, and "
            "quantization helpers; forbids modular oracles, MXFP4, and non-SiLU activation."
        ),
    )
    uses_legacy_block_fp8_op = True
    uses_custom_rms_norm_ops = True

    def get_open_port(self) -> int:
        from vllm.utils import get_open_port as vllm_get_open_port

        if not callable(vllm_get_open_port):
            raise RuntimeError(
                "Resolved vllm.utils.get_open_port symbol is not callable."
            )
        return int(vllm_get_open_port())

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
        del kernel
        torch = importlib.import_module("torch")
        vllm_ops = getattr(torch.ops, "vllm", None)
        legacy_op = (
            getattr(vllm_ops, "apply_w8a8_block_fp8_linear", None)
            if vllm_ops is not None
            else None
        )
        if legacy_op is None or not callable(legacy_op):
            raise RuntimeError(
                "torch.ops.vllm.apply_w8a8_block_fp8_linear is required for "
                "block FP8 linear on vllm_version='v0.10.2'."
            )
        return legacy_op(
            input=input_tensor,
            weight=weight,
            block_size=list(block_size),
            weight_scale=weight_scale,
            input_scale=input_scale,
            bias=bias,
        )

    def build_fp8_linear_method_kernels(
        self,
        model: Any,
        *,
        model_config: Any,
        layers: Optional[Sequence[Any]] = None,
    ) -> None:
        del model, model_config, layers
        return None

    def load_custom_rms_norm_ops(self) -> tuple[Any, Any]:
        from vllm._custom_ops import fused_add_rms_norm, rms_norm

        if not callable(rms_norm) or not callable(fused_add_rms_norm):
            raise ImportError(
                "vllm._custom_ops.{rms_norm, fused_add_rms_norm} must be callable "
                "for vllm_version='v0.10.2'."
            )
        return rms_norm, fused_add_rms_norm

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

        return vllm_get_rope(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position=max_position,
            base=base,
            is_neox_style=is_neox_style,
            rope_scaling=rope_scaling,
            dtype=dtype,
        )
