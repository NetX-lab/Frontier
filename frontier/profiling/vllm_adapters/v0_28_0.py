"""vLLM ``v0.28.0`` operator adapter.

Strictly isolated to ``v0.28.0`` native interfaces (including DeepSeek-V4
``tilelang``/``ir``). Imports no sibling version adapters and avoids top-level
``torch``/``vllm`` imports.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional, Sequence

from frontier.profiling.vllm_adapters.shared import (
    MoERunnerSpec,
    VllmOpAdapter,
    build_fp8_linear_method_kernels_via_adapter,
    call_vllm_get_rope_with_parameters,
)


class Vllm0280OpAdapter(VllmOpAdapter):
    """Operator adapter targeting vLLM ``v0.28.0``."""

    vllm_version = "v0.28.0"
    moe_runner_spec = MoERunnerSpec(
        vllm_version=vllm_version,
        runner_id="v0.28.0_modular_moe",
        module_path="frontier.profiling.moe.runners.v0_28_0",
        symbol_name="Vllm0280MoERunner",
        supports_mxfp4=True,
        isolation_boundary=(
            "Owns v0.28.0 BF16/block-FP8/MXFP4 modular routed experts and "
            "GateLinear/grouped_topk/fused_topk/moe_align_block_size."
        ),
    )
    uses_legacy_block_fp8_op = False
    uses_custom_rms_norm_ops = False

    def get_open_port(self) -> int:
        from vllm.utils.network_utils import get_open_port as vllm_get_open_port

        if not callable(vllm_get_open_port):
            raise RuntimeError(
                "Resolved vllm.utils.network_utils.get_open_port symbol is not callable."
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
        del weight, block_size, weight_scale, input_scale
        if kernel is None:
            raise RuntimeError(
                "Fp8LinearMethodKernel is required for block FP8 linear on "
                "vllm_version='v0.28.0'; call build_fp8_linear_method_kernels first."
            )
        return kernel.apply(input_tensor, bias)

    def build_fp8_linear_method_kernels(
        self,
        model: Any,
        *,
        model_config: Any,
        layers: Optional[Sequence[Any]] = None,
    ) -> None:
        build_fp8_linear_method_kernels_via_adapter(
            self,
            model,
            model_config=model_config,
            layers=layers,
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
        return call_vllm_get_rope_with_parameters(
            self,
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position=max_position,
            base=base,
            is_neox_style=is_neox_style,
            rope_scaling=rope_scaling,
            dtype=dtype,
        )

    def load_dsv4_tilelang_backend(self) -> dict[str, Any]:
        tilelang_mod = importlib.import_module("vllm.model_executor.kernels.mhc.tilelang")
        ir_mod = importlib.import_module("vllm.ir")
        rms_norm_cls = self.load_rms_norm_cls()
        return {
            "tilelang": tilelang_mod,
            "ir": ir_mod,
            "RMSNorm": rms_norm_cls,
        }
