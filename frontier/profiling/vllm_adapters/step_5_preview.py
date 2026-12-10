"""vLLM ``step-5-preview`` operator adapter.

Strictly isolated to ``step-5-preview`` native interfaces (including Step5
RMSNorm, SwigluStepAndMul Triton, and Step5 FFN FP32 merge). Imports no
sibling version adapters and avoids top-level ``torch``/``vllm`` imports.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from frontier.profiling.vllm_adapters.shared import (
    MoERunnerSpec,
    VllmOpAdapter,
    build_fp8_linear_method_kernels_via_adapter,
    call_vllm_get_rope_with_parameters,
)


class Step5PreviewOpAdapter(VllmOpAdapter):
    """Operator adapter targeting vLLM ``step-5-preview``."""

    vllm_version = "step-5-preview"
    moe_runner_spec = MoERunnerSpec(
        vllm_version=vllm_version,
        runner_id="step-5-preview_modular_moe",
        module_path="frontier.profiling.moe.runners.step_5_preview",
        symbol_name="Step5PreviewMoERunner",
        supports_mxfp4=True,
        supports_position_cyclic=True,
        supports_sigmoid_bias_gating=True,
        supports_swiglustep=True,
        isolation_boundary=(
            "Owns step-5-preview modular routed experts, swiglustep, "
            "SigmoidBiasGatingNetwork, position_cyclic router/forward_context, "
            "and prepare_source/apply_prepared."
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
                "vllm_version='step-5-preview'; call build_fp8_linear_method_kernels first."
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

    def make_step5_rms_norm(
        self,
        hidden_size: int,
        *,
        eps: float,
        zero_centered: bool,
        dtype: Any,
        fp32_residual_connection: bool = False,
    ) -> Any:
        del fp32_residual_connection
        try:
            from vllm.models.step5.nvidia.layernorm import make_step5_rms_norm
        except ImportError as exc:
            if getattr(exc, "name", None) in {
                "vllm",
                "vllm.models",
                "vllm.models.step5",
                "vllm.models.step5.nvidia",
                "vllm.models.step5.nvidia.layernorm",
            }:
                raise ImportError(
                    "Step RMSNorm profiling requires make_step5_rms_norm "
                    "from the Step vLLM image."
                ) from exc
            raise

        if not callable(make_step5_rms_norm):
            raise ImportError(
                "vllm.models.step5.nvidia.layernorm.make_step5_rms_norm must be "
                "callable for vllm_version='step-5-preview'."
            )
        return make_step5_rms_norm(
            hidden_size,
            eps=eps,
            zero_centered=zero_centered,
            dtype=dtype,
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

    def load_swiglustep_and_mul_triton(self) -> Any:
        try:
            from vllm.model_executor.layers.activation import swiglustep_and_mul_triton
        except ImportError as exc:
            if getattr(exc, "name", None) in {
                "vllm",
                "vllm.model_executor",
                "vllm.model_executor.layers",
                "vllm.model_executor.layers.activation",
            }:
                raise ImportError(
                    "Step SwiGLU profiling requires the native "
                    "swiglustep_and_mul_triton kernel from the Step vLLM image."
                ) from exc
            raise

        if not callable(swiglustep_and_mul_triton):
            raise ImportError(
                "vllm.model_executor.layers.activation.swiglustep_and_mul_triton "
                "must be callable for vllm_version='step-5-preview'."
            )
        return swiglustep_and_mul_triton

    def step5_ffn_merge(
        self,
        hidden_states: Any,
        residual: Any,
    ) -> Any:
        try:
            from vllm.models.step5.nvidia.ops.add import add_fp32
        except ImportError as exc:
            if getattr(exc, "name", None) in {
                "vllm",
                "vllm.models",
                "vllm.models.step5",
                "vllm.models.step5.nvidia",
                "vllm.models.step5.nvidia.ops",
                "vllm.models.step5.nvidia.ops.add",
            }:
                raise ImportError(
                    "Step FFN merge profiling requires native add_fp32 from the Step vLLM image."
                ) from exc
            raise

        if not callable(add_fp32):
            raise ImportError(
                "vllm.models.step5.nvidia.ops.add.add_fp32 must be callable for "
                "vllm_version='step-5-preview'."
            )
        return add_fp32(hidden_states, residual)
