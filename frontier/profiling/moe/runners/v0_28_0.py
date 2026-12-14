"""vLLM v0.28.0 modular MoE runner.

Owns v0.28.0 BF16, block-FP8, and MXFP4 routed experts plus v0.28.0 routing,
alignment, and config loaders via the shared ``_modular_oracle``. Forbidden from
importing ``v0_10_2`` or ``step_5_preview``.
"""

from __future__ import annotations

from typing import Any

from frontier.profiling.moe.runners._modular_oracle import ModularMoERunnerBase


class Vllm0280MoERunner(ModularMoERunnerBase):
    """MoE profiling runner bound exclusively to vLLM v0.28.0 APIs."""

    def load_sigmoid_bias_router(self) -> Any:
        raise NotImplementedError(
            "SigmoidBiasGatingNetwork requires step-5-preview; unsupported for "
            "vllm_version='v0.28.0'."
        )

    def load_position_router(self) -> Any:
        raise NotImplementedError(
            "position_cyclic MoE profiling requires step-5-preview; unsupported for "
            "vllm_version='v0.28.0'."
        )

    def load_forward_context_helpers(self) -> Any:
        raise NotImplementedError(
            "Step-5 routing forward context requires step-5-preview; unsupported for "
            "vllm_version='v0.28.0'."
        )


__all__ = ["Vllm0280MoERunner"]
