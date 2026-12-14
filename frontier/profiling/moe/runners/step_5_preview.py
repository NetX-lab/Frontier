"""vLLM step-5-preview modular MoE runner.

Owns Step-5 MoE extensions (`swiglustep`, `SigmoidBiasGatingNetwork` with
`GateLinear`/`fused_topk_bias`, `position_cyclic` router + forward context, and
`prepare_source`/`apply_prepared`) layered on ``_modular_oracle``. Forbidden from
importing ``v0_10_2`` or ``v0_28_0``.
"""

from __future__ import annotations

from typing import Any, Tuple

from frontier.profiling.moe.runners._modular_oracle import ModularMoERunnerBase


class Step5PreviewMoERunner(ModularMoERunnerBase):
    """MoE profiling runner bound exclusively to step-5-preview APIs."""

    def load_sigmoid_bias_router(self) -> Tuple[Any, Any]:
        """Return Step-5 ``(GateLinear, fused_topk_bias)`` fail-closed."""

        try:
            from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
                fused_topk_bias,
            )
            from vllm.model_executor.layers.fused_moe.router.gate_linear import (
                GateLinear,
            )
        except ImportError as exc:
            raise ImportError(
                "step-5-preview router.gate_linear.GateLinear and "
                "router.fused_topk_bias_router.fused_topk_bias are required for "
                "SigmoidBiasGatingNetwork."
            ) from exc
        return GateLinear, fused_topk_bias

    def load_position_router(self) -> Any:
        """Return Step-5 ``create_fused_moe_router`` for ``position_cyclic``."""

        try:
            from vllm.model_executor.layers.fused_moe.router.router_factory import (
                create_fused_moe_router,
            )
        except ImportError as exc:
            raise ImportError(
                "step-5-preview router_factory.create_fused_moe_router is required "
                "for position_cyclic profiling."
            ) from exc
        return create_fused_moe_router

    def load_forward_context_helpers(self) -> Tuple[Any, Any, Any, Any]:
        """Return Step-5 forward-context helpers for ``position_cyclic`` gating."""

        try:
            from vllm.config import VllmConfig, get_current_vllm_config_or_none
            from vllm.forward_context import (
                set_forward_context,
                set_routing_positions,
            )
        except ImportError as exc:
            raise ImportError(
                "step-5-preview vllm.config and vllm.forward_context helpers are "
                "required for position_cyclic gating."
            ) from exc
        return (
            VllmConfig,
            get_current_vllm_config_or_none,
            set_forward_context,
            set_routing_positions,
        )

    def prepare_source(self, experts: Any, hidden_states: Any) -> Tuple[Any, Any]:
        return experts.prepare_source(hidden_states)

    def apply_prepared(
        self,
        experts: Any,
        hidden_states: Any,
        scales: Any,
        topk_weights: Any,
        topk_ids: Any,
        expert_map: Any,
        *,
        in_dtype: Any,
    ) -> Any:
        return experts.apply_prepared(
            hidden_states,
            scales,
            topk_weights,
            topk_ids,
            expert_map,
            in_dtype=in_dtype,
        )


__all__ = ["Step5PreviewMoERunner"]
