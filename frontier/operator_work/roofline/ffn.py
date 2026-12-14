"""Roofline work of the dense FFN family and of the shared expert, which is an FFN of its own width."""

from __future__ import annotations

from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.kernels import (
    GELU,
    SILU_AND_MUL,
    elementwise,
    linear_projection,
)
from frontier.operator_work.roofline.work import RooflineWork

# A gated FFN projects up to a gate half and an up half of the intermediate width.
GATED_UP_PROJECTION_HALVES = 2


def _up_projection_width(dimensions: OperatorDimensions, operator_name: str, *, gated: bool) -> int:
    return (GATED_UP_PROJECTION_HALVES if gated else 1) * dimensions.local_ffn_width(operator_name)


def mlp_up_proj(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    model = dimensions.model
    return linear_projection(
        dimensions,
        tokens,
        dimensions.hidden_size,
        _up_projection_width(dimensions, "mlp_up_proj", gated=model.use_gated_mlp),
        bias=model.use_bias,
    )


def mlp_act(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    kernel = SILU_AND_MUL if dimensions.model.use_gated_mlp else GELU
    return elementwise(kernel, dimensions, tokens * dimensions.local_ffn_width("mlp_act"))


def mlp_down_proj(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    return linear_projection(
        dimensions,
        tokens,
        dimensions.local_ffn_width("mlp_down_proj"),
        dimensions.hidden_size,
        bias=dimensions.model.use_bias,
    )


def share_expert_up_proj(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """The shared expert is always gated and has no bias."""
    return linear_projection(
        dimensions,
        tokens,
        dimensions.hidden_size,
        _up_projection_width(dimensions, "share_expert_up_proj", gated=True),
    )


def share_expert_act(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    return elementwise(
        SILU_AND_MUL, dimensions, tokens * dimensions.local_ffn_width("share_expert_act")
    )


def share_expert_down_proj(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    return linear_projection(
        dimensions,
        tokens,
        dimensions.local_ffn_width("share_expert_down_proj"),
        dimensions.hidden_size,
    )
