"""Roofline work of the linear operators of a multi-token-prediction head embedded in the target model."""

from __future__ import annotations

from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.kernels import COPY, elementwise, linear_projection
from frontier.operator_work.roofline.work import RooflineWork

# The fusion projection reads the token embedding joined with the hidden states.
_FUSED_INPUTS = 2


def mtp_fusion_proj(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Joining of the embedding with the hidden states, then the projection back to the hidden width."""
    fused_width = _FUSED_INPUTS * dimensions.hidden_size
    return linear_projection(
        dimensions,
        tokens,
        fused_width,
        dimensions.hidden_size // dimensions.tensor_parallel_size,
        bias=dimensions.model.use_bias,
    ).followed_by(elementwise(COPY, dimensions, tokens * fused_width))


def lm_head_linear(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Projection onto this rank's share of the vocabulary, padded to a multiple of the TP size."""
    local_vocabulary = -(-dimensions.model.vocab_size // dimensions.tensor_parallel_size)
    return linear_projection(dimensions, tokens, dimensions.hidden_size, local_vocabulary)
