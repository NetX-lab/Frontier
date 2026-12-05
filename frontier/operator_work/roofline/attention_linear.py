"""Roofline work of the linear operators around the attention kernel.

The projection before the kernel differs by architecture; the model
architecture profile names the implementation and this module holds one
function per implementation.
"""

from __future__ import annotations

from frontier.model_architectures import AttentionLinearOpImplementation
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.kernels import (
    RMS_NORM,
    ROTARY_EMBEDDING,
    elementwise,
    linear_projection,
)
from frontier.operator_work.roofline.work import RooflineWork

# The key and the value projections have the same width.
_KEY_AND_VALUE = 2
# An attention output gate doubles the query half of the projection.
_QUERY_AND_GATE = 2


def _shared_query_width(dimensions: OperatorDimensions) -> int:
    """Width of the query before its own projection in the Step architectures."""
    shared_width = dimensions.model.share_q_dim
    return dimensions.local_query_width if shared_width is None else shared_width


def _generic_pre_projection(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    model = dimensions.model
    query_width = (
        _QUERY_AND_GATE if model.attn_output_gate else 1
    ) * dimensions.local_query_width
    projection = linear_projection(
        dimensions,
        tokens,
        dimensions.hidden_size,
        query_width + _KEY_AND_VALUE * dimensions.local_kv_width,
        bias=model.use_bias or model.use_qkv_bias,
    )
    if not model.use_qk_norm:
        return projection
    # The query norm and the key norm run inside the projection's scope.
    return projection.followed_by(
        elementwise(RMS_NORM, dimensions, tokens * dimensions.local_query_width)
    ).followed_by(elementwise(RMS_NORM, dimensions, tokens * dimensions.local_kv_width))


def _shared_query_pre_projection(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Projection onto the shared-width query and this rank's keys and values (Step2Mini)."""
    model = dimensions.model
    return linear_projection(
        dimensions,
        tokens,
        dimensions.hidden_size,
        _shared_query_width(dimensions) + _KEY_AND_VALUE * dimensions.local_kv_width,
        bias=model.use_bias or model.use_qkv_bias,
    )


def _step3_text_pre_projection(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """One scope holds the shared-width projection, the query norm and the query's own projection."""
    return (
        _shared_query_pre_projection(dimensions, tokens)
        .followed_by(attn_inter_norm(dimensions, tokens))
        .followed_by(attn_wq_proj(dimensions, tokens))
    )


_PRE_PROJECTIONS = {
    AttentionLinearOpImplementation.GENERIC: _generic_pre_projection,
    AttentionLinearOpImplementation.STEP2_MINI: _shared_query_pre_projection,
    AttentionLinearOpImplementation.STEP3_TEXT: _step3_text_pre_projection,
}


def attn_pre_proj(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Projection of the hidden states onto this rank's queries, keys and values."""
    profile = dimensions.model.get_model_architecture_profile()
    return _PRE_PROJECTIONS[profile.attention_linear_ops.sharded_impl](dimensions, tokens)


def attn_inter_norm(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Norm of the shared-width query (Step2Mini)."""
    return elementwise(RMS_NORM, dimensions, tokens * _shared_query_width(dimensions))


def attn_wq_proj(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Projection of the shared-width query onto this rank's query heads (Step2Mini)."""
    return linear_projection(
        dimensions, tokens, _shared_query_width(dimensions), dimensions.local_query_width
    )


def attn_rope(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Rotary position embedding of the queries and keys."""
    return elementwise(
        ROTARY_EMBEDDING,
        dimensions,
        tokens * (dimensions.local_query_width + dimensions.local_kv_width),
    )


def attn_post_proj(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Projection of this rank's attention output back onto the hidden width."""
    return linear_projection(
        dimensions,
        tokens,
        dimensions.local_query_width,
        dimensions.hidden_size,
        bias=dimensions.model.use_bias,
    )
