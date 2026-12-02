"""Roofline work of the memory family: normalization, residual add and embedding lookup.

A model can keep its residual stream in single precision while its layers
compute in the model's own precision. Such a model has three more scopes that
write into the stream, priced at the end of this module, and its fused
normalizations read and write the residual in single precision. A work
function has no layer number, so two things about such a model are not
counted: its first layer's input normalization has no residual add, and the
input of a later layer's input normalization is single precision after a
layer with routed experts.
"""

from __future__ import annotations

from frontier.config.precision_type import PrecisionType
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.kernels import (
    FUSED_ADD_RMS_NORM,
    LAYER_NORM,
    RESIDUAL_ADD,
    RMS_NORM,
    elementwise,
)
from frontier.operator_work.roofline.work import RooflineWork
from frontier.types import NormType

_NORM_KERNELS = {NormType.RMS_NORM: RMS_NORM, NormType.LAYER_NORM: LAYER_NORM}
# Learned vectors of one normalization: a weight, and for LayerNorm a bias.
_NORM_LEARNED_VECTORS = {NormType.RMS_NORM: 1, NormType.LAYER_NORM: 2}
# vLLM passes token ids as 64-bit integers.
_TOKEN_ID_BYTES = 8


def layer_norm(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """A layer's input or post-attention normalization, with the residual add when the model fuses the two.

    The fused kernel reads the layer output and the residual and writes the
    new residual and the normalized output; both residual passes have the
    precision of the residual stream.
    """
    model = dimensions.model
    hidden = dimensions.hidden_size
    elements = tokens * hidden
    if not model.uses_fused_add_norm:
        return elementwise(
            _NORM_KERNELS[model.norm],
            dimensions,
            elements,
            weight_elements=_NORM_LEARNED_VECTORS[model.norm] * hidden,
        )
    residual_bytes = _residual_stream_precision(dimensions).bytes_per_element
    return RooflineWork(
        arithmetic_operations=FUSED_ADD_RMS_NORM.operations * elements,
        bytes_moved=(
            2 * elements * (dimensions.activation_bytes + residual_bytes)
            + hidden * dimensions.weight_bytes
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def residual_add(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    return elementwise(RESIDUAL_ADD, dimensions, tokens * dimensions.hidden_size)


def emb(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Embedding lookup: one weight row read and one activation row written per token."""
    return RooflineWork(
        arithmetic_operations=0,
        bytes_moved=tokens
        * (
            _TOKEN_ID_BYTES
            + dimensions.hidden_size * (dimensions.weight_bytes + dimensions.activation_bytes)
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def _residual_stream_precision(dimensions: OperatorDimensions) -> PrecisionType:
    if dimensions.model.fp32_residual_connection:
        return PrecisionType.FP32
    return dimensions.model.get_default_precision()


def _residual_stream_write(
    dimensions: OperatorDimensions, tokens: int, *, layer_outputs: int, stream_reads: int
) -> RooflineWork:
    """Sum of ``layer_outputs`` rows in the model's precision and ``stream_reads`` rows of the residual stream, written to the stream."""
    stream = _residual_stream_precision(dimensions)
    elements = tokens * dimensions.hidden_size
    return RooflineWork(
        arithmetic_operations=(layer_outputs + stream_reads - 1) * elements,
        bytes_moved=elements
        * (
            layer_outputs * dimensions.activation_bytes
            + (stream_reads + 1) * stream.bytes_per_element
        ),
        arithmetic_precision=stream,
    )


def input_cast(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Cast of the embedding output into the residual stream."""
    return _residual_stream_write(dimensions, tokens, layer_outputs=1, stream_reads=0)


def final_residual(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Add of the last layer's output to the residual stream."""
    return _residual_stream_write(dimensions, tokens, layer_outputs=1, stream_reads=1)


def step5_ffn_merge(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Sum of a Step5 layer's routed and shared expert outputs, written in the precision of the residual stream."""
    return _residual_stream_write(dimensions, tokens, layer_outputs=2, stream_reads=0)
