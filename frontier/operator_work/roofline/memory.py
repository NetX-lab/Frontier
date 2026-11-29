"""Roofline work of the memory family: normalization, residual add and embedding lookup."""

from __future__ import annotations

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
# vLLM passes token ids as 64-bit integers.
_TOKEN_ID_BYTES = 8


def layer_norm(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """A layer's input or post-attention normalization, with the residual add when the model fuses the two."""
    model = dimensions.model
    kernel = FUSED_ADD_RMS_NORM if model.uses_fused_add_norm else _NORM_KERNELS[model.norm]
    return elementwise(kernel, dimensions, tokens * dimensions.hidden_size)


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
