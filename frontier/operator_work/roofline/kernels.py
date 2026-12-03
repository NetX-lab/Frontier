"""Roofline work of the two kernel shapes most operators are made of.

A linear projection is one matrix product per token. An element-wise kernel
reads and writes a fixed number of elements per output element and moves far
more bytes than it computes, so on every listed device its time is set by the
memory bandwidth and its operation count only has to be of the right size.
"""

from __future__ import annotations

from dataclasses import dataclass

from frontier.config.precision_type import PrecisionType
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.work import RooflineWork

# One multiply and one add per weight element and token.
_OPERATIONS_PER_WEIGHT_AND_TOKEN = 2
# Per query-key pair and query-head element: a multiply and an add for the
# score, and a multiply and an add for the weighted value.
ATTENTION_OPERATIONS_PER_PAIR_AND_ELEMENT = 4
# Track the largest magnitude, scale, round.
QUANTIZE_OPERATIONS_PER_ELEMENT = 3
# Dynamic per-tensor FP8 quantization of one product input finds the largest magnitude, then quantizes.
_DYNAMIC_PER_TENSOR_QUANTIZE_KERNELS = 2
# With block-wise weight scales, one kernel finds the largest magnitude of each group of
# input elements and quantizes the group.
_DYNAMIC_PER_GROUP_QUANTIZE_KERNELS = 1


def fp8_input_quantize_kernels(dimensions: OperatorDimensions) -> int:
    """Kernels that quantize the input of one FP8 product, by the model's quantization settings."""
    quantization = dimensions.model.quantization_config
    if quantization.activation_scheme != "dynamic":
        raise ValueError(
            "No roofline work for an FP8 product with "
            f"activation_scheme={quantization.activation_scheme!r}: the vLLM kernels counted "
            "quantize the product input with dynamic scales."
        )
    if quantization.weight_block_size is None:
        return _DYNAMIC_PER_TENSOR_QUANTIZE_KERNELS
    return _DYNAMIC_PER_GROUP_QUANTIZE_KERNELS


def linear_projection(
    dimensions: OperatorDimensions,
    tokens: int,
    in_features: int,
    out_features: int,
    *,
    bias: bool = False,
    output_bytes: float | None = None,
) -> RooflineWork:
    """One matrix product of ``tokens`` rows with an ``in_features`` by ``out_features`` weight.

    The weight is read once, the input activations are read and the output
    activations written, in the activation precision unless ``output_bytes``
    gives the size of an output element. An FP8 product quantizes its input
    first, as vLLM's FP8 linear layers do, and reads the quantized input.
    Quantization scales are not counted.
    """
    weight_elements = in_features * out_features + (out_features if bias else 0)
    output_element_bytes = dimensions.activation_bytes if output_bytes is None else output_bytes
    input_elements = tokens * in_features
    quantize_kernels = (
        fp8_input_quantize_kernels(dimensions) if dimensions.precision is PrecisionType.FP8 else 0
    )
    product_input_bytes = dimensions.weight_bytes if quantize_kernels else dimensions.activation_bytes
    quantized_elements = input_elements if quantize_kernels else 0
    return RooflineWork(
        arithmetic_operations=(
            _OPERATIONS_PER_WEIGHT_AND_TOKEN * tokens * in_features * out_features
            + (tokens * out_features if bias else 0)
            + QUANTIZE_OPERATIONS_PER_ELEMENT * quantized_elements
        ),
        bytes_moved=(
            weight_elements * dimensions.weight_bytes
            + input_elements * product_input_bytes
            + tokens * out_features * output_element_bytes
            # Every quantization kernel reads the input; the last writes it as FP8.
            + quantized_elements * (quantize_kernels * dimensions.activation_bytes + dimensions.weight_bytes)
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
        launched_kernels=1 + quantize_kernels,
    )


@dataclass(frozen=True)
class ElementwiseKernel:
    """Elements read, elements written and arithmetic operations per output element."""

    reads: int
    writes: int
    operations: int


# A transcendental function counts as one operation.
# Square, accumulate, scale by the reciprocal root, scale by the weight.
RMS_NORM = ElementwiseKernel(reads=1, writes=1, operations=4)
# Reads the hidden states and the residual, writes the new residual and the normalized output.
FUSED_ADD_RMS_NORM = ElementwiseKernel(reads=2, writes=2, operations=5)
# Two accumulations, center, square, scale, weight and bias.
LAYER_NORM = ElementwiseKernel(reads=1, writes=1, operations=7)
RESIDUAL_ADD = ElementwiseKernel(reads=2, writes=1, operations=1)
# In-place rotation of each element pair: two multiplies and one add per element.
ROTARY_EMBEDDING = ElementwiseKernel(reads=1, writes=1, operations=3)
# x * sigmoid(x) * y over the two halves of a gated up-projection; other gated activations count the same.
SILU_AND_MUL = ElementwiseKernel(reads=2, writes=1, operations=5)
GELU = ElementwiseKernel(reads=1, writes=1, operations=5)
# x * sigmoid(x); a sigmoid alone counts the same.
SILU = ElementwiseKernel(reads=1, writes=1, operations=5)
COPY = ElementwiseKernel(reads=1, writes=1, operations=0)


def elementwise(
    kernel: ElementwiseKernel,
    dimensions: OperatorDimensions,
    output_elements: int,
    *,
    weight_elements: int = 0,
) -> RooflineWork:
    """One element-wise kernel over activations, which reads ``weight_elements`` learned weights once."""
    return RooflineWork(
        arithmetic_operations=kernel.operations * output_elements,
        bytes_moved=(
            (kernel.reads + kernel.writes) * output_elements * dimensions.activation_bytes
            + weight_elements * dimensions.weight_bytes
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )
