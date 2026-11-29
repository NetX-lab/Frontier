"""Roofline work of the DeepSeek-V4 hyper-connection family.

DeepSeek-V4 carries ``hc_mult`` residual streams between its sublayers instead
of one. Before a sublayer, a projection of the joined streams gives the mixing
weights: one weight per stream for the sublayer's input, one per stream for
spreading the sublayer's output, and a square matrix that mixes the streams
among themselves and is normalized over rows and columns in
``hc_sinkhorn_iters`` rounds. After the sublayer, the streams are mixed and
the output is added to each.

The streams and the mixing weights are single precision, as the operator
settings of the model say, and the sublayer's input and output are in the
model's own precision. The shapes are those of the model config and of the
parameter counter. The split of the work between the scopes is this module's
reading of the scope names: a ``..._post_..._pre`` scope spreads the output of
the sublayer before it and prepares the input of the sublayer after it. No
kernel trace of a real run backs the kernel counts: each step named here
counts as one kernel.
"""

from __future__ import annotations

from frontier.config.precision_type import PrecisionType
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.kernels import RMS_NORM, elementwise
from frontier.operator_work.roofline.work import RooflineWork

STREAM_PRECISION = PrecisionType.FP32
_STREAM_BYTES = STREAM_PRECISION.bytes_per_element
# Weights for the sublayer's input and for spreading its output, besides the square stream matrix.
_WEIGHT_VECTORS = 2
# One multiply and one add per weight element and row.
_OPERATIONS_PER_WEIGHT_AND_ROW = 2
# Per matrix element and round: accumulate and divide over rows, then over columns.
_NORMALIZATION_OPERATIONS_PER_ELEMENT_AND_ROUND = 4


def _streams(dimensions: OperatorDimensions) -> int:
    return dimensions.model.hc_mult


def _joined_width(dimensions: OperatorDimensions) -> int:
    return _streams(dimensions) * dimensions.hidden_size


def _stream_norm(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    elements = rows * _joined_width(dimensions)
    return RooflineWork(
        arithmetic_operations=RMS_NORM.operations * elements,
        bytes_moved=(RMS_NORM.reads + RMS_NORM.writes) * elements * _STREAM_BYTES,
        arithmetic_precision=STREAM_PRECISION,
    )


def _weight_projection(dimensions: OperatorDimensions, rows: int, weights: int) -> RooflineWork:
    """Projection of the joined, normalized streams onto ``weights`` mixing weights per row."""
    joined_width = _joined_width(dimensions)
    return RooflineWork(
        arithmetic_operations=_OPERATIONS_PER_WEIGHT_AND_ROW * rows * joined_width * weights,
        bytes_moved=(joined_width * weights + rows * (joined_width + weights)) * _STREAM_BYTES,
        arithmetic_precision=STREAM_PRECISION,
    )


def _stream_matrix_normalization(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    matrix_elements = rows * _streams(dimensions) ** 2
    return RooflineWork(
        arithmetic_operations=(
            _NORMALIZATION_OPERATIONS_PER_ELEMENT_AND_ROUND
            * dimensions.model.hc_sinkhorn_iters
            * matrix_elements
        ),
        bytes_moved=2 * matrix_elements * _STREAM_BYTES,
        arithmetic_precision=STREAM_PRECISION,
    )


def _weighted_stream_sum(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """One row of the hidden width from the streams: a multiply and an add per stream element."""
    return RooflineWork(
        arithmetic_operations=_OPERATIONS_PER_WEIGHT_AND_ROW * rows * _joined_width(dimensions),
        bytes_moved=rows
        * (
            _joined_width(dimensions) * _STREAM_BYTES
            + dimensions.hidden_size * dimensions.activation_bytes
        ),
        arithmetic_precision=STREAM_PRECISION,
    )


def _sublayer_input(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """Mixing weights from the streams, the sublayer's input from them, and that input's norm."""
    streams = _streams(dimensions)
    # The projection dominates the arithmetic and sets the scope's precision.
    return (
        _weight_projection(dimensions, rows, (_WEIGHT_VECTORS + streams) * streams)
        .followed_by(_stream_norm(dimensions, rows))
        .followed_by(_stream_matrix_normalization(dimensions, rows))
        .followed_by(_weighted_stream_sum(dimensions, rows))
        .followed_by(elementwise(RMS_NORM, dimensions, rows * dimensions.hidden_size))
    )


def _sublayer_output(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """New streams: the streams mixed by the stream matrix, plus the sublayer's output by its weights."""
    streams = _streams(dimensions)
    joined_elements = rows * _joined_width(dimensions)
    return RooflineWork(
        arithmetic_operations=_OPERATIONS_PER_WEIGHT_AND_ROW * (streams + 1) * joined_elements,
        bytes_moved=(
            2 * joined_elements * _STREAM_BYTES
            + rows * dimensions.hidden_size * dimensions.activation_bytes
        ),
        arithmetic_precision=STREAM_PRECISION,
    )


def dsv4_mhc_first_pre(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """Input of the first layer's attention; no sublayer comes before it."""
    return _sublayer_input(dimensions, rows)


def dsv4_mhc_between_sublayers(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """Spreading of one sublayer's output over the streams, then the input of the next sublayer."""
    return _sublayer_input(dimensions, rows).followed_by(_sublayer_output(dimensions, rows))


def dsv4_mhc_final_post(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """Spreading of the last sublayer's output over the streams."""
    return _sublayer_output(dimensions, rows)


def dsv4_mhc_head(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """The model's output row from the streams, with one projected weight per stream."""
    return (
        _weight_projection(dimensions, rows, _streams(dimensions))
        .followed_by(_stream_norm(dimensions, rows))
        .followed_by(_weighted_stream_sum(dimensions, rows))
    )


def dsv4_final_norm(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    return elementwise(RMS_NORM, dimensions, rows * dimensions.hidden_size)
