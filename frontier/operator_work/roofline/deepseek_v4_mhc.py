"""Roofline work of the DeepSeek-V4 hyper-connection family.

DeepSeek-V4 carries ``hc_mult`` residual streams between its sublayers instead
of one. Before a sublayer, a projection of the joined streams gives the mixing
weights: one weight per stream for the sublayer's input, one per stream for
spreading the sublayer's output, and a square matrix that mixes the streams
among themselves and is normalized over rows and columns in
``hc_sinkhorn_iters`` rounds. After the sublayer, the streams are mixed and
the output is added to each.

The kernels are those of vLLM v0.28.0 ``model_executor/kernels/mhc/tilelang.py``
that the profiler times (``frontier/profiling/linear_op/deepseek_v4_operators.py``):

- projection (``tf32_hc_prenorm_gemm``): the mixing weights and the sum of
  squares of each row, which stands in for a norm pass over the joined streams;
- sublayer input (``mhc_pre_big_fuse_with_norm_tilelang``): the mixing
  weights' activations and normalization, the sublayer's input as the weighted
  sum of the streams, and that input's norm;
- sublayer output (``mhc_post_tilelang``): the streams mixed by the stream
  matrix, plus the sublayer's output spread by its weights;
- head (``hc_head_fuse_tilelang``): the model's output row from the streams.

The streams and the sublayer's input and output are in the model's own
precision. The projection weights, the mixing weights and the projection's
outputs are single precision. A projection that splits its reduction writes
one partial result per split; one split is counted.
"""

from __future__ import annotations

from frontier.config.precision_type import PrecisionType
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.kernels import RMS_NORM, elementwise
from frontier.operator_work.roofline.work import RooflineWork

# The projection multiplies in TF32; the device registry holds no TF32 rate, so the FP32 rate prices it.
MIXING_PRECISION = PrecisionType.FP32
_MIXING_BYTES = MIXING_PRECISION.bytes_per_element
# vLLM v0.28.0 ``mhc_fused_post_pre_tilelang`` (``use_small_fma``): up to this
# many rows, one kernel spreads the sublayer's output and projects the new streams.
_FUSED_OUTPUT_AND_PROJECTION_MAX_ROWS = 16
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


def _mixing_width(dimensions: OperatorDimensions) -> int:
    streams = _streams(dimensions)
    return (_WEIGHT_VECTORS + streams) * streams


def _projection(
    dimensions: OperatorDimensions,
    rows: int,
    input_width: int,
    *,
    inside_output_kernel: bool = False,
) -> RooflineWork:
    """Mixing weights and sum of squares of ``rows`` input rows of ``input_width`` elements.

    Inside the kernel that writes the new streams, the projection takes them
    from that kernel and launches no kernel of its own.
    """
    mixing_width = _mixing_width(dimensions)
    input_bytes = 0 if inside_output_kernel else rows * input_width * dimensions.activation_bytes
    return RooflineWork(
        arithmetic_operations=_OPERATIONS_PER_WEIGHT_AND_ROW * rows * input_width * (mixing_width + 1),
        bytes_moved=(
            mixing_width * input_width * _MIXING_BYTES
            + input_bytes
            + rows * (mixing_width + 1) * _MIXING_BYTES
        ),
        arithmetic_precision=MIXING_PRECISION,
        launched_kernels=0 if inside_output_kernel else 1,
    )


def _sublayer_input(dimensions: OperatorDimensions, rows: int, *, from_embedding: bool) -> RooflineWork:
    """The sublayer's input from the projection's outputs and the streams, and that input's norm.

    Before the first layer, the kernel reads the embedding row once and writes
    it to every stream.
    """
    streams = _streams(dimensions)
    hidden = dimensions.hidden_size
    joined_width = _joined_width(dimensions)
    activation_elements = joined_width + hidden + (hidden if from_embedding else 0)
    mixing_elements = _mixing_width(dimensions) + 1 + streams + streams**2
    operations = (
        _NORMALIZATION_OPERATIONS_PER_ELEMENT_AND_ROUND * dimensions.model.hc_sinkhorn_iters * streams**2
        + _OPERATIONS_PER_WEIGHT_AND_ROW * joined_width
        + RMS_NORM.operations * hidden
    )
    return RooflineWork(
        arithmetic_operations=rows * operations,
        bytes_moved=(
            rows * (activation_elements * dimensions.activation_bytes + mixing_elements * _MIXING_BYTES)
            + hidden * dimensions.activation_bytes
        ),
        arithmetic_precision=MIXING_PRECISION,
    )


def _sublayer_output(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """New streams: the streams mixed by the stream matrix, plus the sublayer's output by its weights."""
    streams = _streams(dimensions)
    joined_width = _joined_width(dimensions)
    return RooflineWork(
        arithmetic_operations=_OPERATIONS_PER_WEIGHT_AND_ROW * rows * (streams + 1) * joined_width,
        bytes_moved=rows
        * (
            (2 * joined_width + dimensions.hidden_size) * dimensions.activation_bytes
            + (streams + streams**2) * _MIXING_BYTES
        ),
        arithmetic_precision=MIXING_PRECISION,
    )


def dsv4_mhc_first_pre(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """Input of the first layer's attention from the embedding row.

    The projection reads the embedding row against weights summed over the
    streams, since every stream starts as that row.
    """
    return _projection(dimensions, rows, dimensions.hidden_size).followed_by(
        _sublayer_input(dimensions, rows, from_embedding=True)
    )


def dsv4_mhc_between_sublayers(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """Spreading of one sublayer's output over the streams, then the input of the next sublayer."""
    fused = rows <= _FUSED_OUTPUT_AND_PROJECTION_MAX_ROWS
    return (
        _sublayer_output(dimensions, rows)
        .followed_by(
            _projection(dimensions, rows, _joined_width(dimensions), inside_output_kernel=fused)
        )
        .followed_by(_sublayer_input(dimensions, rows, from_embedding=False))
    )


def dsv4_mhc_final_post(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """Spreading of the last sublayer's output over the streams."""
    return _sublayer_output(dimensions, rows)


def dsv4_mhc_head(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    """The model's output row: one projected weight per stream, then the weighted sum of the streams."""
    streams = _streams(dimensions)
    joined_width = _joined_width(dimensions)
    # Per row and stream element: the projection onto the stream weights, the sum of squares and the weighted sum.
    return RooflineWork(
        arithmetic_operations=_OPERATIONS_PER_WEIGHT_AND_ROW * rows * joined_width * (streams + 2),
        bytes_moved=(
            streams * joined_width * _MIXING_BYTES
            + rows * (joined_width + dimensions.hidden_size) * dimensions.activation_bytes
        ),
        arithmetic_precision=MIXING_PRECISION,
    )


def dsv4_final_norm(dimensions: OperatorDimensions, rows: int) -> RooflineWork:
    return elementwise(
        RMS_NORM, dimensions, rows * dimensions.hidden_size, weight_elements=dimensions.hidden_size
    )
