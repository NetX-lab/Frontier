"""Roofline work of the gated delta network family.

A gated delta network layer keeps one fixed-size state per request instead of
a key-value cache: the last inputs of a causal convolution and one recurrent
matrix per value head. Its work therefore follows from the tokens and requests
of the call and never from the context length.

The shapes are those of the model config and of the state layout the memory
planner uses. The split of the work between the three scopes is this module's
reading of the operator names: the projections onto the convolution input and
onto the gate inputs are ``gdn_input_projections``; the convolution, the gates,
the recurrence and the output norm and gate are the core; the projection back
onto the hidden width is ``gdn_output_projection``. The sum over the three
scopes does not depend on that split. No kernel trace of a real run backs the
kernel counts: each step named here counts as one kernel.
"""

from __future__ import annotations

from frontier.attention.gdn.features import GDNBatchFeatures
from frontier.config.precision_type import PrecisionType
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.kernels import (
    RMS_NORM,
    SILU,
    SILU_AND_MUL,
    elementwise,
    linear_projection,
)
from frontier.operator_work.roofline.work import RooflineWork

# The convolution input holds the query, the key and the value; the output gate has the value's width.
_QUERY_AND_KEY = 2
_VALUE_AND_OUTPUT_GATE = 2
# One write strength and one decay per value head.
_GATES_PER_VALUE_HEAD = 2
# One multiply and one add per weight element and token.
_OPERATIONS_PER_TAP = 2
# Per recurrent state element and token: decay, read-out against the key (multiply, add),
# rank-one update (multiply, add) and output against the query (multiply, add).
_RECURRENCE_OPERATIONS_PER_STATE_ELEMENT = 7
# The recurrent state is kept in single precision whatever the model's precision,
# as the four bytes per element of its state layout say.
RECURRENT_STATE_PRECISION = PrecisionType.FP32


def _state_layout(dimensions: OperatorDimensions):
    return dimensions.model.get_gdn_config().get_state_layout(
        tensor_parallel_size=dimensions.tensor_parallel_size
    )


def _local_key_width(dimensions: OperatorDimensions) -> int:
    return dimensions.model.get_gdn_config().key_dim // dimensions.tensor_parallel_size


def _local_value_width(dimensions: OperatorDimensions) -> int:
    return dimensions.model.get_gdn_config().value_dim // dimensions.tensor_parallel_size


def gdn_input_projections(dimensions: OperatorDimensions, features: GDNBatchFeatures) -> RooflineWork:
    """Projections of the hidden states onto the convolution input with the output gate, and onto the gate inputs."""
    tokens = features.batch_num_tokens
    local_value_heads = _state_layout(dimensions).recurrent_state_shape[0]
    return linear_projection(
        dimensions,
        tokens,
        dimensions.hidden_size,
        _QUERY_AND_KEY * _local_key_width(dimensions)
        + _VALUE_AND_OUTPUT_GATE * _local_value_width(dimensions),
    ).followed_by(
        linear_projection(
            dimensions, tokens, dimensions.hidden_size, _GATES_PER_VALUE_HEAD * local_value_heads
        )
    )


def _recurrence(dimensions: OperatorDimensions, features: GDNBatchFeatures) -> RooflineWork:
    """The delta rule over each request's recurrent state, one step per token.

    A request's state is read once when it has one and written once: between
    the tokens of a call it is taken to stay on the device's caches. Each token
    reads its query, key and value and writes its output.
    """
    layout = _state_layout(dimensions)
    state_bytes = layout.recurrent_state_elements * layout.recurrent_bytes_per_element
    token_elements = _QUERY_AND_KEY * _local_key_width(dimensions) + 2 * _local_value_width(dimensions)
    return RooflineWork(
        arithmetic_operations=(
            _RECURRENCE_OPERATIONS_PER_STATE_ELEMENT
            * features.batch_num_tokens
            * layout.recurrent_state_elements
        ),
        bytes_moved=(
            (features.num_stateful_requests + features.batch_size) * state_bytes
            + features.batch_num_tokens * token_elements * dimensions.activation_bytes
        ),
        arithmetic_precision=RECURRENT_STATE_PRECISION,
    )


def _causal_convolution(dimensions: OperatorDimensions, features: GDNBatchFeatures) -> RooflineWork:
    """Depthwise convolution over each token and the request's last inputs, which are its convolution state."""
    layout = _state_layout(dimensions)
    kernel_size = dimensions.model.get_gdn_config().conv_kernel_size
    local_width = layout.conv_state_shape[1]
    tokens = features.batch_num_tokens
    state_bytes = layout.conv_state_elements * layout.conv_bytes_per_element
    return RooflineWork(
        arithmetic_operations=_OPERATIONS_PER_TAP * kernel_size * tokens * local_width,
        bytes_moved=(
            kernel_size * local_width * dimensions.weight_bytes
            + 2 * tokens * local_width * dimensions.activation_bytes
            + (features.num_stateful_requests + features.batch_size) * state_bytes
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def gdn_core(dimensions: OperatorDimensions, features: GDNBatchFeatures) -> RooflineWork:
    """The layer between its projections, for a prefill or a decode call.

    The two phases differ only in their counts: a decode call has one token
    per request and every request has a state to read.
    """
    tokens = features.batch_num_tokens
    local_key_width = _local_key_width(dimensions)
    local_value_width = _local_value_width(dimensions)
    layout = _state_layout(dimensions)
    # The recurrence dominates the arithmetic and sets the scope's precision.
    return (
        _recurrence(dimensions, features)
        .followed_by(_causal_convolution(dimensions, features))
        .followed_by(elementwise(SILU, dimensions, tokens * layout.conv_state_shape[1]))
        # Query and key are normalized before the recurrence.
        .followed_by(elementwise(RMS_NORM, dimensions, tokens * _QUERY_AND_KEY * local_key_width))
        .followed_by(
            elementwise(
                SILU, dimensions, tokens * _GATES_PER_VALUE_HEAD * layout.recurrent_state_shape[0]
            )
        )
        .followed_by(elementwise(RMS_NORM, dimensions, tokens * local_value_width))
        .followed_by(elementwise(SILU_AND_MUL, dimensions, tokens * local_value_width))
    )


def gdn_output_projection(dimensions: OperatorDimensions, features: GDNBatchFeatures) -> RooflineWork:
    return linear_projection(
        dimensions, features.batch_num_tokens, _local_value_width(dimensions), dimensions.hidden_size
    )
