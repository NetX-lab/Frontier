"""Roofline work of the gated delta network family.

A gated delta network layer keeps one fixed-size state per request instead of
a key-value cache: the last inputs of a causal convolution and one recurrent
matrix per value head. Its work therefore follows from the tokens and requests
of the call and never from the context length.

The shapes are those of the model config and of the state layout the memory
planner uses. The three scopes are the three parts of the vLLM v0.28.0 layer
(``vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py``): the
projections onto the convolution input and onto the gate inputs are
``gdn_input_projections``; the convolution and the recurrence are the core;
the gated norm of the core output and the projection back onto the hidden
width are ``gdn_output_projection``.

The core is priced as the two kernels of a decode step: a convolution that
applies its activation, and a recurrence that normalizes the query and the
key and computes the gates itself. A prefill call runs a chunked recurrence
with separate normalization and gate passes, which this estimate does not
follow. No kernel trace of a real run backs the kernel counts.
"""

from __future__ import annotations

from frontier.attention.gdn.features import GDNBatchFeatures
from frontier.config.precision_type import PrecisionType
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.kernels import (
    RMS_NORM,
    SILU,
    SILU_AND_MUL,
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
# Square, accumulate, scale by the reciprocal root.
_L2_NORM_OPERATIONS_PER_ELEMENT = 3
# Decay: add the bias, softplus, exponential of the learned rate, multiply. Write strength: sigmoid.
_GATE_OPERATIONS_PER_VALUE_HEAD = 5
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
    reads its query, key, value and gate inputs and writes its output. The
    kernel normalizes the query and the key and computes the two gates of each
    value head before the update.
    """
    layout = _state_layout(dimensions)
    tokens = features.batch_num_tokens
    local_value_heads = layout.recurrent_state_shape[0]
    query_and_key_elements = _QUERY_AND_KEY * _local_key_width(dimensions)
    state_bytes = layout.recurrent_state_elements * layout.recurrent_bytes_per_element
    token_elements = (
        query_and_key_elements
        + 2 * _local_value_width(dimensions)
        + _GATES_PER_VALUE_HEAD * local_value_heads
    )
    return RooflineWork(
        arithmetic_operations=tokens
        * (
            _RECURRENCE_OPERATIONS_PER_STATE_ELEMENT * layout.recurrent_state_elements
            + _L2_NORM_OPERATIONS_PER_ELEMENT * query_and_key_elements
            + _GATE_OPERATIONS_PER_VALUE_HEAD * local_value_heads
        ),
        bytes_moved=(
            (features.num_stateful_requests + features.batch_size) * state_bytes
            + tokens * token_elements * dimensions.activation_bytes
        ),
        arithmetic_precision=RECURRENT_STATE_PRECISION,
    )


def _causal_convolution(dimensions: OperatorDimensions, features: GDNBatchFeatures) -> RooflineWork:
    """Depthwise convolution over each token and the request's last inputs, which are its convolution state.

    The kernel applies the activation to each output element before it writes it.
    """
    layout = _state_layout(dimensions)
    kernel_size = dimensions.model.get_gdn_config().conv_kernel_size
    local_width = layout.conv_state_shape[1]
    tokens = features.batch_num_tokens
    state_bytes = layout.conv_state_elements * layout.conv_bytes_per_element
    return RooflineWork(
        arithmetic_operations=(_OPERATIONS_PER_TAP * kernel_size + SILU.operations)
        * tokens
        * local_width,
        bytes_moved=(
            kernel_size * local_width * dimensions.weight_bytes
            + 2 * tokens * local_width * dimensions.activation_bytes
            + (features.num_stateful_requests + features.batch_size) * state_bytes
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def gdn_core(dimensions: OperatorDimensions, features: GDNBatchFeatures) -> RooflineWork:
    """The convolution and the recurrence, for a prefill or a decode call.

    The two phases differ only in their counts: a decode call has one token
    per request and every request has a state to read.
    """
    # The recurrence dominates the arithmetic and sets the scope's precision.
    return _recurrence(dimensions, features).followed_by(_causal_convolution(dimensions, features))


def _gated_output_norm(dimensions: OperatorDimensions, features: GDNBatchFeatures) -> RooflineWork:
    """Norm of the core output times the activated output gate, in one pass.

    The norm weight has the width of one value head and is not quantized.
    """
    elements = features.batch_num_tokens * _local_value_width(dimensions)
    return RooflineWork(
        arithmetic_operations=(RMS_NORM.operations + SILU_AND_MUL.operations) * elements,
        bytes_moved=(
            (SILU_AND_MUL.reads + SILU_AND_MUL.writes) * elements
            + dimensions.model.get_gdn_config().value_head_dim
        )
        * dimensions.activation_bytes,
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def gdn_output_projection(dimensions: OperatorDimensions, features: GDNBatchFeatures) -> RooflineWork:
    """The gated norm of the core output and its projection back onto the hidden width."""
    return linear_projection(
        dimensions, features.batch_num_tokens, _local_value_width(dimensions), dimensions.hidden_size
    ).followed_by(_gated_output_norm(dimensions, features))
