"""Roofline work of the MoE family: gating, routing, shuffling, input quantization and the grouped expert GEMM."""

from __future__ import annotations

import numpy as np

from frontier.operator_work.grouped_gemm import GroupedGEMMLaneWork
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.ffn import GATED_UP_PROJECTION_HALVES
from frontier.operator_work.roofline.kernels import SILU_AND_MUL, linear_projection
from frontier.operator_work.roofline.work import RooflineWork

# Softmax (exponential, accumulate, divide) and one comparison per expert logit.
_ROUTING_OPERATIONS_PER_LOGIT = 4
# Count the rows of each expert, then place each row.
_SHUFFLING_OPERATIONS_PER_ROW = 2
# Each row's expert id is read and its sorted position written.
_SHUFFLING_IDS_PER_ROW = 2
# Track the largest magnitude, scale, round.
_QUANTIZE_OPERATIONS_PER_ELEMENT = 3
# One multiply and one add per weight element and row.
_OPERATIONS_PER_WEIGHT_AND_ROW = 2
# Device kernels per call in the kernel-only profiling tables of vLLM v0.10.2.
_ROUTING_KERNELS = 4
# Counting and placing; selecting an EP lane's rows adds kernels that are not counted.
_SHUFFLING_KERNELS = 2
# First expert product, gated activation, second expert product, sum over a token's experts.
_GROUPED_GEMM_KERNELS = 4


def _routed_expert_id_bytes(dimensions: OperatorDimensions) -> int:
    profile = dimensions.model.get_model_architecture_profile()
    if profile.gathered_topk_ids_dtype is None:
        raise ValueError(
            f"Model architecture profile {profile.profile_id!r} does not declare "
            "gathered_topk_ids_dtype, the integer type of the routed expert ids."
        )
    return np.dtype(profile.gathered_topk_ids_dtype).itemsize


def moe_gating_linear(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """The router's projection onto one logit per expert; its weight is not sharded."""
    return linear_projection(
        dimensions, tokens, dimensions.hidden_size, dimensions.model.num_experts
    )


def moe_gating_routing_topk(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Top-k selection and normalization: reads the logits, writes each token's expert ids and weights."""
    model = dimensions.model
    return RooflineWork(
        arithmetic_operations=_ROUTING_OPERATIONS_PER_LOGIT * tokens * model.num_experts,
        bytes_moved=tokens
        * (
            model.num_experts * dimensions.activation_bytes
            + model.num_experts_per_tok
            * (dimensions.activation_bytes + _routed_expert_id_bytes(dimensions))
        ),
        arithmetic_precision=dimensions.precision,
        launched_kernels=_ROUTING_KERNELS,
    )


def moe_shuffling(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Grouping of the routed rows by expert: reads each row's expert id, writes its sorted position.

    The padding entries and the expert id of each block are not counted.
    """
    routed_rows = tokens * dimensions.model.num_experts_per_tok
    return RooflineWork(
        arithmetic_operations=_SHUFFLING_OPERATIONS_PER_ROW * routed_rows,
        bytes_moved=_SHUFFLING_IDS_PER_ROW * routed_rows * _routed_expert_id_bytes(dimensions),
        arithmetic_precision=dimensions.precision,
        launched_kernels=_SHUFFLING_KERNELS,
    )


def moe_input_quantize(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Quantization of the routed input: reads activations, writes them at the operator's precision."""
    elements = tokens * dimensions.hidden_size
    return RooflineWork(
        arithmetic_operations=_QUANTIZE_OPERATIONS_PER_ELEMENT * elements,
        bytes_moved=elements * (dimensions.activation_bytes + dimensions.weight_bytes),
        arithmetic_precision=dimensions.precision,
    )


def moe_grouped_gemm(dimensions: OperatorDimensions, work: GroupedGEMMLaneWork) -> RooflineWork:
    """One EP lane's expert computation, as vLLM's fused MoE runs it.

    The two expert products compute the padded rows of the lane's own experts
    and read the weights of its experts that received rows. The gated
    activation and the sum over each token's experts run over every routed row
    of the EP domain. Quantizing the product inputs of an FP8 model is not
    counted.
    """
    hidden = dimensions.hidden_size
    width = dimensions.local_ffn_width("moe_grouped_gemm")
    gated_width = GATED_UP_PROJECTION_HALVES * width
    expert_weight_elements = (gated_width + width) * hidden
    domain_tokens = work.domain_routed_rows / dimensions.model.num_experts_per_tok

    product_activation_elements = work.local_padded_rows * (
        hidden + gated_width + width + hidden
    )
    activation_elements = work.domain_routed_rows * (gated_width + width)
    sum_elements = (work.domain_routed_rows + domain_tokens) * hidden
    return RooflineWork(
        arithmetic_operations=(
            _OPERATIONS_PER_WEIGHT_AND_ROW * work.local_padded_rows * expert_weight_elements
            + SILU_AND_MUL.operations * work.domain_routed_rows * width
            + work.domain_routed_rows * hidden
        ),
        bytes_moved=(
            work.active_local_experts * expert_weight_elements * dimensions.weight_bytes
            + (product_activation_elements + activation_elements + sum_elements)
            * dimensions.activation_bytes
        ),
        arithmetic_precision=dimensions.precision,
        launched_kernels=_GROUPED_GEMM_KERNELS,
    )
