"""Roofline work of the MoE family: gating, routing, shuffling and the grouped expert GEMM.

Kernel choices and counts are those of vLLM v0.10.2. A later version is taken to
launch the same kernels; no kernel trace of it backs that. The kernel count of
FP8 experts with block-wise weight scales is read from the vLLM source alone.
"""

from __future__ import annotations

import numpy as np

from frontier.config.precision_type import PrecisionType
from frontier.operator_work.grouped_gemm import LaneRoutedRows
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.ffn import GATED_UP_PROJECTION_HALVES
from frontier.operator_work.roofline.kernels import (
    QUANTIZE_OPERATIONS_PER_ELEMENT,
    SILU_AND_MUL,
    linear_projection,
)
from frontier.operator_work.roofline.work import RooflineWork

# Softmax (exponential, accumulate, divide) and one comparison per expert logit.
_ROUTING_OPERATIONS_PER_LOGIT = 4
# fused_topk writes each routed row's weight as FP32 and its token-expert index as int32.
_ROUTING_WEIGHT_BYTES = np.dtype(np.float32).itemsize
_TOKEN_EXPERT_INDEX_BYTES = np.dtype(np.int32).itemsize
# Count the rows of each expert, then place each row.
_SHUFFLING_OPERATIONS_PER_ROW = 2
# moe_align_block_size writes each routed row's sorted position as int32.
_SORTED_POSITION_BYTES = np.dtype(np.int32).itemsize
# One multiply and one add per weight element and row.
_OPERATIONS_PER_WEIGHT_AND_ROW = 2
# Device kernels per call in the kernel-only profiling tables of vLLM v0.10.2.
_ROUTING_KERNELS = 4
# moe_align_block_size counts and places in one kernel when the domain has fewer
# than 1024 routed rows over at most 64 experts, and in two otherwise.
_SMALL_SHUFFLE_ROUTED_ROWS = 1024
_SMALL_SHUFFLE_EXPERTS = 64
_SMALL_SHUFFLE_KERNELS = 1
_SHUFFLE_KERNELS = 2
# With an expert map, the block expert ids are converted to int64 and then index the map.
_EXPERT_MAP_KERNELS = 2
# First expert product, gated activation, second expert product, sum over a token's experts.
_GROUPED_GEMM_KERNELS = 4
# Dynamic per-tensor FP8 quantization of one product input finds the largest magnitude, then quantizes.
_DYNAMIC_PER_TENSOR_QUANTIZE_KERNELS = 2
# With block-wise weight scales, one kernel finds the largest magnitude of each group of
# input elements and quantizes the group.
_DYNAMIC_PER_GROUP_QUANTIZE_KERNELS = 1
# fused_experts_impl runs the shuffle and the expert computation once per chunk of this many
# tokens, the default of VLLM_FUSED_MOE_CHUNK_SIZE. The work below is that of one chunk.
_FUSED_MOE_CHUNK_TOKENS = 32768


def _routed_expert_id_bytes(dimensions: OperatorDimensions) -> int:
    profile = dimensions.model.get_model_architecture_profile()
    if profile.gathered_topk_ids_dtype is None:
        raise ValueError(
            f"Model architecture profile {profile.profile_id!r} does not declare "
            "gathered_topk_ids_dtype, the integer type of the routed expert ids."
        )
    return np.dtype(profile.gathered_topk_ids_dtype).itemsize


def _require_one_fused_moe_chunk(operator: str, dimensions: OperatorDimensions, rows: LaneRoutedRows) -> None:
    domain_tokens = rows.domain_routed_rows / dimensions.model.num_experts_per_tok
    if domain_tokens > _FUSED_MOE_CHUNK_TOKENS:
        raise ValueError(
            f"{operator} has roofline work for one fused-MoE chunk of at most "
            f"{_FUSED_MOE_CHUNK_TOKENS} tokens; the EP domain has {domain_tokens:g} tokens, "
            "which vLLM v0.10.2 runs as several chunks, each with its own kernels."
        )


def expert_input_quantize_kernels(dimensions: OperatorDimensions) -> int:
    """Kernels that quantize one expert product input; 0 when the products read the activations."""
    if dimensions.arithmetic_precision is dimensions.model.get_default_precision():
        return 0
    quantization = dimensions.model.quantization_config
    if dimensions.precision is PrecisionType.FP8 and quantization.activation_scheme == "dynamic":
        if quantization.weight_block_size is None:
            return _DYNAMIC_PER_TENSOR_QUANTIZE_KERNELS
        return _DYNAMIC_PER_GROUP_QUANTIZE_KERNELS
    raise ValueError(
        f"moe_grouped_gemm has no roofline work for {dimensions.precision.name} experts with "
        f"activation_scheme={quantization.activation_scheme!r}: the vLLM kernels counted are "
        "those of unquantized experts and of FP8 experts with dynamic input scales."
    )


def moe_gating_linear(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """The router's projection onto one logit per expert; its weight is not sharded."""
    return linear_projection(
        dimensions, tokens, dimensions.hidden_size, dimensions.model.num_experts
    )


def moe_gating_routing_topk(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Top-k selection and normalization: reads the logits, writes each routed row's weight, expert id and index."""
    model = dimensions.model
    return RooflineWork(
        arithmetic_operations=_ROUTING_OPERATIONS_PER_LOGIT * tokens * model.num_experts,
        bytes_moved=tokens
        * (
            model.num_experts * dimensions.activation_bytes
            + model.num_experts_per_tok
            * (_ROUTING_WEIGHT_BYTES + _routed_expert_id_bytes(dimensions) + _TOKEN_EXPERT_INDEX_BYTES)
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
        launched_kernels=_ROUTING_KERNELS,
    )


def moe_shuffling(dimensions: OperatorDimensions, rows: LaneRoutedRows) -> RooflineWork:
    """Grouping of the EP domain's routed rows by expert: reads each row's expert id, writes its sorted position.

    The padding entries, the expert id of each block and the expert map lookup
    are not counted.
    """
    _require_one_fused_moe_chunk("moe_shuffling", dimensions, rows)
    routed_rows = rows.domain_routed_rows
    small = (
        routed_rows < _SMALL_SHUFFLE_ROUTED_ROWS
        and dimensions.model.num_experts <= _SMALL_SHUFFLE_EXPERTS
    )
    return RooflineWork(
        arithmetic_operations=_SHUFFLING_OPERATIONS_PER_ROW * routed_rows,
        bytes_moved=routed_rows * (_routed_expert_id_bytes(dimensions) + _SORTED_POSITION_BYTES),
        arithmetic_precision=dimensions.arithmetic_precision,
        launched_kernels=(_SMALL_SHUFFLE_KERNELS if small else _SHUFFLE_KERNELS)
        + (_EXPERT_MAP_KERNELS if rows.expert_parallel_size > 1 else 0),
    )


def moe_grouped_gemm(dimensions: OperatorDimensions, rows: LaneRoutedRows) -> RooflineWork:
    """One EP lane's expert computation, as vLLM's fused MoE runs it.

    The two expert products read the input rows routed to the lane's own
    experts and the weights of its experts that received rows. The second
    product multiplies each of its rows by the row's routing weight. For
    unquantized and FP8 experts, vLLM's Triton kernels write one row per
    routed row of the EP domain, the rows routed to other lanes' experts as
    zeros, and the gated activation and the sum over each token's experts run
    over every routed row of the domain. FP4 experts run through vLLM's Marlin
    kernels, as the H200 profiler times them: the products, the activation and
    the sum skip the rows routed to other lanes' experts. FP8 experts quantize
    both product inputs inside the call, and the products read the quantized
    inputs. FP4 experts are read at their stored size and their products read
    the activations. Padding rows and quantization scales are not counted.
    """
    _require_one_fused_moe_chunk("moe_grouped_gemm", dimensions, rows)
    hidden = dimensions.hidden_size
    width = dimensions.local_ffn_width("moe_grouped_gemm")
    gated_width = GATED_UP_PROJECTION_HALVES * width
    expert_weight_elements = (gated_width + width) * hidden
    domain_tokens = rows.domain_routed_rows / dimensions.model.num_experts_per_tok
    quantize_kernels = expert_input_quantize_kernels(dimensions)
    product_input_bytes = dimensions.weight_bytes if quantize_kernels else dimensions.activation_bytes
    written_rows = (
        rows.local_routed_rows if dimensions.precision is PrecisionType.FP4 else rows.domain_routed_rows
    )

    # The first product's input is the domain's hidden states, the second's the activation output.
    quantized_elements = (domain_tokens * hidden + rows.domain_routed_rows * width) if quantize_kernels else 0
    activation_elements = written_rows * (gated_width + width)
    sum_elements = written_rows * hidden + domain_tokens * hidden
    return RooflineWork(
        arithmetic_operations=(
            _OPERATIONS_PER_WEIGHT_AND_ROW * rows.local_routed_rows * expert_weight_elements
            + rows.local_routed_rows * hidden
            + SILU_AND_MUL.operations * written_rows * width
            + written_rows * hidden
            + QUANTIZE_OPERATIONS_PER_ELEMENT * quantized_elements
        ),
        bytes_moved=(
            rows.active_local_experts * expert_weight_elements * dimensions.weight_bytes
            + rows.local_routed_rows * ((hidden + width) * product_input_bytes + _ROUTING_WEIGHT_BYTES)
            + (written_rows * (gated_width + hidden) + activation_elements + sum_elements)
            * dimensions.activation_bytes
            # Every quantization kernel reads its input; the last writes it at the experts' precision.
            + quantized_elements * (quantize_kernels * dimensions.activation_bytes + dimensions.weight_bytes)
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
        launched_kernels=_GROUPED_GEMM_KERNELS + 2 * quantize_kernels,
    )
