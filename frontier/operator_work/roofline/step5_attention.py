"""Roofline work of the Step5 attention family.

A Step5 layer is one of two kinds. A sliding-window layer attends over the
last ``sliding_window`` tokens. A sparse layer keeps one summary row per
region of ``region_block_size`` tokens, scores the regions of a request's
history with an indexer, selects up to ``topk`` of them per query and attends
over the tokens of the selected regions and of the current one.

The layer metadata names the scopes of one attention call and the steps each
scope covers, and holds the per-rank weight shape and the precisions of every
projection. A scope's projections are priced from those shapes. The summary
update, the extent of the region scores and the region selection follow the
Step5 kernels of ``vllm/models/step5/nvidia/ops``. What each other step
computes is this module's reading of its name and shapes.

Not followed, each of which makes a real call do other work than counted:

- Each scope counts as one kernel; no kernel trace of a real run backs that.
- Cache rows are counted in the model's precision, whatever cache format the
  run selects.
- A decode step that prepares the query, the keys and the index inputs in one
  fused kernel is priced as the separate passes of its steps.
- A prefill call that attends over the cached keys in place is still charged
  the copy of the keys into one buffer.
- The scoring kernel runs over a fixed number of index heads; the heads beyond
  the rank's own are padding and are not counted.
- A query attends to the tokens of its current region up to itself; the whole
  current region is counted, at most ``region_block_size - 1`` tokens too many.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import reduce
from typing import Iterable

from frontier.attention.step5 import Step5AttentionWorkload, Step5LayerMetadata, Step5Projection
from frontier.config.precision_type import PrecisionType
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.kernels import (
    ATTENTION_OPERATIONS_PER_PAIR_AND_ELEMENT,
    COPY,
    LAYER_NORM,
    QUANTIZE_OPERATIONS_PER_ELEMENT,
    RMS_NORM,
    ROTARY_EMBEDDING,
    SILU,
    elementwise,
)
from frontier.operator_work.roofline.work import RooflineWork

# One multiply and one add per weight element and row.
_OPERATIONS_PER_WEIGHT_AND_ROW = 2
# A key row and a value row per cached token and key head.
_KEYS_AND_VALUES = 2
# The attention kernel reads the query heads and writes an output of the same width.
_QUERY_AND_OUTPUT = 2
# A region summary is stored as FP8 elements.
_SUMMARY_BYTES = PrecisionType.FP8.bytes_per_element
# The sums of an open region are single precision, as are the region scores.
_OPEN_REGION_SUM_BYTES = 4
_SCORE_BYTES = 4
# Step5 ``ops/sparse_indexer.py`` ``select_regions``: the top-k kernel writes 32-bit region
# indices; the rows handed to the attention are 64-bit and end with the current region.
_TOPK_INDEX_BYTES = 4
_SELECTED_REGION_INDEX_BYTES = 8
# Step5 ``ops/sparse_indexer_scores.py``: a single-token step scores each request's regions up
# to its current one, in tiles of this many regions.
_SINGLE_TOKEN_SCORE_TILE_REGIONS = 128
# An open region keeps a weighted sum and the sum of the weights.
_OPEN_REGION_SUMS = 2
# The summary update reads each token's index key and its ``index_z`` row of the same width.
_INDEX_KEY_AND_Z = 2
# Per summary element and token: weight the element, add it, add the weight.
_SUMMARY_OPERATIONS_PER_ELEMENT_AND_TOKEN = 3
# Per index head and region: a multiply and an add per element for the score,
# then the head's weight and the sum over heads.
_INDEX_OPERATIONS_PER_ELEMENT = 2
_INDEX_OPERATIONS_PER_HEAD = 2
# A scope's projection steps are priced together as the scope's packed product.
# Reading key rows in place is the read the attention step counts.
_STEPS_PRICED_WITH_ANOTHER = frozenset(
    {
        "q_projection",
        "k_projection",
        "v_projection",
        "index_q_projection",
        "index_k_projection",
        "index_z_projection",
        "gate_projection",
        "index_weight_projection",
        "output_projection",
        "paged_kv_read",
    }
)


@dataclass(frozen=True)
class Step5AttentionWork:
    """One scope of one attention call: the layer's shapes, the call's token extents and the scope's steps."""

    metadata: Step5LayerMetadata
    workload: Step5AttentionWorkload
    scope: str
    steps: tuple[str, ...]

    @property
    def rows(self) -> int:
        """Rows the call runs over, padding included."""
        return self.workload.physical_query_rows

    @property
    def tokens(self) -> int:
        """Rows of real tokens."""
        return self.workload.valid_tokens

    @property
    def query_width(self) -> int:
        geometry = self.metadata.geometry
        return geometry.local_q_heads * geometry.head_dim

    @property
    def key_width(self) -> int:
        """Elements of one token's key heads on this rank; the value heads have the same width."""
        geometry = self.metadata.geometry
        return geometry.local_kv_heads * geometry.head_dim

    @property
    def index_query_width(self) -> int:
        geometry = self.metadata.geometry
        return geometry.local_index_q_heads * geometry.proxy_dim

    @property
    def index_key_width(self) -> int:
        geometry = self.metadata.geometry
        return geometry.local_index_k_heads * geometry.proxy_dim

    @property
    def scored_regions_per_request(self) -> tuple[int, ...]:
        """Regions the indexer scores for one query token of each request.

        A single-token step scores a request's regions up to its current one,
        in whole tiles and at most the extent of the block table. A longer
        call scores the same extent for every request.
        """
        workload = self.workload
        if not workload.is_single_token_step:
            return (workload.score_regions,) * len(workload.query_lengths)
        tile = _SINGLE_TOKEN_SCORE_TILE_REGIONS
        return tuple(
            min(
                -(-((sequence_tokens - 1) // workload.region_tokens + 1) // tile) * tile,
                workload.score_regions,
            )
            for sequence_tokens in workload.sequence_lengths
        )

    @property
    def region_scores(self) -> int:
        """Scores the indexer computes: one per real query token and scored region."""
        return sum(
            query_tokens * regions
            for query_tokens, regions in zip(
                self.workload.query_lengths, self.scored_regions_per_request
            )
        )

    @property
    def scored_summary_elements(self) -> int:
        """Elements of the summary rows the indexer scores; a row is read once for all queries of its request."""
        return sum(self.scored_regions_per_request) * self.metadata.geometry.proxy_dim

    @property
    def touched_regions(self) -> int:
        """Regions the call's real tokens fall into, the open region a request continues included."""
        region_tokens = self.workload.region_tokens
        return sum(
            (sequence_tokens - 1) // region_tokens
            - (sequence_tokens - query_tokens) // region_tokens
            + 1
            for query_tokens, sequence_tokens in zip(
                self.workload.query_lengths, self.workload.sequence_lengths
            )
        )


def _projection(projection: Step5Projection, rows: int) -> RooflineWork:
    out_features, in_features = projection.rank_weight_shape
    return RooflineWork(
        arithmetic_operations=_OPERATIONS_PER_WEIGHT_AND_ROW * rows * in_features * out_features,
        bytes_moved=(
            in_features * out_features * projection.weight_precision.bytes_per_element
            + rows
            * (
                in_features * projection.input_precision.bytes_per_element
                + out_features * projection.output_precision.bytes_per_element
            )
        ),
        arithmetic_precision=projection.weight_precision,
    )


def _qk_norm(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    return elementwise(RMS_NORM, dimensions, work.rows * (work.query_width + work.key_width))


def _main_rope(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    geometry = work.metadata.geometry
    rotated_heads = geometry.local_q_heads + geometry.local_kv_heads
    return elementwise(
        ROTARY_EMBEDDING, dimensions, work.rows * rotated_heads * work.metadata.rotary_dim
    )


def _raw_kv_write(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    """Only the rows of real tokens are written to the cache."""
    return elementwise(COPY, dimensions, work.tokens * _KEYS_AND_VALUES * work.key_width)


def _index_q_norm(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    return elementwise(RMS_NORM, dimensions, work.rows * work.index_query_width)


def _index_k_norm(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    """The model validation admits only a layer norm for the index keys."""
    return elementwise(LAYER_NORM, dimensions, work.rows * work.index_key_width)


def _index_rope(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    geometry = work.metadata.geometry
    rotated_heads = geometry.local_index_q_heads + geometry.local_index_k_heads
    rotary_dim = dimensions.model.sparse_config["sparse_indexer_rope_dim"]
    return elementwise(ROTARY_EMBEDDING, dimensions, work.rows * rotated_heads * rotary_dim)


def _index_q_fp8_conversion(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    elements = work.rows * work.index_query_width
    return RooflineWork(
        arithmetic_operations=QUANTIZE_OPERATIONS_PER_ELEMENT * elements,
        bytes_moved=elements
        * (
            dimensions.activation_bytes
            + work.metadata.indexer_query_precision.bytes_per_element
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def _index_weight_scaling(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    """One multiply of each index head's weight."""
    weights = work.rows * work.metadata.geometry.local_index_q_heads
    return RooflineWork(
        arithmetic_operations=weights,
        bytes_moved=2 * weights * work.metadata.indexer_weight_precision.bytes_per_element,
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def _summary_update(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    """Each real token joins the sums of its region with its index key and its ``index_z`` row.

    Every region the call touches reads its sums, writes them back and writes
    its mean as one summary row: a decode token does all three, and a prefill
    call keeps a region's sums in a temporary of about their size between its
    tokens.
    """
    proxy_dim = work.metadata.geometry.proxy_dim
    regions = work.touched_regions
    return RooflineWork(
        arithmetic_operations=(
            _SUMMARY_OPERATIONS_PER_ELEMENT_AND_TOKEN * work.tokens * proxy_dim
            + regions * (1 + QUANTIZE_OPERATIONS_PER_ELEMENT) * proxy_dim
        ),
        bytes_moved=(
            _INDEX_KEY_AND_Z * work.tokens * work.index_key_width * dimensions.activation_bytes
            # A touched region's sums are read and written back.
            + 2 * regions * _OPEN_REGION_SUMS * proxy_dim * _OPEN_REGION_SUM_BYTES
            + regions * proxy_dim * _SUMMARY_BYTES
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def _summary_packing(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    """Copy of the scored summary rows next to each other."""
    return RooflineWork(
        arithmetic_operations=0,
        bytes_moved=2 * work.scored_summary_elements * _SUMMARY_BYTES,
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def _selector_scoring(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    """Score of every scored region for each real query token, summed over the index heads."""
    geometry = work.metadata.geometry
    return RooflineWork(
        arithmetic_operations=work.region_scores
        * geometry.local_index_q_heads
        * (_INDEX_OPERATIONS_PER_ELEMENT * geometry.proxy_dim + _INDEX_OPERATIONS_PER_HEAD),
        bytes_moved=(
            work.scored_summary_elements * _SUMMARY_BYTES
            + work.rows
            * work.index_query_width
            * work.metadata.indexer_query_precision.bytes_per_element
            + work.region_scores * _SCORE_BYTES
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def _historical_region_selection(
    dimensions: OperatorDimensions, work: Step5AttentionWork
) -> RooflineWork:
    """Selection of each query's regions: one comparison per score.

    The top-k kernel writes the kept region indices, which are read again into
    the rows handed to the attention. When no more regions are scored than the
    indexer keeps, every region is selected and no score is read.
    """
    workload = work.workload
    kept_regions = min(workload.topk_regions, workload.score_regions)
    selected_bytes = work.tokens * (kept_regions + 1) * _SELECTED_REGION_INDEX_BYTES
    if workload.score_regions <= workload.topk_regions:
        return RooflineWork(
            arithmetic_operations=0,
            bytes_moved=selected_bytes,
            arithmetic_precision=dimensions.arithmetic_precision,
        )
    return RooflineWork(
        arithmetic_operations=work.region_scores,
        bytes_moved=(
            work.region_scores * _SCORE_BYTES
            + 2 * work.tokens * kept_regions * _TOPK_INDEX_BYTES
            + selected_bytes
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def _capped_causal_pairs(query_tokens: int, sequence_tokens: int, key_cap: int) -> int:
    """Query-key pairs of a sequence's last ``query_tokens`` tokens, each attending to at most ``key_cap`` tokens up to itself."""

    def pairs_of_first(tokens: int) -> int:
        uncapped = min(tokens, key_cap)
        return uncapped * (uncapped + 1) // 2 + (tokens - uncapped) * key_cap

    return pairs_of_first(sequence_tokens) - pairs_of_first(sequence_tokens - query_tokens)


def _selected_region_key_caps(work: Step5AttentionWork) -> list[int]:
    """Tokens of the regions one query of each request can select, the current region included."""
    return [
        regions * work.workload.region_tokens for regions in work.workload.selected_region_bounds
    ]


def _key_rows_read(work: Step5AttentionWork, key_caps: Iterable[int]) -> int:
    """Upper bound of the cached tokens the call reads: a token is read once for all queries of its request."""
    return sum(
        min(sequence_tokens, query_tokens + key_cap - 1)
        for query_tokens, sequence_tokens, key_cap in zip(
            work.workload.query_lengths, work.workload.sequence_lengths, key_caps
        )
    )


def _attention(
    dimensions: OperatorDimensions, work: Step5AttentionWork, key_caps: list[int]
) -> RooflineWork:
    """The arithmetic follows the query-key pairs and the bytes the cached tokens read."""
    pairs = sum(
        _capped_causal_pairs(query_tokens, sequence_tokens, key_cap)
        for query_tokens, sequence_tokens, key_cap in zip(
            work.workload.query_lengths, work.workload.sequence_lengths, key_caps
        )
    )
    return RooflineWork(
        arithmetic_operations=ATTENTION_OPERATIONS_PER_PAIR_AND_ELEMENT * pairs * work.query_width,
        bytes_moved=(
            _KEYS_AND_VALUES * _key_rows_read(work, key_caps) * work.key_width
            + _QUERY_AND_OUTPUT * work.rows * work.query_width
        )
        * dimensions.activation_bytes,
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def _sliding_window_attention(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    key_caps = [dimensions.model.sliding_window] * len(work.workload.query_lengths)
    return _attention(dimensions, work, key_caps)


def _sparse_gqa(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    return _attention(dimensions, work, _selected_region_key_caps(work))


def _kv_staging_or_gather(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    """Copy of the key and value rows the sparse attention reads into one contiguous buffer."""
    key_rows = _key_rows_read(work, _selected_region_key_caps(work))
    return elementwise(COPY, dimensions, _KEYS_AND_VALUES * key_rows * work.key_width)


def _headwise_sigmoid_gate(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    """One gate value per query head: its sigmoid, then a multiply of each output element."""
    gates = work.rows * work.metadata.geometry.local_q_heads
    elements = work.rows * work.query_width
    return RooflineWork(
        arithmetic_operations=SILU.operations * gates + elements,
        bytes_moved=(gates + 2 * elements) * dimensions.activation_bytes,
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def _output_zero_fill(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    """A call without requests writes a zero attention output."""
    return RooflineWork(
        arithmetic_operations=0,
        bytes_moved=work.rows * work.query_width * dimensions.activation_bytes,
        arithmetic_precision=dimensions.arithmetic_precision,
    )


_STEP_WORK = {
    "qk_norm": _qk_norm,
    "main_rope": _main_rope,
    "raw_kv_write": _raw_kv_write,
    "index_q_norm": _index_q_norm,
    "index_k_norm": _index_k_norm,
    "index_rope": _index_rope,
    "index_q_fp8_conversion": _index_q_fp8_conversion,
    "index_weight_scaling": _index_weight_scaling,
    "summary_update": _summary_update,
    "summary_packing": _summary_packing,
    "selector_scoring": _selector_scoring,
    "historical_region_selection": _historical_region_selection,
    "kv_staging_or_gather": _kv_staging_or_gather,
    "sparse_gqa": _sparse_gqa,
    "sliding_window_attention": _sliding_window_attention,
    "headwise_sigmoid_gate": _headwise_sigmoid_gate,
    "output_zero_fill": _output_zero_fill,
}


def step5_attention_scope(dimensions: OperatorDimensions, work: Step5AttentionWork) -> RooflineWork:
    """Work of one scope: its projections, each as one product over all rows, then its other steps."""
    parts = [
        _projection(projection, work.rows)
        for projection in work.metadata.projections
        if projection.operator_name == work.scope
    ]
    parts += [
        _STEP_WORK[step](dimensions, work)
        for step in work.steps
        if step not in _STEPS_PRICED_WITH_ANOTHER
    ]
    return replace(reduce(RooflineWork.followed_by, parts), launched_kernels=1)
