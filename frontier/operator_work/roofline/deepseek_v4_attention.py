"""Roofline work of the DeepSeek-V4 attention family.

A DeepSeek-V4 layer attends over a sliding window of recent tokens and, in its
two compressed variants, over rows that pool every ``compress_ratio`` tokens
into one. The ``csa`` variant picks the compressed rows of each query with an
indexer; the ``hca`` variant attends over all of them.

The tensor shapes are those of the attention workload builder and the cache
row sizes those of the memory planner. What each scope computes follows the
vLLM v0.28.0 kernels of ``vllm/models/deepseek_v4``.

A scope counts the kernels vLLM launches for it where the source fixes that
number: two for an FP8 projection and for the compress-store of 512-element
rows without window overlap, one otherwise. The H200 tables record more
kernels than that for sparse attention (2 to 5), for the top-k selection (2)
and for the compressor and index-weight projections of a decode step (2), so
a per-kernel time above zero is under-counted in those scopes. The
tile-schedule planner and the read of the selected row indices are not
counted.
"""

from __future__ import annotations

from dataclasses import dataclass

from frontier.attention.deepseek_v4 import (
    deepseek_v4_compressor_overlap,
    deepseek_v4_padded_q_heads,
)
from frontier.attention.dsv4_features import PHASE_DUMMY, DeepSeekV4BatchFeatures
from frontier.attention.families import (
    deepseek_v4_index_cache_row_bytes,
    deepseek_v4_main_cache_row_bytes,
)
from frontier.config.precision_type import PrecisionType
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.kernels import (
    ATTENTION_OPERATIONS_PER_PAIR_AND_ELEMENT,
    QUANTIZE_OPERATIONS_PER_ELEMENT,
    RMS_NORM,
    ROTARY_EMBEDDING,
    elementwise,
    linear_projection,
)
from frontier.operator_work.roofline.work import RooflineWork

# The attention output and the index query are passed on as FP8 elements.
_QUANTIZED_ACTIVATION_BYTES = PrecisionType.FP8.bytes_per_element
# Index scores are single precision and selected row indices 32-bit integers.
_SCORE_BYTES = 4
_ROW_INDEX_BYTES = 4
# One multiply and one add per weight element and row.
_OPERATIONS_PER_WEIGHT_AND_ROW = 2
# The compressor projects each token onto the pooled values and their pooling scores.
_VALUES_AND_SCORES = 2
# vLLM v0.28.0 ``deepseek_v4/attention.py``: the compressor projections run as
# ``torch.mm(..., out_dtype=torch.float32)``, and ``save_partial_states`` reads that output.
_COMPRESSOR_PROJECTION_OUTPUT_BYTES = PrecisionType.FP32.bytes_per_element
# Per pooled value and score pair: exponential, accumulate, divide, multiply, add.
_POOL_OPERATIONS_PER_ELEMENT_PAIR = 5
# Per index head and compressed row: a multiply and an add per element for the
# score, then the head's weight and the sum over heads.
_INDEX_OPERATIONS_PER_ELEMENT = 2
_INDEX_OPERATIONS_PER_HEAD = 2
# vLLM v0.28.0 ``deepseek_v4/common/ops/fused_indexer_q.py``: the query preparation folds three
# scale factors into the weight of each index head.
_INDEX_WEIGHT_FOLD_OPERATIONS = 3
# vLLM v0.28.0 ``deepseek_v4/compressor.py``: a compressor with 512-element rows and no window
# overlap stores the windows completed by prefill tokens and by decode tokens in two kernels.
_TWO_KERNEL_STORE_ROW_WIDTH = 512


@dataclass(frozen=True)
class DeepSeekV4AttentionWork:
    """Work counts of one attention call of a layer with the given compression ratio.

    ``compress_ratio`` is 1 for an uncompressed layer.
    """

    features: DeepSeekV4BatchFeatures
    compress_ratio: int

    @property
    def rows(self) -> int:
        """Rows the call runs over, padding included."""
        return self.features.values["padded_rows"]

    def count(self, name: str) -> int:
        """A request count of the call; zero in a request-free dummy forward."""
        if self.features.phase == PHASE_DUMMY:
            return 0
        return self.features.values[name]

    def window_cache_rows(self, sliding_window: int) -> int:
        """Window rows the call reads: each request's query tokens and the cached tokens its first query reaches back to."""
        return sum(
            query + min(context, sliding_window - 1)
            for query, context in self.features.query_and_context_lengths
        )

    @property
    def compressed_cache_rows(self) -> int:
        """Compressed rows the requests hold after the call; an uncompressed layer has none."""
        if self.compress_ratio == 1:
            return 0
        return sum(
            (context + query) // self.compress_ratio
            for query, context in self.features.query_and_context_lengths
        )


@dataclass(frozen=True)
class _CompressedRows:
    """Element width, cache bytes and rotary part of the rows one compressor stores."""

    width: int
    cache_bytes: int
    rotary_width: int


def _main_rows(dimensions: OperatorDimensions) -> _CompressedRows:
    model = dimensions.model
    return _CompressedRows(
        model.get_head_dim(), deepseek_v4_main_cache_row_bytes(model), model.qk_rope_head_dim
    )


def _index_rows(dimensions: OperatorDimensions) -> _CompressedRows:
    model = dimensions.model
    return _CompressedRows(
        model.index_head_dim, deepseek_v4_index_cache_row_bytes(model), model.qk_rope_head_dim
    )


def _local_heads(dimensions: OperatorDimensions) -> int:
    return dimensions.model.num_q_heads // dimensions.tensor_parallel_size


def _local_query_width(dimensions: OperatorDimensions) -> int:
    return _local_heads(dimensions) * dimensions.model.get_head_dim()


def _padded_query_width(dimensions: OperatorDimensions) -> int:
    """The attention kernel runs over a fixed number of query heads; the heads beyond the rank's own are padding."""
    return deepseek_v4_padded_q_heads(_local_heads(dimensions)) * dimensions.model.get_head_dim()


def _index_query_width(dimensions: OperatorDimensions) -> int:
    return dimensions.model.index_n_heads * dimensions.model.index_head_dim


def dsv4_fused_qkv_projection(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    """One product onto the low-rank query and the single key-value head."""
    model = dimensions.model
    return linear_projection(
        dimensions, work.rows, dimensions.hidden_size, model.q_lora_rank + model.get_head_dim()
    )


def dsv4_fused_qkv_rmsnorm(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    """Norm of the low-rank query and of the key-value head, each with its own weight vector."""
    width = dimensions.model.q_lora_rank + dimensions.model.get_head_dim()
    return elementwise(RMS_NORM, dimensions, work.rows * width, weight_elements=width)


def dsv4_q_projection(dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork) -> RooflineWork:
    return linear_projection(
        dimensions, work.rows, dimensions.model.q_lora_rank, _local_query_width(dimensions)
    )


def dsv4_fused_q_kv_prepare(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    """Norm and rotation of the query heads, and the rotated, quantized key-value row into the cache.

    Only the rows of real tokens are written to the cache.
    """
    model = dimensions.model
    head = model.get_head_dim()
    rows = work.rows
    return RooflineWork(
        arithmetic_operations=rows
        * (
            RMS_NORM.operations * _local_query_width(dimensions)
            + ROTARY_EMBEDDING.operations * (_local_heads(dimensions) + 1) * model.qk_rope_head_dim
            + QUANTIZE_OPERATIONS_PER_ELEMENT * head
        ),
        bytes_moved=(
            rows
            * (_local_query_width(dimensions) + _padded_query_width(dimensions) + head)
            * dimensions.activation_bytes
            + work.count("num_query_tokens") * deepseek_v4_main_cache_row_bytes(model)
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def dsv4_sparse_attention(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    """Attention of each query over its window and over its selected compressed rows.

    The arithmetic follows the query-key pairs. A cache row is read once
    however many queries attend to it: the window rows read are each request's
    window span. The compressed rows read are at most the selected pairs and
    at most the requests' compressed histories; which rows the selections of a
    request share is unknown.
    """
    model = dimensions.model
    window_pairs = work.count("sum_swa_key_pairs")
    selected_pairs = work.count("sum_selected_key_pairs")
    window_rows = work.window_cache_rows(model.sliding_window)
    compressed_rows = min(selected_pairs, work.compressed_cache_rows)
    padded_width = _padded_query_width(dimensions)
    return RooflineWork(
        arithmetic_operations=ATTENTION_OPERATIONS_PER_PAIR_AND_ELEMENT
        * (window_pairs + selected_pairs)
        * padded_width,
        bytes_moved=(
            (window_rows + compressed_rows) * deepseek_v4_main_cache_row_bytes(model)
            + 2 * work.rows * padded_width * dimensions.activation_bytes
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def dsv4_output_inv_rope_quant(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    """Inverse rotation of the attention output and its quantization for the grouped projection."""
    model = dimensions.model
    local_width = _local_query_width(dimensions)
    return RooflineWork(
        arithmetic_operations=work.rows
        * (
            ROTARY_EMBEDDING.operations * _local_heads(dimensions) * model.qk_rope_head_dim
            + QUANTIZE_OPERATIONS_PER_ELEMENT * local_width
        ),
        bytes_moved=work.rows
        * local_width
        * (dimensions.activation_bytes + _QUANTIZED_ACTIVATION_BYTES),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def dsv4_grouped_output_projection(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    """One low-rank projection per group of heads; a rank holds its share of the groups."""
    model = dimensions.model
    local_groups = model.o_groups // dimensions.tensor_parallel_size
    group_width = model.num_q_heads // model.o_groups * model.get_head_dim()
    weight_elements = local_groups * group_width * model.o_lora_rank
    return RooflineWork(
        arithmetic_operations=_OPERATIONS_PER_WEIGHT_AND_ROW * work.rows * weight_elements,
        bytes_moved=(
            weight_elements * dimensions.weight_bytes
            + work.rows
            * local_groups
            * (
                group_width * _QUANTIZED_ACTIVATION_BYTES
                + model.o_lora_rank * dimensions.activation_bytes
            )
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def dsv4_output_projection(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    model = dimensions.model
    local_groups = model.o_groups // dimensions.tensor_parallel_size
    return linear_projection(
        dimensions, work.rows, local_groups * model.o_lora_rank, dimensions.hidden_size
    )


def _state_width(compressed: _CompressedRows, work: DeepSeekV4AttentionWork) -> int:
    """Elements one token adds to the compressor state: values and scores for each window it belongs to."""
    return (
        _VALUES_AND_SCORES * deepseek_v4_compressor_overlap(work.compress_ratio) * compressed.width
    )


def _compressor_projection(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork, compressed: _CompressedRows
) -> RooflineWork:
    return linear_projection(
        dimensions,
        work.rows,
        dimensions.hidden_size,
        _state_width(compressed, work),
        output_bytes=_COMPRESSOR_PROJECTION_OUTPUT_BYTES,
    )


def _save_partial_states(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork, compressed: _CompressedRows
) -> RooflineWork:
    """Copy of each real token's projected values and scores into the compressor state.

    Each score gets the absolute position embedding of the token's place in
    its window, from a table of one row per place; the table rows a call reads
    are counted once. The state and the table have the scope's own precision
    in the quantization settings.
    """
    tokens = work.count("num_query_tokens")
    state_width = _state_width(compressed, work)
    score_width = state_width // _VALUES_AND_SCORES
    state_bytes = dimensions.precision.bytes_per_element
    return RooflineWork(
        arithmetic_operations=tokens * score_width,
        bytes_moved=(
            tokens * state_width * (_COMPRESSOR_PROJECTION_OUTPUT_BYTES + state_bytes)
            + min(tokens, work.compress_ratio) * score_width * state_bytes
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def _fused_compress_store(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork, compressed: _CompressedRows
) -> RooflineWork:
    """Pooling of each completed window into one row, and that row's norm, rotation and quantization into the cache."""
    pooled_pairs = (
        work.compress_ratio
        * deepseek_v4_compressor_overlap(work.compress_ratio)
        * compressed.width
    )
    return RooflineWork(
        arithmetic_operations=work.count("num_compressed_writes")
        * (
            _POOL_OPERATIONS_PER_ELEMENT_PAIR * pooled_pairs
            + (RMS_NORM.operations + QUANTIZE_OPERATIONS_PER_ELEMENT) * compressed.width
            + ROTARY_EMBEDDING.operations * compressed.rotary_width
        ),
        bytes_moved=work.count("num_compressed_writes")
        * (
            _VALUES_AND_SCORES * pooled_pairs * dimensions.precision.bytes_per_element
            + compressed.cache_bytes
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
        launched_kernels=(
            2
            if compressed.width == _TWO_KERNEL_STORE_ROW_WIDTH
            and deepseek_v4_compressor_overlap(work.compress_ratio) == 1
            else 1
        ),
    )


def dsv4_compressor_projection(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    return _compressor_projection(dimensions, work, _main_rows(dimensions))


def dsv4_compressor_save_partial_states(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    return _save_partial_states(dimensions, work, _main_rows(dimensions))


def dsv4_compressor_fused_compress_store(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    return _fused_compress_store(dimensions, work, _main_rows(dimensions))


def dsv4_index_compressor_projection(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    return _compressor_projection(dimensions, work, _index_rows(dimensions))


def dsv4_index_compressor_save_partial_states(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    return _save_partial_states(dimensions, work, _index_rows(dimensions))


def dsv4_index_compressor_fused_compress_store(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    return _fused_compress_store(dimensions, work, _index_rows(dimensions))


def dsv4_index_weights_projection(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    """One weight per index head and token."""
    return linear_projection(
        dimensions, work.rows, dimensions.hidden_size, dimensions.model.index_n_heads
    )


def dsv4_index_query_projection(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    return linear_projection(
        dimensions, work.rows, dimensions.model.q_lora_rank, _index_query_width(dimensions)
    )


def dsv4_index_fused_query_prepare(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    """Rotation and quantization of the index query, and the single-precision weight of each index head."""
    model = dimensions.model
    elements = work.rows * _index_query_width(dimensions)
    head_weights = work.rows * model.index_n_heads
    return RooflineWork(
        arithmetic_operations=(
            QUANTIZE_OPERATIONS_PER_ELEMENT * elements
            + ROTARY_EMBEDDING.operations * head_weights * model.qk_rope_head_dim
            + _INDEX_WEIGHT_FOLD_OPERATIONS * head_weights
        ),
        bytes_moved=(
            elements * (dimensions.activation_bytes + _QUANTIZED_ACTIVATION_BYTES)
            + head_weights * (dimensions.activation_bytes + _SCORE_BYTES)
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def dsv4_index_scores(dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork) -> RooflineWork:
    """Score of every compressed row before each query, summed over the index heads.

    The last query of a request scores its whole compressed history, so each
    history row is read once.
    """
    model = dimensions.model
    pairs = work.count("sum_compressed_key_pairs")
    return RooflineWork(
        arithmetic_operations=pairs
        * model.index_n_heads
        * (_INDEX_OPERATIONS_PER_ELEMENT * model.index_head_dim + _INDEX_OPERATIONS_PER_HEAD),
        bytes_moved=(
            work.compressed_cache_rows * deepseek_v4_index_cache_row_bytes(model)
            + work.rows * _index_query_width(dimensions) * _QUANTIZED_ACTIVATION_BYTES
            + work.rows * model.index_n_heads * _SCORE_BYTES
            + pairs * _SCORE_BYTES
        ),
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def dsv4_index_topk(dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork) -> RooflineWork:
    """Selection of each query's rows: one comparison per score."""
    pairs = work.count("sum_compressed_key_pairs")
    return RooflineWork(
        arithmetic_operations=pairs,
        bytes_moved=pairs * _SCORE_BYTES + work.rows * dimensions.model.index_topk * _ROW_INDEX_BYTES,
        arithmetic_precision=dimensions.arithmetic_precision,
    )


def dsv4_index_short_context_fill(
    dimensions: OperatorDimensions, work: DeepSeekV4AttentionWork
) -> RooflineWork:
    """Every compressed row is selected when a request has no more of them than the indexer keeps.

    Each kept slot of a real token is compared with the token's number of
    compressed rows and written. The read of the token positions is not counted.
    """
    slots = work.count("num_query_tokens") * dimensions.model.index_topk
    return RooflineWork(
        arithmetic_operations=slots,
        bytes_moved=slots * _ROW_INDEX_BYTES,
        arithmetic_precision=dimensions.arithmetic_precision,
    )
