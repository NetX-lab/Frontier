"""Roofline work of the dense attention family: the prefill and decode kernels and the KV cache copies."""

from __future__ import annotations

from frontier.operator_work.attention import AttentionWork, KVCacheSaveWork
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.kernels import COPY, elementwise
from frontier.operator_work.roofline.work import RooflineWork

# Per query-key pair and query-head element: a multiply and an add for the
# score, and a multiply and an add for the weighted value.
_OPERATIONS_PER_PAIR_AND_ELEMENT = 4
# A token's cache entry holds its keys and its values.
_KEY_AND_VALUE = 2
# The kernel reads each query and writes one output of the same width.
_QUERY_AND_OUTPUT = 2
# Device kernels per call in the kernel-only profiling tables of vLLM v0.10.2.
_PREFILL_KERNELS = 3
# A decode call records 2 or 3 kernels depending on the batch; the lower count is used.
_DECODE_KERNELS = 2


def _attention_kernel(
    dimensions: OperatorDimensions,
    *,
    query_key_pairs: int,
    key_tokens: int,
    query_tokens: int,
    launched_kernels: int,
) -> RooflineWork:
    return RooflineWork(
        arithmetic_operations=(
            _OPERATIONS_PER_PAIR_AND_ELEMENT * query_key_pairs * dimensions.local_query_width
        ),
        bytes_moved=(
            _KEY_AND_VALUE * key_tokens * dimensions.local_kv_width
            + _QUERY_AND_OUTPUT * query_tokens * dimensions.local_query_width
        )
        * dimensions.activation_bytes,
        arithmetic_precision=dimensions.arithmetic_precision,
        launched_kernels=launched_kernels,
    )


def attn_prefill(dimensions: OperatorDimensions, work: AttentionWork) -> RooflineWork:
    """The prefill kernel over the batch's prefill requests.

    Only the pairs the causal mask keeps are computed; the keys and values of
    each request are read once.
    """
    return _attention_kernel(
        dimensions,
        query_key_pairs=work.causal_query_key_pairs,
        key_tokens=work.key_tokens,
        query_tokens=work.query_tokens,
        launched_kernels=_PREFILL_KERNELS,
    )


def attn_decode(dimensions: OperatorDimensions, work: AttentionWork) -> RooflineWork:
    """The decode kernel over the batch's decode requests: each new token reads its context and itself."""
    keys_read = work.decode_context_tokens + work.decode_requests
    return _attention_kernel(
        dimensions,
        query_key_pairs=keys_read,
        key_tokens=keys_read,
        query_tokens=work.decode_requests,
        launched_kernels=_DECODE_KERNELS,
    )


def _cache_copy(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    return elementwise(COPY, dimensions, tokens * _KEY_AND_VALUE * dimensions.local_kv_width)


def attn_kv_cache_save(dimensions: OperatorDimensions, work: KVCacheSaveWork) -> RooflineWork:
    """Copy of the new tokens' keys and values into the cache of one layer."""
    return _cache_copy(dimensions, work.tokens_written)


def attn_kv_cache_extract(dimensions: OperatorDimensions, tokens: int) -> RooflineWork:
    """Copy of the cached keys and values of ``tokens`` tokens out of the cache of one layer."""
    return _cache_copy(dimensions, tokens)
