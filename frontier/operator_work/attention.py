"""Work counts of one dense attention call.

A prefill request with ``q`` new tokens on ``c`` cached tokens reads ``q + c``
keys with each of its ``q`` queries. A decode request reads its cached context
with one query. Sums over the requests of a batch therefore describe requests
of unequal length, prefill chunks on cached context and batches that mix
prefill with decode. The same counts come from a batch at run time and from a
profiling row at training time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Mapping, Sequence

import pandas as pd

from frontier.attention.string_coercion import coerce_truthy_bool
from frontier.entities.batch import DummyForwardBatch

if TYPE_CHECKING:
    from frontier.entities import Batch


@dataclass(frozen=True)
class AttentionWork:
    """Work counts of the attention call of one batch.

    ``key_tokens`` is the sum of ``q + c`` and ``query_key_pairs`` the sum of
    ``q * (q + c)`` over the prefill requests. ``causal_query_key_pairs`` counts
    only the pairs a causal mask keeps, ``q * c + q * (q + 1) / 2`` per request:
    each new token reads the cached context, the new tokens before it and
    itself. A decode request adds nothing to the prefill counts.
    """

    prefill_requests: int
    query_tokens: int
    key_tokens: int
    query_key_pairs: int
    causal_query_key_pairs: int
    decode_requests: int
    decode_context_tokens: int


ATTENTION_WORK_COUNTS = tuple(field.name for field in fields(AttentionWork))
# The counts each kernel's time is fitted on. ``query_tokens`` are prefill
# tokens: the decode kernel runs slower beside them.
PREFILL_KERNEL_WORK_COUNTS = ("prefill_requests", "query_tokens", "key_tokens", "query_key_pairs")
DECODE_KERNEL_WORK_COUNTS = ("decode_requests", "decode_context_tokens", "query_tokens")


def prefill_work_counts_to_fit(trained_work: pd.DataFrame) -> tuple[str, ...]:
    """The prefill kernel counts whose per-unit time the trained prefill rows can separate.

    Rows that all hold one number of requests cannot tell a time per request
    from the fixed time of the call, and rows without cached context have
    ``key_tokens`` equal to ``query_tokens``. Such a count is left out of the
    fit: the call then has one fixed time whatever its number of requests, and
    cached context is priced through ``query_key_pairs`` alone.
    """
    left_out = set()
    if trained_work["prefill_requests"].nunique() <= 1:
        left_out.add("prefill_requests")
    if not (trained_work["key_tokens"] > trained_work["query_tokens"]).any():
        left_out.add("key_tokens")
    return tuple(count for count in PREFILL_KERNEL_WORK_COUNTS if count not in left_out)


def attention_smallest_calls(trained_work: pd.DataFrame, counts: Sequence[str]) -> dict[str, dict[str, int]]:
    """Smallest kernel calls represented in the training set, on the fitted counts."""
    if "decode_requests" in counts:
        decode = {"decode_requests": 1, "decode_context_tokens": 1, "query_tokens": 0}
        calls = {"decode": decode}
        if (trained_work["query_tokens"] > 0).any():
            calls["decode beside prefill"] = dict(decode, query_tokens=1)
    else:
        calls = {"prefill of one request": dict.fromkeys(counts, 1)}
        if (trained_work["prefill_requests"] > 1).any():
            calls["prefill of several requests"] = dict.fromkeys(counts, 2)
    return calls


def attention_work(
    *,
    prefill_query_tokens: Sequence[int],
    prefill_cached_tokens: Sequence[int],
    decode_context_tokens: Sequence[int],
) -> AttentionWork:
    """Work counts from per-request new tokens and cached context."""
    prefill = [
        (int(query), int(cached))
        for query, cached in zip(prefill_query_tokens, prefill_cached_tokens, strict=True)
    ]
    return AttentionWork(
        prefill_requests=len(prefill),
        query_tokens=sum(query for query, _ in prefill),
        key_tokens=sum(query + cached for query, cached in prefill),
        query_key_pairs=sum(query * (query + cached) for query, cached in prefill),
        causal_query_key_pairs=sum(
            query * cached + query * (query + 1) // 2 for query, cached in prefill
        ),
        decode_requests=len(decode_context_tokens),
        decode_context_tokens=sum(int(context) for context in decode_context_tokens),
    )


def attention_work_of_batch(batch: Batch) -> AttentionWork:
    """Work counts of a scheduled batch.

    Each request's new tokens and cached context are the batch's own scheduled
    values. A decoding request that verifies more than one speculative token
    runs the prefill-style kernel with its verify tokens as queries. A dummy
    forward serves no request and has no attention work.
    """
    if isinstance(batch, DummyForwardBatch):
        return attention_work(prefill_query_tokens=[], prefill_cached_tokens=[], decode_context_tokens=[])
    metadata = batch.spec_decode_metadata
    if metadata is not None:
        metadata.validate(len(batch.requests))
    verify_tokens_per_request = (
        [1] * len(batch.requests) if metadata is None else metadata.verify_tokens_per_request
    )
    prefill_query_tokens, prefill_cached_tokens, decode_context_tokens = [], [], []
    for is_decoding, new_tokens, cached_tokens, verify_tokens in zip(
        batch.request_is_decoding,
        batch.num_tokens,
        batch.num_context_tokens,
        verify_tokens_per_request,
        strict=True,
    ):
        if is_decoding and verify_tokens <= 1:
            decode_context_tokens.append(cached_tokens)
            continue
        prefill_query_tokens.append(verify_tokens if is_decoding else new_tokens)
        prefill_cached_tokens.append(cached_tokens)
    return attention_work(
        prefill_query_tokens=prefill_query_tokens,
        prefill_cached_tokens=prefill_cached_tokens,
        decode_context_tokens=decode_context_tokens,
    )


_TRUE_MIXED_FLAG = "is_true_mixed_batch"
_MULTI_REQUEST_PREFILL_FLAG = "is_mixed_batch"
_PREFILL_FLAG = "is_prefill"


def _row_attention_work(row: Mapping[str, object]) -> AttentionWork:
    if row[_TRUE_MIXED_FLAG]:
        return attention_work(
            prefill_query_tokens=json.loads(row["prefill_seq_lens"]),
            prefill_cached_tokens=json.loads(row["prefill_kv_cache_sizes"]),
            decode_context_tokens=json.loads(row["decode_kv_cache_sizes"]),
        )
    cached_tokens = int(row["kv_cache_size"])
    if not row[_PREFILL_FLAG]:
        return attention_work(
            prefill_query_tokens=(),
            prefill_cached_tokens=(),
            decode_context_tokens=[cached_tokens] * int(row["batch_size"]),
        )
    query_tokens = (
        json.loads(row["seq_lens"])
        if row[_MULTI_REQUEST_PREFILL_FLAG]
        else [int(row["prefill_chunk_size"])]
    )
    return attention_work(
        prefill_query_tokens=query_tokens,
        prefill_cached_tokens=[cached_tokens] * len(query_tokens),
        decode_context_tokens=(),
    )


def attention_work_of_profiling_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Work counts of every row of a dense attention profiling table.

    The table holds four row layouts. A row that mixes prefill with decode lists
    each prefill request's new tokens and cached context and each decode
    request's context. A multi-request prefill row lists the new tokens of its
    requests, all on ``kv_cache_size`` cached tokens. A single-request prefill
    row runs ``prefill_chunk_size`` new tokens on ``kv_cache_size`` cached
    tokens. A decode row runs ``batch_size`` requests, each on ``kv_cache_size``
    cached tokens. The result is indexed like ``frame``.
    """
    rows = frame.reindex(
        columns=[
            "prefill_seq_lens",
            "prefill_kv_cache_sizes",
            "decode_kv_cache_sizes",
            "seq_lens",
            "kv_cache_size",
            "batch_size",
            "prefill_chunk_size",
        ]
    )
    for flag in (_MULTI_REQUEST_PREFILL_FLAG, _PREFILL_FLAG):
        rows[flag] = coerce_truthy_bool(frame[flag])
    # Tables profiled before mixed prefill-and-decode rows existed lack the flag.
    rows[_TRUE_MIXED_FLAG] = (
        coerce_truthy_bool(frame[_TRUE_MIXED_FLAG]) if _TRUE_MIXED_FLAG in frame.columns else False
    )
    return pd.DataFrame(
        [asdict(_row_attention_work(row)) for row in rows.to_dict("records")],
        index=frame.index,
        columns=list(ATTENTION_WORK_COUNTS),
    )
