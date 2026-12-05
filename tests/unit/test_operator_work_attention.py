"""Attention work counts: hand-computed cases and agreement between batches and profiling rows."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.attention.string_coercion import coerce_truthy_bool
from frontier.entities import Batch, Request
from frontier.entities.batch import DummyForwardBatch, SpecDecodeBatchMetadata
from frontier.operator_work.attention import (
    ATTENTION_WORK_COUNTS,
    DECODE_KERNEL_WORK_COUNTS,
    PREFILL_KERNEL_WORK_COUNTS,
    AttentionWork,
    BatchKVCacheSaveWork,
    attention_smallest_calls,
    attention_work,
    attention_work_of_batch,
    attention_work_of_profiling_rows,
    decode_work_counts_to_fit,
    prefill_work_counts_to_fit,
)

COMPUTE_ROOT = Path(__file__).resolve().parents[2] / "data/profiling/vllm/v0.10.2/compute"
# Number of row layouts each checked-in table holds; together they cover all four.
LAYOUTS_PER_TABLE = {
    "h200/Qwen3-235B-A22B/attention_kernel_only.csv": 3,
    "a800/qwen3-a3b-30b-moe/attention.csv": 4,
    "h800/Llama-3.1-405B-Instruct-FP8/attention_kernel_only.csv": 2,
}
SAMPLED_ROWS_PER_LAYOUT = 100


def scheduled_batch(*, prefill=(), decode_contexts=()):
    """A batch of (new tokens, cached tokens) prefill requests and decode requests by context."""
    new_tokens = [query for query, _ in prefill] + [1] * len(decode_contexts)
    cached_tokens = [cached for _, cached in prefill] + list(decode_contexts)
    return Batch(
        replica_id=0,
        requests=[Request(0.0, new + cached, 4) for new, cached in zip(new_tokens, cached_tokens)],
        num_tokens=new_tokens,
        num_context_tokens=cached_tokens,
        request_is_decoding=[False] * len(prefill) + [True] * len(decode_contexts),
        is_moe=False,
    )


HAND_COMPUTED = {
    "one request": (
        dict(prefill=[(100, 0)]),
        AttentionWork(1, 100, 100, 10_000, 5_050, 0, 0, 0),
    ),
    "several equal requests": (
        dict(prefill=[(64, 0)] * 3),
        AttentionWork(3, 192, 192, 3 * 64 * 64, 3 * 2_080, 0, 0, 0),
    ),
    "unequal requests": (
        dict(prefill=[(10, 0), (20, 0), (30, 0)]),
        AttentionWork(3, 60, 60, 100 + 400 + 900, 55 + 210 + 465, 0, 0, 0),
    ),
    "a chunk on cached context": (
        dict(prefill=[(512, 1024)]),
        AttentionWork(1, 512, 1536, 512 * 1536, 512 * 1024 + 512 * 513 // 2, 0, 0, 0),
    ),
    "decode only": (
        dict(decode_contexts=[100, 200, 300]),
        AttentionWork(0, 0, 0, 0, 0, 3, 600, 300),
    ),
    "prefill mixed with decode": (
        dict(prefill=[(128, 0), (64, 256)], decode_contexts=[100, 200, 300]),
        AttentionWork(
            2, 192, 128 + 320, 128 * 128 + 64 * 320, 8_256 + 64 * 256 + 2_080, 3, 600, 300
        ),
    ),
}


@pytest.mark.parametrize("case", HAND_COMPUTED)
def test_hand_computed_counts(case):
    workload, expected = HAND_COMPUTED[case]
    prefill = workload.get("prefill", ())
    decode_contexts = workload.get("decode_contexts", ())

    assert attention_work(
        prefill_query_tokens=[query for query, _ in prefill],
        prefill_cached_tokens=[cached for _, cached in prefill],
        decode_context_tokens=decode_contexts,
    ) == expected
    assert attention_work_of_batch(scheduled_batch(**workload)) == expected


def test_speculative_verify_requests_count_as_prefill_queries():
    batch = scheduled_batch(decode_contexts=[50, 60, 70])
    batch.spec_decode_metadata = SpecDecodeBatchMetadata(
        method="mtp",
        planned_draft_tokens_per_request=[3, 0, 2],
        verify_tokens_per_request=[4, 1, 3],
        accepted_draft_tokens_per_request=[0, 0, 0],
        rejected_draft_tokens_per_request=[0, 0, 0],
        committed_tokens_per_request=[1, 1, 1],
        uses_lookahead_slots=False,
    )

    assert BatchKVCacheSaveWork(batch).tokens_written == 3
    assert attention_work_of_batch(batch) == AttentionWork(
        prefill_requests=2,
        query_tokens=4 + 3,
        key_tokens=54 + 73,
        query_key_pairs=4 * 54 + 3 * 73,
        causal_query_key_pairs=(4 * 50 + 10) + (3 * 70 + 6),
        decode_requests=1,
        decode_context_tokens=60,
        longest_decode_context_tokens=60,
    )


def test_dummy_forward_has_no_attention_work():
    dummy_forward = DummyForwardBatch(replica_id=0, pipeline_stage_id=0, forward_index=0)

    writes = BatchKVCacheSaveWork(dummy_forward)
    assert (writes.tokens_written, writes.request_count, writes.mean_decode_context) == (1, 0, 0)
    assert attention_work_of_batch(dummy_forward) == attention_work(
        prefill_query_tokens=(), prefill_cached_tokens=(), decode_context_tokens=()
    )


@pytest.mark.parametrize("trained_calls, expected", [
    # One request without cached context, at two sizes.
    ([[(100, 0)], [(200, 0)]], ("query_tokens", "query_key_pairs")),
    # Always two requests: still one number of requests.
    ([[(64, 0), (64, 0)], [(128, 0), (32, 0)]], ("query_tokens", "query_key_pairs")),
    ([[(100, 0)], [(100, 0), (50, 0)]], ("prefill_requests", "query_tokens", "query_key_pairs")),
    ([[(100, 0)], [(100, 512)]], ("query_tokens", "key_tokens", "query_key_pairs")),
    ([[(100, 0)], [(100, 512), (50, 0)]], PREFILL_KERNEL_WORK_COUNTS),
])
def test_prefill_counts_to_fit_are_the_ones_the_trained_calls_separate(trained_calls, expected):
    trained_work = pd.DataFrame([
        asdict(attention_work(
            prefill_query_tokens=[query for query, _ in call],
            prefill_cached_tokens=[cached for _, cached in call],
            decode_context_tokens=(),
        ))
        for call in trained_calls
    ])

    assert prefill_work_counts_to_fit(trained_work) == expected
    calls = {"prefill of one request": dict.fromkeys(expected, 1)}
    if any(len(call) > 1 for call in trained_calls):
        calls["prefill of several requests"] = dict.fromkeys(expected, 2)
    assert attention_smallest_calls(trained_work, expected) == calls


@pytest.mark.parametrize("trained_calls, expected, smallest", [
    # Every call holds requests of one context: its longest context is its mean context.
    (
        [[512], [128, 128]],
        ("decode_requests", "decode_context_tokens", "query_tokens"),
        {"decode_requests": 1, "decode_context_tokens": 1, "query_tokens": 0},
    ),
    (
        [[512], [128, 64]],
        DECODE_KERNEL_WORK_COUNTS,
        {"decode_requests": 1, "decode_context_tokens": 1, "longest_decode_context_tokens": 1, "query_tokens": 0},
    ),
])
def test_decode_counts_to_fit_hold_the_longest_context_only_when_trained_requests_differ(
    trained_calls, expected, smallest
):
    trained_work = pd.DataFrame([
        asdict(attention_work(prefill_query_tokens=(), prefill_cached_tokens=(), decode_context_tokens=call))
        for call in trained_calls
    ])

    assert decode_work_counts_to_fit(trained_work) == expected
    assert attention_smallest_calls(trained_work, expected) == {"decode": smallest}


@pytest.mark.parametrize("queries", [[0, 0], [0, 32]])
def test_decode_smallest_calls_include_prefill_only_when_measured(queries):
    work = pd.DataFrame({"query_tokens": queries})
    one = {"decode_requests": 1, "decode_context_tokens": 1, "longest_decode_context_tokens": 1, "query_tokens": 0}
    calls = {"decode": one}
    if any(queries):
        calls["decode beside prefill"] = dict(one, query_tokens=1)
    assert attention_smallest_calls(work, DECODE_KERNEL_WORK_COUNTS) == calls


def test_unequal_per_request_lists_are_rejected():
    with pytest.raises(ValueError):
        attention_work(
            prefill_query_tokens=[8, 8], prefill_cached_tokens=[0], decode_context_tokens=()
        )


def test_each_profiling_row_layout():
    frame = pd.DataFrame(
        [
            dict(
                is_true_mixed_batch=True, is_mixed_batch=False, is_prefill=True,
                prefill_seq_lens="[128, 64]", prefill_kv_cache_sizes="[0, 256]",
                decode_kv_cache_sizes="[100, 200, 300]",
                seq_lens=None, kv_cache_size=0, batch_size=5, prefill_chunk_size=0,
            ),
            dict(
                is_true_mixed_batch=False, is_mixed_batch=True, is_prefill=True,
                seq_lens="[10, 20, 30]", kv_cache_size=64, batch_size=3, prefill_chunk_size=0,
            ),
            dict(
                is_true_mixed_batch=None, is_mixed_batch=False, is_prefill=True,
                seq_lens="[512]", kv_cache_size=1024, batch_size=1, prefill_chunk_size=512,
            ),
            dict(
                is_true_mixed_batch=None, is_mixed_batch=False, is_prefill=False,
                seq_lens="[1, 1, 1, 1]", kv_cache_size=2048, batch_size=4, prefill_chunk_size=0,
            ),
        ],
        index=[7, 3, 11, 5],
    )

    work = attention_work_of_profiling_rows(frame)

    assert list(work.index) == [7, 3, 11, 5]
    assert list(work.columns) == list(ATTENTION_WORK_COUNTS)
    assert [AttentionWork(**row) for row in work.to_dict("records")] == [
        AttentionWork(2, 192, 448, 128 * 128 + 64 * 320, 8_256 + 64 * 256 + 2_080, 3, 600, 300),
        AttentionWork(
            3, 60, 60 + 3 * 64, 10 * 74 + 20 * 84 + 30 * 94, 60 * 64 + 55 + 210 + 465, 0, 0, 0
        ),
        AttentionWork(1, 512, 1536, 512 * 1536, 512 * 1024 + 512 * 513 // 2, 0, 0, 0),
        AttentionWork(0, 0, 0, 0, 0, 4, 4 * 2048, 2048),
    ]


def batch_of_profiling_row(row):
    """The scheduled batch that a profiling row measured, read from the row's own columns."""
    if row["true_mixed"]:
        return scheduled_batch(
            prefill=list(
                zip(json.loads(row["prefill_seq_lens"]), json.loads(row["prefill_kv_cache_sizes"]))
            ),
            decode_contexts=json.loads(row["decode_kv_cache_sizes"]),
        )
    if not row["prefill"]:
        return scheduled_batch(decode_contexts=[row["kv_cache_size"]] * row["batch_size"])
    lengths = json.loads(row["seq_lens"]) if row["multi_request"] else [row["prefill_chunk_size"]]
    return scheduled_batch(prefill=[(length, row["kv_cache_size"]) for length in lengths])


@pytest.mark.parametrize("table", LAYOUTS_PER_TABLE)
def test_batch_and_profiling_row_give_the_same_counts(table):
    frame = pd.read_csv(COMPUTE_ROOT / table, low_memory=False)
    frame["prefill"] = coerce_truthy_bool(frame["is_prefill"])
    frame["multi_request"] = coerce_truthy_bool(frame["is_mixed_batch"])
    frame["true_mixed"] = (
        coerce_truthy_bool(frame["is_true_mixed_batch"])
        if "is_true_mixed_batch" in frame.columns
        else False
    )
    layout_flags = ["true_mixed", "multi_request", "prefill"]
    sampled = frame.sample(frac=1, random_state=0).groupby(layout_flags).head(SAMPLED_ROWS_PER_LAYOUT)

    work = attention_work_of_profiling_rows(sampled)

    assert sampled.groupby(layout_flags).ngroups == LAYOUTS_PER_TABLE[table]
    for row, row_work in zip(sampled.to_dict("records"), work.to_dict("records")):
        assert asdict(attention_work_of_batch(batch_of_profiling_row(row))) == row_work


def test_cache_write_context_counts_first_emitted_decode_tokens_and_excludes_prefill():
    batch = SimpleNamespace(
        total_num_tokens=6, num_decode_tokens=2, request_is_decoding=[False, True, True],
        requests=[object(), SimpleNamespace(num_processed_tokens=10, num_processed_decode_tokens=0, num_emitted_decode_tokens=3),
                  SimpleNamespace(num_processed_tokens=30, num_processed_decode_tokens=2, num_emitted_decode_tokens=4)],
    )
    writes = BatchKVCacheSaveWork(batch)
    assert (writes.tokens_written, writes.request_count, writes.mean_decode_context) == (6, 3, 21)
