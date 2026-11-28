"""Geometry, identities and fitted operator times used by the sweep and its comparison."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from frontier.moe_load_imbalance import (
    MOE_GROUPED_GEMM_PADDED_FEATURES,
    MOE_LOAD_IMBALANCE_FEATURES,
    MOE_SHUFFLING_FEATURES,
    moe_shuffling_smallest_calls,
)
from frontier.operator_work.attention import (
    attention_smallest_calls,
    attention_work,
    attention_layouts_of_profiling_rows,
    decode_work_counts_to_fit,
    prefill_work_counts_to_fit,
)
from frontier.operator_work.grouped_gemm import (
    BLOCK_SIZE_M_COLUMN,
    GROUPED_GEMM_WORK_FEATURES,
    NUM_TOKENS_POST_PADDED_COLUMN,
    grouped_gemm_smallest_calls,
    grouped_gemm_work_counts_to_fit,
    local_padded_rows_known,
    grouped_gemm_lane_work_of_profiling_rows,
)
from frontier.profiling.moe.route_sweep import route_identity
from tests.comparison.calibration import operator_feature_comparison as instrument

PLANS = Path(__file__).resolve().parent / "plans"
H200 = Path("data/profiling/vllm/v0.10.2/compute/h200")
# The sweep was designed against these tables. Tables measured later sit beside them under other names.
REFERENCE_TABLES = ("attention.csv", "attention_kernel_only.csv", "moe.csv", "moe_kernel_only.csv")
MATRIX = Path("tests/comparison/e2e_gate/cases/scenario_matrix.json")
FOREST = instrument.ForestSetting.of_arguments((250, 16, 2), 1)
ATTENTION = ("attn_prefill", "attn_decode")
GEMM = "moe_grouped_gemm"
SHUFFLE = "moe_shuffling"
LISTS = ("prefill_seq_lens", "prefill_kv_cache_sizes", "decode_kv_cache_sizes")
# The registered plans, folds and learning curves were selected on these counts.
REGISTERED_ATTENTION_WORK_COUNTS = (
    "prefill_requests",
    "query_tokens",
    "key_tokens",
    "query_key_pairs",
    "causal_query_key_pairs",
    "decode_requests",
    "decode_context_tokens",
)


def target(op):
    return f"time_stats.{op}.median"


def attention_row(q, c, d):
    layout = json.dumps([q, c, d], separators=(",", ":"))
    return dict(sweep_row_id=sha256(layout.encode()).hexdigest()[:24], **dict(zip(LISTS, (q, c, d))))


def attention_geometry(row):
    q, c, d = (row[key] for key in LISTS)
    work = asdict(attention_work(prefill_query_tokens=q, prefill_cached_tokens=c, decode_context_tokens=d))
    kind = (
        ("mixed_cached" if any(c) else "mixed")
        if q and d
        else ("decode" if d else "single" if len(q) == 1 else "multi_prefill")
    )
    return dict(
        **work,
        identity=row["sweep_row_id"],
        kind=kind,
        size=max([a + b for a, b in zip(q, c)] + [v + 1 for v in d]),
    )


def read_old(path):
    frame = pd.read_csv(path, low_memory=False)
    if path.name.startswith("attention"):
        records = [
            attention_geometry(attention_row(q, c, d))
            for q, c, d in attention_layouts_of_profiling_rows(frame)
        ]
        return frame.join(pd.DataFrame(records))
    work = grouped_gemm_lane_work_of_profiling_rows(frame[local_padded_rows_known(frame)])
    return frame.assign(
        identity=[
            route_identity("cyclic" if dist == "balanced" else f"old-{dist}-{seed}", ep, n)
            for dist, seed, ep, n in frame[
                ["load_distribution", "seed", "expert_parallel_size", "num_tokens"]
            ].itertuples(index=False, name=None)
        ],
        size=frame.num_tokens,
        kind=frame.load_distribution,
        domain_routed_rows=frame.num_tokens * frame.router_topk,
        local_routed_rows=frame.total_routed_tokens,
        active_local_experts=(frame.expert_utilization * frame.num_experts_per_device).round().astype(int),
        local_padded_rows=work.local_padded_rows,
        num_tokens_post_padded=frame[NUM_TOKENS_POST_PADDED_COLUMN],
    )


def design_order(rows, columns, count, anchors=()):
    """Maximin distance in normalized log work and one-hot call kind, without times."""
    x = np.log1p(rows[list(columns)].to_numpy(dtype=float))
    x = (x - x.min(axis=0)) / np.maximum(np.ptp(x, axis=0), 1)
    x = np.column_stack((x, pd.get_dummies(rows.kind).to_numpy(dtype=float)))
    nearest = np.full(len(rows), np.inf)
    order = []

    def select(i):
        order.append(i)
        np.minimum(nearest, cdist(x, x[i : i + 1], "sqeuclidean")[:, 0], out=nearest)
        nearest[i] = -1

    for i in dict.fromkeys([*anchors, *x.argmin(axis=0), *x.argmax(axis=0)]):
        select(int(i))
    while len(order) < min(count, len(x)):
        select(int(nearest.argmax()))
    return order[:count]


def operator_rows(rows, op):
    if op in ATTENTION:
        active = rows.prefill_requests if op == ATTENTION[0] else rows.decode_requests
        rows = rows.loc[active > 0]
    if rows.empty or not (np.isfinite(rows[target(op)]) & (rows[target(op)] > 0)).all():
        raise ValueError(f"{op}: missing or invalid measured time")
    return rows


def predict(train, blind, op, form):
    """Ticket 01's fitted time and exact lookup, with the delivered feature selection.

    For shuffling the ``work`` form is the delivered model and the other form
    the forest on the load-imbalance set that it replaced.
    """
    calls = {}
    ratio_only_columns = 0
    estimator = instrument.FOREST
    if op in ATTENTION:
        cols = (prefill_work_counts_to_fit if op == ATTENTION[0] else decode_work_counts_to_fit)(train)
        calls = attention_smallest_calls(train, cols)
    elif op == GEMM and form == "work":
        cols = grouped_gemm_work_counts_to_fit(train)
        first = train.iloc[0]
        ranges = json.loads(first["time_stats.moe_grouped_gemm.block_size_m_ranges"])
        calls = grouped_gemm_smallest_calls(
            int(first.router_topk), int(first.expert_parallel_size), ranges[0][2]
        )
    elif op == GEMM:
        cols = MOE_GROUPED_GEMM_PADDED_FEATURES
    elif form == "work":
        cols = MOE_SHUFFLING_FEATURES
        calls = moe_shuffling_smallest_calls(int(train.iloc[0].router_topk))
        ratio_only_columns = len(MOE_LOAD_IMBALANCE_FEATURES)
    else:
        cols = MOE_LOAD_IMBALANCE_FEATURES
    if calls:
        estimator = instrument.PER_UNIT_TIMES_WITH_FOREST_RATIO
    x, y, z = (
        train[list(cols)].to_numpy(float),
        train[target(op)].to_numpy(float),
        blind[list(cols)].to_numpy(float),
    )
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError(f"Missing {op} features: {cols}")
    try:
        fit, _ = instrument.blind_predictions(
            estimator, x, y, z, FOREST,
            instrument.work_counts_of_calls(calls, cols[: len(cols) - ratio_only_columns]), ratio_only_columns,
        )
    except instrument.EstimatorUndefined:
        fit = np.full(len(blind), np.nan)
    exact = instrument.exact_measured_time(x, y, z)
    return np.where(np.isnan(exact), fit, exact), len(cols)
