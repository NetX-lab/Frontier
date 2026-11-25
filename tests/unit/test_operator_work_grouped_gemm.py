"""Grouped-GEMM lane work counts: hand-computed cases, EP scope and agreement with profiling rows."""

from __future__ import annotations

import ast
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest

import frontier.operator_work
from frontier.execution_time_predictor import moe_dataset_training
from frontier.moe_ep_workload import (
    EPLaneWorkload,
    materialize_balanced_ep_workload,
    split_global_expert_tokens_into_lanes,
)
from frontier.operator_work import grouped_gemm
from frontier.operator_work.grouped_gemm import (
    GROUPED_GEMM_LANE_WORK_COUNTS,
    GroupedGEMMLaneWork,
    grouped_gemm_lane_work,
    grouped_gemm_lane_work_of_ep_lane,
    grouped_gemm_lane_work_of_profiling_rows,
    local_padded_rows_known,
)

COMPUTE_ROOT = Path(__file__).resolve().parents[2] / "data/profiling/vllm/v0.10.2/compute"
TABLES_WITH_PADDED_COUNT = (
    "h200/Qwen3-30B-A3B-tiny/moe_kernel_only.csv",
    "h200/Qwen3-235B-A22B/moe_kernel_only.csv",
    "h200/Qwen3-235B-A22B/moe.csv",
)
TABLE_WITHOUT_PADDED_COUNT = "h800/Qwen3-30B-A3B-tiny/moe_kernel_only.csv"
SAMPLED_ROWS_PER_EP_SIZE = 60


def read_table(table):
    return pd.read_csv(COMPUTE_ROOT / table, low_memory=False)


def test_hand_computed_lane_counts():
    assert grouped_gemm_lane_work(
        domain_routed_rows=200, local_token_counts=(0, 5, 17, 32), block_size_m=16
    ) == GroupedGEMMLaneWork(
        domain_routed_rows=200, local_padded_rows=0 + 16 + 32 + 32, active_local_experts=3
    )


def test_ep_lane_counts_separate_local_rows_from_domain_rows():
    lane = EPLaneWorkload(
        ep_id=1,
        moe_expert_parallel_size=2,
        total_expert_num=4,
        owned_expert_ids=(2, 3),
        local_token_counts=(3, 9),
        global_token_counts=(4, 0, 3, 9),
        routed_token_count=12,
        router_topk=2,
    )

    assert grouped_gemm_lane_work_of_ep_lane(lane, block_size_m=4) == GroupedGEMMLaneWork(
        domain_routed_rows=16, local_padded_rows=4 + 12, active_local_experts=2
    )


def test_profiler_column_names_match_the_trained_predictor():
    assert grouped_gemm.NUM_TOKENS_POST_PADDED_COLUMN == moe_dataset_training.NUM_TOKENS_POST_PADDED_COLUMN
    assert grouped_gemm.BLOCK_SIZE_M_COLUMN == moe_dataset_training.BLOCK_SIZE_M_COLUMN


@pytest.mark.parametrize("table", TABLES_WITH_PADDED_COUNT)
def test_without_expert_parallelism_the_counts_are_the_padded_features(table):
    frame = read_table(table)
    frame = frame[frame.expert_parallel_size == 1]

    work = grouped_gemm_lane_work_of_profiling_rows(frame)

    assert len(frame) > 0
    assert list(work.columns) == list(GROUPED_GEMM_LANE_WORK_COUNTS)
    assert (work.domain_routed_rows == frame.total_routed_tokens).all()
    assert (work.local_padded_rows == frame[grouped_gemm.NUM_TOKENS_POST_PADDED_COLUMN]).all()


@pytest.mark.parametrize("table", TABLES_WITH_PADDED_COUNT)
def test_local_padded_rows_are_known_only_where_exactly_derivable(table):
    frame = read_table(table)
    expert_parallel = frame.expert_parallel_size > 1
    balanced = frame.load_distribution == "balanced"

    known = local_padded_rows_known(frame)

    assert (expert_parallel & balanced).any() and (expert_parallel & ~balanced).any()
    assert (known == (~expert_parallel | balanced)).all()
    with pytest.raises(ValueError, match="no recorded or exactly derivable local padded rows"):
        grouped_gemm_lane_work_of_profiling_rows(frame[expert_parallel & ~balanced])


def test_table_without_the_padded_count_has_no_known_local_padded_rows():
    frame = read_table(TABLE_WITHOUT_PADDED_COUNT)

    assert not local_padded_rows_known(frame).any()


def test_balanced_row_that_disagrees_with_the_routing_algebra_is_not_derived():
    frame = read_table(TABLES_WITH_PADDED_COUNT[0])
    frame = frame[(frame.expert_parallel_size > 1) & (frame.load_distribution == "balanced")].head(4)
    other_rank = frame.assign(total_routed_tokens=frame.total_routed_tokens + 1)
    other_padding = frame.assign(
        **{grouped_gemm.NUM_TOKENS_POST_PADDED_COLUMN: frame[grouped_gemm.NUM_TOKENS_POST_PADDED_COLUMN] + 1}
    )

    assert local_padded_rows_known(frame).all()
    assert not local_padded_rows_known(other_rank).any()
    assert not local_padded_rows_known(other_padding).any()


def test_recorded_local_padded_rows_are_used_as_recorded():
    frame = read_table(TABLES_WITH_PADDED_COUNT[0])
    frame = frame[(frame.expert_parallel_size > 1) & (frame.load_distribution != "balanced")].head(4)
    recorded = frame.assign(**{grouped_gemm.LOCAL_PADDED_ROWS_COLUMN: [16, 32, 48, 64]})

    work = grouped_gemm_lane_work_of_profiling_rows(recorded)

    assert list(work.local_padded_rows) == [16, 32, 48, 64]
    assert (work.domain_routed_rows == recorded.num_tokens * recorded.router_topk).all()


@pytest.mark.parametrize("table", TABLES_WITH_PADDED_COUNT)
def test_ep_lane_and_profiling_row_give_the_same_counts(table):
    frame = read_table(table)
    frame = frame[frame.load_distribution == "balanced"]
    sampled = frame.groupby("expert_parallel_size").sample(n=SAMPLED_ROWS_PER_EP_SIZE, random_state=0)

    work = grouped_gemm_lane_work_of_profiling_rows(sampled)

    assert sampled.expert_parallel_size.nunique() == 2
    for row, row_work in zip(sampled.to_dict("records"), work.to_dict("records")):
        domain = materialize_balanced_ep_workload(
            routing_token_count=int(row["num_tokens"]),
            router_topk=int(row["router_topk"]),
            total_expert_num=int(row["num_experts"]),
            moe_expert_parallel_size=int(row["expert_parallel_size"]),
        )
        lanes = split_global_expert_tokens_into_lanes(
            dict(domain.global_per_expert_tokens),
            total_expert_num=int(row["num_experts"]),
            moe_expert_parallel_size=int(row["expert_parallel_size"]),
            router_topk=int(row["router_topk"]),
        )
        profiled_lane = next(
            lane for lane in lanes if lane.routed_token_count == row["total_routed_tokens"]
        )
        lane_work = grouped_gemm_lane_work_of_ep_lane(
            profiled_lane, block_size_m=int(row[grouped_gemm.BLOCK_SIZE_M_COLUMN])
        )
        assert asdict(lane_work) == row_work


def test_package_does_not_import_predictor_scheduler_or_profiling_code():
    forbidden = (
        "frontier.execution_time_predictor",
        "frontier.scheduler",
        "frontier.profiling",
    )
    for source in Path(frontier.operator_work.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            modules = (
                [alias.name for alias in node.names] if isinstance(node, ast.Import)
                else [node.module or ""] if isinstance(node, ast.ImportFrom)
                else []
            )
            assert not [name for name in modules if name.startswith(forbidden)], source.name
