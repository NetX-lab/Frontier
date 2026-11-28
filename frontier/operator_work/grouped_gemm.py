"""Work counts of one EP lane's grouped expert GEMM call.

With expert parallelism every rank pads the routed rows of each expert of the
EP domain, but its GEMMs compute only the blocks of its own experts, while the
activation and the final sum run over every routed row of the domain (vLLM
fused MoE with an expert map). A lane's call is therefore described by the
routed rows of the domain, the padded rows of its own experts and the number of
its experts that received rows. Without expert parallelism the lane owns the
whole domain.

The trained model of the measured path reads these padded rows, because the
measured time grows with the blocks the kernels run, and the active experts,
because the kernels read each one's weights whatever its rows. The roofline reads
``LaneRoutedRows`` instead: the routed rows without the padding, which the
kernels compute and write, so it needs neither the block size nor the padded
rows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from frontier.moe_ep_workload import EPLaneWorkload, materialize_balanced_rank_classes
from frontier.moe_routing_policy import WorkloadDistributionType

# Counters the MoE profiler records from the kernel call.
NUM_TOKENS_POST_PADDED_COLUMN = "time_stats.moe_grouped_gemm.num_tokens_post_padded"
BLOCK_SIZE_M_COLUMN = "time_stats.moe_grouped_gemm.block_size_m"
LOCAL_PADDED_ROWS_COLUMN = "time_stats.moe_grouped_gemm.local_padded_rows"


@dataclass(frozen=True)
class GroupedGEMMLaneWork:
    """Work counts of the grouped expert GEMM call of one EP lane."""

    domain_routed_rows: int
    local_padded_rows: int
    active_local_experts: int


GROUPED_GEMM_LANE_WORK_COUNTS = tuple(field.name for field in fields(GroupedGEMMLaneWork))
GROUPED_GEMM_WORK_FEATURES = ("domain_routed_rows", "local_padded_rows")


def grouped_gemm_work_counts_to_fit(trained_work: pd.DataFrame) -> tuple[str, ...]:
    """The lane work counts whose per-unit time the trained rows can separate.

    Rows in which every local expert is active cannot tell a time per active
    expert from the fixed time of the call, and rows in which every active
    expert holds one block of one size cannot tell it from the time per padded
    row. The active experts are fitted only when the fixed time and the three
    counts are linearly independent over the trained rows. Otherwise they are
    left out of the fit: a call is then priced by its routed and padded rows
    whatever the number of experts that hold them.
    """
    work = trained_work[list(GROUPED_GEMM_LANE_WORK_COUNTS)].drop_duplicates().to_numpy(dtype=float)
    terms = np.column_stack([np.ones(len(work)), work])
    if np.linalg.matrix_rank(terms) == terms.shape[1]:
        return GROUPED_GEMM_LANE_WORK_COUNTS
    return GROUPED_GEMM_WORK_FEATURES


def grouped_gemm_smallest_calls(
    router_topk: int, expert_parallel_size: int, block_size_m: int,
) -> dict[str, dict[str, int]]:
    """Work of a one-token call: its top-k rows each go to a different expert."""
    if expert_parallel_size == 1:
        local_work = GroupedGEMMLaneWork(router_topk, router_topk * block_size_m, router_topk)
        return {"lane with local rows": asdict(local_work)}
    return {
        "lane with local rows": asdict(GroupedGEMMLaneWork(router_topk, block_size_m, 1)),
        "lane without local rows": {"domain_routed_rows": router_topk},
    }


def num_tokens_post_padded(expert_token_counts: Sequence[int], block_size_m: int) -> int:
    """Routed tokens after padding each expert's tokens to a multiple of BLOCK_SIZE_M."""
    return sum(-(-int(count) // block_size_m) * block_size_m for count in expert_token_counts)


@dataclass(frozen=True)
class RoutedExpertWork:
    """The pre-routing width and, for a load-aware price, the lane's routed work."""

    step_tokens: int
    lane: EPLaneWorkload | None

    def active_step_tokens(self) -> int | None:
        """The step's token count, or None when the lane holds no routed row of its own."""
        if self.lane is not None and not self.lane.routed_token_count:
            return None
        return self.step_tokens


@dataclass(frozen=True)
class LaneRoutedRows:
    """Routed rows of one EP lane's MoE layer, without the padding to blocks.

    With expert parallelism the lane maps the domain's experts to its own,
    which adds kernels to the shuffle.
    """

    expert_parallel_size: int
    domain_routed_rows: int
    local_routed_rows: int
    active_local_experts: int


LANE_ROUTED_ROWS_COUNTS = tuple(field.name for field in fields(LaneRoutedRows))


def grouped_gemm_lane_work(
    *, domain_routed_rows: int, local_token_counts: Sequence[int], block_size_m: int
) -> GroupedGEMMLaneWork:
    """Work counts from the routed rows of each of the lane's own experts."""
    return GroupedGEMMLaneWork(
        domain_routed_rows=int(domain_routed_rows),
        local_padded_rows=num_tokens_post_padded(local_token_counts, block_size_m),
        active_local_experts=sum(count > 0 for count in local_token_counts),
    )


def grouped_gemm_lane_work_of_ep_lane(
    lane_workload: EPLaneWorkload, block_size_m: int
) -> GroupedGEMMLaneWork:
    """Work counts of a lane's routed workload at the step's BLOCK_SIZE_M."""
    return grouped_gemm_lane_work(
        domain_routed_rows=sum(lane_workload.global_token_counts),
        local_token_counts=lane_workload.local_token_counts,
        block_size_m=block_size_m,
    )


def lane_routed_rows_of_ep_lane(lane_workload: EPLaneWorkload) -> LaneRoutedRows:
    """Routed rows of a lane's routed workload."""
    return LaneRoutedRows(
        expert_parallel_size=lane_workload.moe_expert_parallel_size,
        domain_routed_rows=sum(lane_workload.global_token_counts),
        local_routed_rows=lane_workload.routed_token_count,
        active_local_experts=sum(count > 0 for count in lane_workload.local_token_counts),
    )


def _balanced_local_padded_rows(row: Mapping[str, object]) -> int | None:
    """Local padded rows of a balanced EP>1 row, when the table agrees with the routing algebra."""
    num_experts = int(row["num_experts"])
    expert_parallel_size = int(row["expert_parallel_size"])
    block_size_m = int(row[BLOCK_SIZE_M_COLUMN])
    rank_classes = materialize_balanced_rank_classes(
        routing_token_count=int(row["num_tokens"]),
        router_topk=int(row["router_topk"]),
        total_expert_num=num_experts,
        moe_expert_parallel_size=expert_parallel_size,
    )
    local_width = num_experts // expert_parallel_size
    padded_rows_by_local_rows = {}
    domain_padded_rows = 0
    for local_rows, experts_with_extra_row, base_rows in rank_classes:
        padded_rows = num_tokens_post_padded(
            [base_rows + 1] * experts_with_extra_row
            + [base_rows] * (local_width - experts_with_extra_row),
            block_size_m,
        )
        padded_rows_by_local_rows[local_rows] = padded_rows
        domain_padded_rows += padded_rows
    if domain_padded_rows != row[NUM_TOKENS_POST_PADDED_COLUMN]:
        return None
    return padded_rows_by_local_rows.get(int(row["total_routed_tokens"]))


def _local_padded_rows(row: Mapping[str, object]) -> int | None:
    if not pd.isna(row.get(LOCAL_PADDED_ROWS_COLUMN)):
        return int(row[LOCAL_PADDED_ROWS_COLUMN])
    if pd.isna(row.get(NUM_TOKENS_POST_PADDED_COLUMN)):
        return None
    if int(row["expert_parallel_size"]) == 1:
        return int(row[NUM_TOKENS_POST_PADDED_COLUMN])
    if row["load_distribution"] == WorkloadDistributionType.BALANCED.value:
        return _balanced_local_padded_rows(row)
    return None


def local_padded_rows_known(frame: pd.DataFrame) -> pd.Series:
    """Which MoE profiling rows have recorded or exactly derivable local padded rows.

    A table may record them. Otherwise they follow exactly from the recorded
    padded count of the domain in two cases: without expert parallelism, where
    the lane owns the domain, and on a balanced row with expert parallelism,
    where the balanced routing algebra gives each rank's per-expert rows. A
    balanced row counts only when that algebra reproduces the row's recorded
    domain padded count and local routed rows.
    """
    return pd.Series(
        [_local_padded_rows(row) is not None for row in frame.to_dict("records")],
        index=frame.index,
        dtype=bool,
    )


def domain_routed_rows_of_profiling_rows(frame: pd.DataFrame) -> pd.Series:
    """Routed rows of the EP domain of every row of a MoE profiling table: its tokens times their top-k."""
    return frame["num_tokens"].astype(int) * frame["router_topk"].astype(int)


def grouped_gemm_lane_work_of_profiling_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Work counts of every row of a MoE profiling table, indexed like ``frame``.

    Raises when a row's local padded rows are neither recorded nor exactly
    derivable; select rows with :func:`local_padded_rows_known` first.
    """
    work = []
    rows_without_local_padded_rows = 0
    for row in frame.to_dict("records"):
        local_padded_rows = _local_padded_rows(row)
        if local_padded_rows is None:
            rows_without_local_padded_rows += 1
            continue
        work.append(
            asdict(
                GroupedGEMMLaneWork(
                    domain_routed_rows=int(row["num_tokens"]) * int(row["router_topk"]),
                    local_padded_rows=local_padded_rows,
                    active_local_experts=round(
                        row["expert_utilization"] * row["num_experts_per_device"]
                    ),
                )
            )
        )
    if rows_without_local_padded_rows:
        raise ValueError(
            f"{rows_without_local_padded_rows} of {len(frame)} MoE rows have no recorded or exactly "
            "derivable local padded rows; they need a table that records "
            f"{LOCAL_PADDED_ROWS_COLUMN}"
        )
    return pd.DataFrame(work, index=frame.index, columns=list(GROUPED_GEMM_LANE_WORK_COUNTS))


def lane_routed_rows_of_profiling_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Routed rows of every row of a MoE profiling table, indexed like ``frame``.

    The profiler records the tokens of the domain and their top-k, the lane's
    own routed rows (``total_routed_tokens``) and the fraction of its experts
    that received rows.
    """
    return pd.DataFrame(
        {
            "expert_parallel_size": frame["expert_parallel_size"].astype(int),
            "domain_routed_rows": domain_routed_rows_of_profiling_rows(frame),
            "local_routed_rows": frame["total_routed_tokens"].astype(int),
            "active_local_experts": (frame["expert_utilization"] * frame["num_experts_per_device"])
            .round()
            .astype(int),
        },
        index=frame.index,
        columns=list(LANE_ROUTED_ROWS_COUNTS),
    )
