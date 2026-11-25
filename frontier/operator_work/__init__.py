"""Operator work counts: the physical counts that say how much one operator call has to do.

Each count has one definition here. The trained predictors and the roofline
timing mode read the same counts, from a batch at run time and from a profiling
row at training time.
"""

from frontier.operator_work.attention import (
    ATTENTION_WORK_COUNTS,
    AttentionWork,
    attention_work,
    attention_work_of_batch,
    attention_work_of_profiling_rows,
)
from frontier.operator_work.grouped_gemm import (
    GROUPED_GEMM_LANE_WORK_COUNTS,
    GroupedGEMMLaneWork,
    grouped_gemm_lane_work,
    grouped_gemm_lane_work_of_ep_lane,
    grouped_gemm_lane_work_of_profiling_rows,
    local_padded_rows_known,
)

__all__ = [
    "ATTENTION_WORK_COUNTS",
    "AttentionWork",
    "GROUPED_GEMM_LANE_WORK_COUNTS",
    "GroupedGEMMLaneWork",
    "attention_work",
    "attention_work_of_batch",
    "attention_work_of_profiling_rows",
    "grouped_gemm_lane_work",
    "grouped_gemm_lane_work_of_ep_lane",
    "grouped_gemm_lane_work_of_profiling_rows",
    "local_padded_rows_known",
]
