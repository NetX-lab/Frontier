"""Pure-CPU Step-5 DP collective row layout and dtype byte contracts."""

from __future__ import annotations

from typing import Iterable

from frontier.model_architectures import ModelArchitectureProfile

TOPK_WEIGHTS_DTYPE = "float32"

DTYPE_BYTES = {
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
    "int32": 4,
    "int64": 8,
    "float8_e4m3fn": 1,
}


def ceil_div(a: int, b: int) -> int:
    """Return ceiling integer division of ``a`` by ``b``."""
    return -(-a // b)


def bytes_per_row(columns: Iterable[int], dtypes: Iterable[str]) -> int:
    """Return total byte width of one collective tensor row."""
    return sum(c * DTYPE_BYTES[d] for c, d in zip(columns, dtypes))


def step5_dispatch_row(
    hidden_size: int,
    num_experts_per_tok: int,
    activation_dtype: str,
    fp8_group_size: int | None,
    architecture_profile: ModelArchitectureProfile,
):
    """Columns and dtypes of one row of Step5's DP dispatch AllGatherV.

    FP8 routed layers quantize activations before the gather and send one
    float32 scale per fp8_group_size columns (naive_dp_ep.py:prepare); BF16
    layers send activations. Both send the top-k weights and ids.
    """
    k = num_experts_per_tok
    topk_ids_dtype = architecture_profile.require_gathered_topk_ids_dtype()
    if fp8_group_size is None:
        return (hidden_size, k, k), (activation_dtype, TOPK_WEIGHTS_DTYPE, topk_ids_dtype)
    return (
        (hidden_size, k, k, ceil_div(hidden_size, fp8_group_size)),
        ("float8_e4m3fn", TOPK_WEIGHTS_DTYPE, topk_ids_dtype, "float32"),
    )


__all__ = [
    "DTYPE_BYTES",
    "TOPK_WEIGHTS_DTYPE",
    "bytes_per_row",
    "ceil_div",
    "step5_dispatch_row",
]
