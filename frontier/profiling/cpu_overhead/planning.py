"""Planning helpers for single-node CPU overhead profiling."""

from __future__ import annotations

from typing import Iterable


def resolve_single_node_tp_plan(
    requested_tp_degrees: Iterable[int],
    single_node_gpu_capacity: int | None,
) -> tuple[list[int], list[int]]:
    """Split requested TP degrees into measurable vs missing-on-single-node lists."""
    normalized_tp_degrees = sorted(set(int(tp) for tp in requested_tp_degrees))
    if not normalized_tp_degrees:
        raise ValueError("requested_tp_degrees must contain at least one TP degree.")

    invalid_tp = [tp for tp in normalized_tp_degrees if tp <= 0]
    if invalid_tp:
        raise ValueError(
            f"All tensor_parallel_degree values must be positive, got {invalid_tp}."
        )

    if single_node_gpu_capacity is None:
        return normalized_tp_degrees, []

    capacity = int(single_node_gpu_capacity)
    if capacity <= 0:
        raise ValueError(
            "single_node_gpu_capacity must be a positive integer when provided. "
            f"Got {single_node_gpu_capacity!r}."
        )

    measurable_tp = [tp for tp in normalized_tp_degrees if tp <= capacity]
    missing_tp = [tp for tp in normalized_tp_degrees if tp > capacity]
    return measurable_tp, missing_tp


def get_cpu_overhead_batch_sizes_to_profile(max_batch_size: int):
    BATCH_SIZE_SPACE = list(range(8, 64 + 1, 8)) + list(range(64, 256 + 1, 16))
    batch_size_to_profile = []
    for batch_size in BATCH_SIZE_SPACE:
        if batch_size <= max_batch_size:
            batch_size_to_profile.append(batch_size)
        else:
            break
    return batch_size_to_profile
