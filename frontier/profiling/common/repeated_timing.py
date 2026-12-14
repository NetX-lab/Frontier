"""Validate the per-call timing summary before publishing a listed measurement."""

import numpy as np

MIN_TIMED_REPEATS = 5


def check_repeated_timing(rows, operation):
    columns = [f"time_stats.{operation}.{name}" for name in ("min", "median", "max", "std", "count")]
    times = rows[columns].to_numpy(dtype=float)
    low, median, high, spread, count = times.T
    valid = (
        np.isfinite(times).all(axis=1)
        & (count >= MIN_TIMED_REPEATS)
        & (count == np.floor(count))
        & (low >= 0)
        & (median > 0)
        & (low <= median)
        & (median <= high)
        & (spread >= 0)
    )
    if not valid.all():
        raise ValueError(
            f"{operation}: invalid timing or fewer than {MIN_TIMED_REPEATS} timed calls "
            f"at rows {rows.index[~valid].tolist()[:5]}"
        )
