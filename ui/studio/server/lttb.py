"""Largest-Triangle-Three-Buckets (LTTB) downsampling for large simulation time series."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def lttb_downsample(
    points: Sequence[tuple[float, float]], threshold: int
) -> list[tuple[float, float]]:
    """Downsample finite (x, y) pairs to at most ``threshold`` points preserving peaks & valleys."""
    raw_n = len(points)
    if threshold <= 0 or raw_n == 0:
        return []

    if isinstance(points, np.ndarray) and points.ndim == 2 and points.shape[1] == 2:
        arr = np.asarray(points, dtype=np.float64)
    else:
        arr = np.fromiter(
            (v for pair in points for v in pair),
            dtype=np.float64,
            count=2 * raw_n,
        ).reshape(raw_n, 2)

    finite_mask = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
    if not np.all(finite_mask):
        arr = arr[finite_mask]

    n = len(arr)
    if n == 0:
        return []
    if threshold >= n:
        return list(zip(arr[:, 0].tolist(), arr[:, 1].tolist()))
    if threshold < 3:
        clipped = arr[:threshold]
        return list(zip(clipped[:, 0].tolist(), clipped[:, 1].tolist()))

    xs = arr[:, 0]
    ys = arr[:, 1]

    out_indices = np.empty(threshold, dtype=np.int64)
    out_indices[0] = 0
    out_indices[-1] = n - 1

    bucket_size = (n - 2) / (threshold - 2)
    edges = np.floor(np.arange(threshold, dtype=np.float64) * bucket_size).astype(np.int64) + 1
    edges = np.minimum(edges, n)

    # Prefix sums for O(1) next-bucket mean lookups
    cs_x = np.empty(n + 1, dtype=np.float64)
    cs_y = np.empty(n + 1, dtype=np.float64)
    cs_x[0] = 0.0
    cs_y[0] = 0.0
    np.cumsum(xs, out=cs_x[1:])
    np.cumsum(ys, out=cs_y[1:])

    a_idx = 0
    for i in range(threshold - 2):
        avg_start = int(edges[i + 1])
        avg_end = int(edges[i + 2])
        if avg_start < avg_end:
            inv_cnt = 1.0 / (avg_end - avg_start)
            avg_x = (cs_x[avg_end] - cs_x[avg_start]) * inv_cnt
            avg_y = (cs_y[avg_end] - cs_y[avg_start]) * inv_cnt
        else:
            avg_x = xs[n - 1]
            avg_y = ys[n - 1]

        range_start = int(edges[i])
        range_end = min(int(edges[i + 1]), n - 1)
        if range_start >= range_end:
            range_end = min(range_start + 1, n - 1)

        ax = xs[a_idx]
        ay = ys[a_idx]

        bx = xs[range_start:range_end]
        by = ys[range_start:range_end]
        areas = np.abs((ax - avg_x) * (by - ay) - (ax - bx) * (avg_y - ay))
        a_idx = range_start + int(np.argmax(areas))
        out_indices[i + 1] = a_idx

    selected = arr[out_indices]
    return list(zip(selected[:, 0].tolist(), selected[:, 1].tolist()))
