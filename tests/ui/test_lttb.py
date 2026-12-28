import time

import numpy as np

from ui.studio.server.lttb import lttb_downsample


def test_lttb_preserves_endpoints_and_small_inputs():
    pts = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
    assert lttb_downsample(pts, 5) == pts
    assert lttb_downsample([], 10) == []


def test_lttb_preserves_sharp_spike():
    pts = [(float(i), 10.0 if i != 50 else 500.0) for i in range(100)]
    reduced = lttb_downsample(pts, 12)
    assert len(reduced) == 12
    assert reduced[0] == pts[0]
    assert reduced[-1] == pts[-1]
    assert any(y == 500.0 for _, y in reduced)


def test_lttb_performance_100k_points_under_100ms():
    xs = np.linspace(0.0, 1000.0, 100_000)
    ys = np.sin(xs) + 0.1 * np.cos(xs * 7.0)
    pts = list(zip(xs.tolist(), ys.tolist()))

    t0 = time.perf_counter()
    reduced = lttb_downsample(pts, 500)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(reduced) == 500
    assert elapsed_ms < 100.0, f"LTTB took {elapsed_ms:.1f} ms (>=100 ms budget)"


def test_lttb_filters_non_finite_values():
    pts = [
        (0.0, 1.0),
        (1.0, float("inf")),
        (2.0, 5.0),
        (3.0, float("-inf")),
        (4.0, float("nan")),
        (5.0, 2.0),
        (6.0, 10.0),
        (7.0, 3.0),
    ]
    out = lttb_downsample(pts, 4)
    assert len(out) == 4
    assert all(np.isfinite(x) and np.isfinite(y) for x, y in out)
    assert out[0] == (0.0, 1.0)
    assert out[-1] == (7.0, 3.0)

