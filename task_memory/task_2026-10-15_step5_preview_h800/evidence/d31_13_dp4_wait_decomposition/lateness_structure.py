"""Diagnostic only (D31.13 follow-up): structure of the per-call lateness in dp_wait_decomposition.py output.

Usage: python lateness_structure.py <decomposition .json> [...]

For each step, L[rail][peer] is the mean lateness of a DP peer over layers 1-87.
- engine share: variance of the per-engine means (averaged over the 8 rails)
  divided by the total variance of L. Near 1, the whole engine is late; near
  0, single ranks are late.
- persistence: per rail, how often the latest peer of a step is also the latest
  peer of the next step (0.25 for a random choice among 4 peers), and the
  latest peer's mean lateness over the whole window.
- dispatch lateness against the decode request count of the engine.
"""
import json
import statistics
import sys
from collections import Counter

SPLIT_LAYERS = 87  # MoE layers 1-87; the layer-0 dispatch is outside the split.

for path in sys.argv[1:]:
    result = json.load(open(path))
    records, steps = result["records"], result["steps"]
    rails, peers = len(records[0]["rails"]), len(steps[0]["decode_requests"])
    print(f"== {path} steps={len(steps)}")
    for call in ("dispatch", "combine"):
        lateness = [[r[f"{call}_split"]["engine_mean_lateness_us"] for r in record["rails"]] for record in records]
        shares, engine_spread = [], []
        for matrix in lateness:
            engine_means = [statistics.fmean(row[p] for row in matrix) for p in range(peers)]
            shares.append(statistics.fmean(v * v for v in engine_means)
                          / statistics.fmean(v * v for row in matrix for v in row))
            engine_spread.append(max(engine_means) - min(engine_means))
        latest = [[max(range(peers), key=lambda p: matrix[rail][p]) for matrix in lateness] for rail in range(rails)]
        repeat = statistics.fmean(sum(a == b for a, b in zip(seq, seq[1:])) / (len(seq) - 1) for seq in latest)
        window = [max(statistics.fmean(matrix[rail][p] for matrix in lateness) for p in range(peers))
                  for rail in range(rails)]
        per_step = statistics.fmean(r[f"{call}_split"]["systematic_us"] / SPLIT_LAYERS
                                    for record in records for r in record["rails"])
        print(f"  {call}: engine share median {statistics.median(shares):.2f} (min {min(shares):.2f}, max {max(shares):.2f});"
              f" engine max-min mean lateness median {statistics.median(engine_spread):.1f} us")
        print(f"  {call}: per-step latest-peer mean lateness above the peer mean {per_step:.1f} us per call;"
              f" latest peer repeated in the next step {repeat:.2f};"
              f" latest-peer share of steps per rail {[round(Counter(seq).most_common(1)[0][1] / len(seq), 2) for seq in latest]};"
              f" window-mean latest-peer lateness per rail {[round(v, 1) for v in window]} us")
    xs, ys = [], []
    for step in steps:
        mean = statistics.fmean(step["decode_requests"])
        for p, value in enumerate(step["dispatch_engine_mean_lateness_us"]):
            xs.append(step["decode_requests"][p] - mean)
            ys.append(value)
    if any(xs):
        print(f"  dispatch lateness against (requests - engine mean): correlation {statistics.correlation(xs, ys):.2f},"
              f" slope {statistics.linear_regression(xs, ys).slope:.1f} us per request")
