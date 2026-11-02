"""Diagnostic only: per-width base, timed and profiled prices, and per-step DP sums.

Usage: python price_table.py <unheld_diagnostic.json> <download root> <output JSON>

Reads the A5 (timed vs profiled P1 rule) and A6 (P1 vs native rule, profiled)
comparisons from unheld_replay_diagnostic.py, the base tables
data/profiling/network/h200_dgx/step5_tp8_dp{4,2}/summary.csv, and each run's
sequence_totals.csv. A step's DP sum is 85 FP8 + 3 BF16 dispatches + 88 combines.
"""

import csv
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics
import sys

diagnostic, downloads, output = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
RUNS = {"dp4": "d31_13_p1_dp4_20261102a", "dp2": "d31_13_p1_dp2_20261102a"}
COUNTS = {"moe_dispatch_all_gatherv_fp8": 85, "moe_dispatch_all_gatherv_bf16": 3, "moe_combine_reduce_scatterv": 88}
gates = json.loads(diagnostic.read_text())["gates"]


def key(identity):
    match = re.match(r"\('(dp\d)', 'graph_decode_b(\d+):spin=1:expert=1'\) (\S+)", identity)
    return match.group(1), int(match.group(2)), match.group(3)


prices = defaultdict(dict)
for item in gates["A5"]["comparisons"]:
    prices[key(item["identity"])].update(timed=item["value"], profiled_p1=item["reference"])
for item in gates["A6"]["comparisons"]:
    prices[key(item["identity"])]["profiled_native_rule"] = item["reference"]
for geometry in RUNS:
    rows = csv.DictReader(open(f"data/profiling/network/h200_dgx/step5_tp8_{geometry}/summary.csv"))
    base = defaultdict(list)
    for row in rows:
        match = re.fullmatch(r"graph_decode_b(\d+)", row["scenario"])
        if match and row["call"] in COUNTS:
            base[geometry, int(match.group(1)), row["call"]].append(float(row["median_us"]))
    for point, values in base.items():
        if point in prices:
            prices[point]["base"] = statistics.median(values)

steps = []
for geometry, run in RUNS.items():
    totals = defaultdict(list)
    for row in csv.DictReader(open(downloads / run / "collectives/sequence_totals.csv")):
        if row["case"].endswith(":spin=1:expert=1"):
            totals[int(row["scenario"].rsplit("b", 1)[1])].append(float(row["plain_us"]) - float(row["spin_only_us"]))
    for width, values in sorted(totals.items()):
        step = dict(geometry=geometry, width=width, plain_collective_us=statistics.median(values))
        for kind in ("base", "timed", "profiled_p1"):
            if all(kind in prices[geometry, width, call] for call in COUNTS):
                step[f"{kind}_dp_us"] = sum(n * prices[geometry, width, call][kind] for call, n in COUNTS.items())
        step["residual_tp_logits_us"] = step["plain_collective_us"] - step["profiled_p1_dp_us"]
        steps.append(step)
result = dict(diagnostic_only=True,
              prices=[dict(geometry=g, width=w, call=c, **v) for (g, w, c), v in sorted(prices.items())],
              steps=steps)
output.write_text(json.dumps(result, indent=1) + "\n")
for step in steps:
    print(json.dumps(step))
