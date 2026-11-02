"""Diagnostic only (D31.13 follow-up): native DP transport spread over the 8 TP rails, and the
dependence of DP collective end times on the arrival order of the DP peers.

Usage: python rail_and_end_probe.py <compact export .json.gz>

Clock offsets are the per-rank median of DP collective end differences, as in
dp_wait_decomposition.py. Arrival order is the order of the aligned starts.
"""
import gzip
import json
import statistics
import sys
from collections import defaultdict

from tests.integration.step5_pd import native_decode_critical_path as native

MAX_CLOCK_OFFSET_US, MOE_LAYERS, DP_SIZE, TP_SIZE = 6000., 88, 4, 8

with gzip.open(sys.argv[1], "rt") as handle:
    exports = json.load(handle)
groups, _ = native.match_steps({(i["dp"], i["tp"]): i["steps"] for i in exports}, MAX_CLOCK_OFFSET_US, MOE_LAYERS)
rail_sums, max_minus_mean = defaultdict(list), defaultdict(list)
end_deviation, wait_by_order = defaultdict(list), defaultdict(list)
for group, _ in groups:
    order = {rank: list(native.collective_indices(step["kernels"])) for rank, step in group.items()}
    prefix = list(native.collective_indices(group[0, 0]["kernels"]).values()).index("dp_all_gather")
    kernel = lambda rank, ordinal: group[rank]["kernels"][order[rank][ordinal]]
    end = lambda rank, ordinal: kernel(rank, ordinal)[0] + kernel(rank, ordinal)[1]
    dp_ordinals = [prefix + 5 * layer + call for layer in range(MOE_LAYERS) for call in (0, 1)]
    offset = {(dp, rail): statistics.median(end((0, rail), o) - end((dp, rail), o) for o in dp_ordinals)
              for rail in range(TP_SIZE) for dp in range(DP_SIZE)}
    sums, spread = defaultdict(float), defaultdict(float)
    for layer in range(MOE_LAYERS):
        for call, ordinal in (("dispatch", prefix + 5 * layer), ("combine", prefix + 5 * layer + 1)):
            transport = [min(kernel((dp, rail), ordinal)[1] for dp in range(DP_SIZE)) for rail in range(TP_SIZE)]
            for rail in range(TP_SIZE):
                sums[call, rail] += transport[rail]
            spread[call] += max(transport) - statistics.fmean(transport)
            for rail in range(TP_SIZE):
                starts = [kernel((dp, rail), ordinal)[0] + offset[dp, rail] for dp in range(DP_SIZE)]
                ends = [end((dp, rail), ordinal) + offset[dp, rail] for dp in range(DP_SIZE)]
                durations = [kernel((dp, rail), ordinal)[1] for dp in range(DP_SIZE)]
                for position, dp in enumerate(sorted(range(DP_SIZE), key=lambda d: starts[d])):
                    end_deviation[call, position].append(ends[dp] - statistics.fmean(ends))
                    wait_by_order[call, position].append(durations[dp] - min(durations))
    for call in ("dispatch", "combine"):
        rail_sums[call].append([sums[call, rail] / 1000 for rail in range(TP_SIZE)])
        max_minus_mean[call].append(spread[call] / 1000)
print("steps", len(groups))
for call in ("dispatch", "combine"):
    print(call, "median per-rail transport sum (ms)",
          [round(statistics.median(step[rail] for step in rail_sums[call]), 2) for rail in range(TP_SIZE)])
    print(call, "sum over layers of (max - mean) rail transport (ms): median",
          round(statistics.median(max_minus_mean[call]), 3), "mean", round(statistics.fmean(max_minus_mean[call]), 3))
    for position in range(DP_SIZE):
        deviation, wait = end_deviation[call, position], wait_by_order[call, position]
        print(call, "arrival position", position, "aligned end - mean end (us): mean", round(statistics.fmean(deviation), 2),
              "median", round(statistics.median(deviation), 2), "| duration - min (us): mean", round(statistics.fmean(wait), 2))
