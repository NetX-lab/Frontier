"""Diagnostic only (D31.13 follow-up): where the late DP peer of the expert phase spends its extra time.

Usage: python expert_phase_kernels.py <compact export .json.gz>

The expert phase of a rank is the interval from the end of its dispatch
(AllGather) to the start of its combine (ReduceScatter), on its own clock.
In each step and on each TP rail, the late peer is the DP peer with the largest
mean expert-phase length over the 88 MoE layers. For that peer, the excess over
the mean of the four peers is split into kernel busy time (union of kernel
intervals inside the phase) and idle time, and the busy excess is attributed to
kernel names.

Per step, the script also sums over layers the mean and the maximum over all
32 ranks of the expert-phase length. The maximum is the quantity a per-layer
maximum over EP lanes of routed expert time stands for.
"""
import gzip
import json
import statistics
import sys
from collections import defaultdict

from tests.integration.step5_pd import native_decode_critical_path as native

MAX_CLOCK_OFFSET_US, MOE_LAYERS, DP_SIZE, TP_SIZE = 6000., 88, 4, 8


def busy_us(kernels, lower, upper):
    """Length of the union of kernel intervals clipped to [lower, upper]."""
    total, cursor = 0., lower
    for start, duration in sorted((k[0], k[1]) for k in kernels):
        begin, finish = max(start, cursor), min(start + duration, upper)
        if finish > begin:
            total += finish - begin
            cursor = finish
    return total


with gzip.open(sys.argv[1], "rt") as handle:
    exports = json.load(handle)
groups, _ = native.match_steps({(i["dp"], i["tp"]): i["steps"] for i in exports}, MAX_CLOCK_OFFSET_US, MOE_LAYERS)
excess = defaultdict(list)
by_name = defaultdict(float)
step_sums = defaultdict(list)
late_steps = 0
for group, _ in groups:
    phases = {}
    for rank, step in group.items():
        kernels = step["kernels"]
        order = list(native.collective_indices(kernels))
        prefix = list(native.collective_indices(kernels).values()).index("dp_all_gather")
        rows = []
        for layer in range(MOE_LAYERS):
            dispatch, combine = kernels[order[prefix + 5 * layer]], kernels[order[prefix + 5 * layer + 1]]
            lower, upper = dispatch[0] + dispatch[1], combine[0]
            inside = [k for k in kernels[order[prefix + 5 * layer] + 1:order[prefix + 5 * layer + 1]]]
            busy = busy_us(inside, lower, upper)
            names = defaultdict(float)
            for k in inside:
                names[k[2][:90]] += k[1]
            rows.append((upper - lower, busy, names))
        phases[rank] = rows
    step_sums["mean_over_ranks_ms"].append(
        sum(statistics.fmean(rows[layer][0] for rows in phases.values()) for layer in range(MOE_LAYERS)) / 1000)
    step_sums["max_over_ranks_ms"].append(
        sum(max(rows[layer][0] for rows in phases.values()) for layer in range(MOE_LAYERS)) / 1000)
    step_sums["max_over_ranks_busy_ms"].append(
        sum(max(rows[layer][1] for rows in phases.values()) for layer in range(MOE_LAYERS)) / 1000)
    for rail in range(TP_SIZE):
        peers = [(dp, rail) for dp in range(DP_SIZE)]
        length = {p: statistics.fmean(r[0] for r in phases[p]) for p in peers}
        late = max(peers, key=length.get)
        mean = lambda f: statistics.fmean(statistics.fmean(f(r) for r in phases[p]) for p in peers)
        late_mean = lambda f: statistics.fmean(f(r) for r in phases[late])
        gap = late_mean(lambda r: r[0]) - mean(lambda r: r[0])
        busy = late_mean(lambda r: r[1]) - mean(lambda r: r[1])
        excess["phase_us"].append(gap)
        excess["busy_us"].append(busy)
        excess["idle_us"].append(gap - busy)
        excess["late_phase_us"].append(late_mean(lambda r: r[0]))
        excess["late_busy_us"].append(late_mean(lambda r: r[1]))
        names = {n for p in peers for r in phases[p] for n in r[2]}
        for n in names:
            by_name[n] += (late_mean(lambda r: r[2].get(n, 0.)) - mean(lambda r: r[2].get(n, 0.)))
        late_steps += 1
print("steps", len(groups), "rail-steps", late_steps)
for key in ("late_phase_us", "late_busy_us", "phase_us", "busy_us", "idle_us"):
    values = excess[key]
    print(f"{key:14s} per layer: mean {statistics.fmean(values):7.2f}  median {statistics.median(values):7.2f}")
for key, values in step_sums.items():
    print(f"expert phase per step, sum over layers of the {key}: mean {statistics.fmean(values):6.2f}  median {statistics.median(values):6.2f}")
print("kernel names with the largest busy excess per layer (us, mean over rail-steps):")
for name, value in sorted(by_name.items(), key=lambda item: -abs(item[1]))[:8]:
    print(f"  {value / late_steps:7.2f}  {name}")
