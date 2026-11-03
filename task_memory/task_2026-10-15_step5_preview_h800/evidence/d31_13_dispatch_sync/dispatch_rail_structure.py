"""Diagnostic only (D31.13 follow-up 3): per-layer, per-rail structure of decode DP collectives.

Usage:
  python dispatch_rail_structure.py native <compact export .json.gz> --model-config <json>
      --base-time-ns <Kineto baseTimeNanoseconds> --elevated-threshold-us <us> --stall-threshold-us <us>
      --output <json>
  python dispatch_rail_structure.py profiled <sequence_profiled.jsonl> --model-config <json>
      --elevated-threshold-us <us> --stall-threshold-us <us> --output <json>

Native steps are matched as in dp_wait_decomposition.py; profiled replays are
the P1 `*:spin=1:expert=1` cases, one group per replay.

For every step and MoE layer, the transport of a dispatch (AllGather) or
combine (ReduceScatter) on one TP rail is the shortest of its DP-peer kernel
durations, the duration of the last peer to arrive. Rail medians are taken over
all steps of a window (native) or over the replays of one case (profiled).

- Rail excess of a layer: largest rail transport minus the mean over the rails.
- Critical-rail excess and critical wait of a layer follow the native rule of
  dp_wait_decomposition.py: per engine, the rank with the latest start of the
  first TP all-reduce after the combine; their sums over layers equal the
  11-02 ledger terms.
- Elevated: a rail's transport exceeds its median by more than the elevated
  threshold. Consecutive elevated layers on one rail form a run.
- Stall call: a rail's transport exceeds its median by more than the stall
  threshold, so all DP peers of that call were inside the kernel for at least
  the transport. Excess terms are reported for layers with and without a stall.
- TP all-reduce stall: the shortest of the 8 TP-rank durations of one call
  exceeds the window median of that shortest duration by the stall threshold.
- Launch gap of a DP collective on one rank: its kernel start minus the latest
  end of the kernels before it in the same step. A late launch is a launch gap
  above the stall threshold; critical waits are reported for layers with and
  without a late launch.
- Layer-0 interval (native only): per engine, from the end of the last combine
  of the previous step on the same rank to the start of the layer-0 dispatch,
  split into device-busy time (union of kernel intervals) and idle time. The
  last combine ends at one instant for all DP peers, so the engine with the
  longest interval arrives last at layer 0, without a clock correction.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "d31_13_dp4_wait_decomposition"))

from dp_wait_decomposition import LAYER_KINDS, layer_dispatch_from  # noqa: E402
from frontier.profiling.collectives.decode_sequence_profile import collective_indices as profiled_indices  # noqa: E402
from tests.integration.step5_pd import native_decode_critical_path as native  # noqa: E402

CALLS = (("dispatch", 0), ("combine", 1))


def collective_order(group: dict, moe_layers: int, classify) -> tuple[dict, list, int]:
    kinds = {rank: classify(step["kernels"]) for rank, step in group.items()}
    first = list(next(iter(kinds.values())).values())
    prefix = first.index("dp_all_gather")
    expected = ["tp_all_reduce"] * prefix + list(LAYER_KINDS) * moe_layers + ["tp_all_gather"]
    if any(list(values.values()) != expected for values in kinds.values()):
        raise ValueError("Collective sequence differs from the dense prefix + MoE layer layout")
    return {rank: list(values) for rank, values in kinds.items()}, expected, prefix


def layer_table(group: dict, moe_layers: int, classify) -> dict:
    """Per call and layer: rail cells, critical rails per engine; per engine: TP all-reduce node transports."""
    order, sequence, prefix = collective_order(group, moe_layers, classify)
    dp_size = 1 + max(rank[0] for rank in group)
    tp_size = 1 + max(rank[1] for rank in group)

    def kernel(rank, ordinal):
        return group[rank]["kernels"][order[rank][ordinal]]

    dp_ordinals = [prefix + 5 * layer + offset for layer in range(moe_layers) for _, offset in CALLS]
    preceding_end = {}
    for rank, step in group.items():
        latest, ends = float("-inf"), []
        for start, duration in (k[:2] for k in step["kernels"]):
            ends.append(latest)
            latest = max(latest, start + duration)
        preceding_end[rank] = ends
    offsets = {}
    for rail in range(tp_size):
        for dp in range(dp_size):
            offsets[dp, rail] = statistics.median(
                sum(kernel((0, rail), o)[:2]) - sum(kernel((dp, rail), o)[:2]) for o in dp_ordinals)
    table = {call: [] for call, _ in CALLS}
    for layer in range(moe_layers):
        a_ord = prefix + 5 * layer
        critical_rails = [max(range(tp_size), key=lambda tp: kernel((dp, tp), a_ord + 2)[0]) for dp in range(dp_size)]
        for call, offset in CALLS:
            row = []
            for rail in range(tp_size):
                kernels = [kernel((dp, rail), a_ord + offset) for dp in range(dp_size)]
                row.append({"transport_us": min(k[1] for k in kernels), "start_us": kernels[0][0],
                            "durations_us": [k[1] for k in kernels],
                            "launch_gaps_us": [k[0] - preceding_end[dp, rail][order[dp, rail][a_ord + offset]]
                                               for dp, k in enumerate(kernels)],
                            "aligned_starts_us": [k[0] + offsets[dp, rail] - kernels[0][0]
                                                  for dp, k in enumerate(kernels)]})
            table[call].append({"rails": row, "critical_rails": critical_rails})
    tp_ordinals = [o for o, kind in enumerate(sequence) if kind == "tp_all_reduce"]
    table["tp_all_reduce"] = [[min(kernel((dp, tp), o)[1] for tp in range(tp_size)) for o in tp_ordinals]
                              for dp in range(dp_size)]
    table["order"], table["prefix"] = order, prefix
    return table


def busy_us(intervals: list, low: float, high: float) -> float:
    total, cursor = 0., low
    for start, end in sorted(intervals):
        start, end = max(start, cursor), min(end, high)
        if end > start:
            total += end - start
            cursor = end
    return total


def layer0_intervals(group: dict, table: dict, ranks: dict, index_of: dict) -> dict | None:
    """Per engine, medians over rails of the previous-combine-to-layer-0 interval and its busy part."""
    dp_size = 1 + max(rank[0] for rank in group)
    tp_size = 1 + max(rank[1] for rank in group)
    engines = []
    for dp in range(dp_size):
        cells = []
        for tp in range(tp_size):
            rank = (dp, tp)
            index = index_of[rank][id(group[rank])]
            if index == 0:
                return None
            previous = ranks[rank][index - 1]
            kinds = native.collective_indices(previous["kernels"])
            last_combine = previous["kernels"][max(i for i, kind in kinds.items() if kind == "dp_reduce_scatter")]
            low = last_combine[0] + last_combine[1]
            dispatch_index = table["order"][rank][table["prefix"]]
            high = group[rank]["kernels"][dispatch_index][0]
            spans = [(k[0], k[0] + k[1]) for k in previous["kernels"] + group[rank]["kernels"][:dispatch_index]]
            busy = busy_us(spans, low, high)
            cells.append((high - low, busy, high - low - busy))
        engines.append({"interval_us": statistics.median(c[0] for c in cells),
                        "busy_us": statistics.median(c[1] for c in cells),
                        "idle_us": statistics.median(c[2] for c in cells),
                        "kernels_before_dispatch": table["order"][(dp, 0)][table["prefix"]],
                        "previous_step_context": ranks[(dp, 0)][index_of[(dp, 0)][id(group[(dp, 0)])] - 1]["context"],
                        "raw_index": index_of[(dp, 0)][id(group[(dp, 0)])]})
    late = max(range(dp_size), key=lambda dp: engines[dp]["interval_us"])
    early = min(range(dp_size), key=lambda dp: engines[dp]["interval_us"])
    return {"engines": engines, "late_engine": late, "early_engine": early,
            "late_minus_early_us": engines[late]["interval_us"] - engines[early]["interval_us"],
            "late_minus_early_busy_us": engines[late]["busy_us"] - engines[early]["busy_us"],
            "late_minus_early_idle_us": engines[late]["idle_us"] - engines[early]["idle_us"]}


def runs_for(rows: list, medians: list, threshold_us: float) -> list:
    runs, current = [], {}
    for layer, row in enumerate(rows):
        mean = statistics.fmean(cell["transport_us"] for cell in row)
        for rail, cell in enumerate(row):
            if cell["transport_us"] - medians[rail] <= threshold_us:
                continue
            run = current.get(rail)
            if run and run["last_layer"] == layer - 1:
                run["last_layer"] = layer
                run["end_us"] = cell["start_us"] + cell["transport_us"]
                run["above_median_us"] += cell["transport_us"] - medians[rail]
                run["above_layer_mean_us"] += cell["transport_us"] - mean
                continue
            if run:
                runs.append(run)
            current[rail] = {"rail": rail, "first_layer": layer, "last_layer": layer,
                             "start_us": cell["start_us"], "end_us": cell["start_us"] + cell["transport_us"],
                             "above_median_us": cell["transport_us"] - medians[rail],
                             "above_layer_mean_us": cell["transport_us"] - mean}
    runs.extend(current.values())
    for run in runs:
        run["layers"] = run["last_layer"] - run["first_layer"] + 1
        run["span_ms"] = (run["end_us"] - run["start_us"]) / 1000
    return sorted(runs, key=lambda run: -run["above_median_us"])


def step_record(table: dict, medians: dict, args) -> dict:
    record = {}
    for call, _ in CALLS:
        layers = table[call]
        rows = [layer["rails"] for layer in layers]
        means = [statistics.fmean(c["transport_us"] for c in row) for row in rows]
        excess = [max(c["transport_us"] for c in row) - mean for row, mean in zip(rows, means)]
        critical_excess, critical_wait = [], []
        for layer, row, mean in zip(layers, rows, means):
            rails = layer["critical_rails"]
            critical_excess.append(statistics.fmean(row[r]["transport_us"] for r in rails) - mean)
            critical_wait.append(statistics.fmean(row[r]["durations_us"][dp] - row[r]["transport_us"]
                                                  for dp, r in enumerate(rails)))
        stalls = []
        for index, row in enumerate(rows):
            for rail, cell in enumerate(row):
                above = cell["transport_us"] - medians[call][rail]
                if above > args.stall_threshold_us:
                    starts = cell["aligned_starts_us"]
                    stalls.append({"layer": index, "rail": rail, "above_median_us": above,
                                   "durations_us": cell["durations_us"],
                                   "aligned_start_spread_us": max(starts) - min(starts),
                                   "critical_rail_count": layers[index]["critical_rails"].count(rail)})
        stall_layers = {stall["layer"] for stall in stalls}
        late_launches = [{"layer": index, "rail": rail, "dp": dp, "gap_us": gap}
                         for index, row in enumerate(rows) for rail, cell in enumerate(row)
                         for dp, gap in enumerate(cell["launch_gaps_us"]) if gap > args.stall_threshold_us]
        late_layers = {item["layer"] for item in late_launches}
        later = range(1, len(rows))
        record[call] = {
            "transport_mean_ms": sum(means) / 1000,
            "rail_excess_ms": sum(excess) / 1000,
            "rail_excess_stall_layers_ms": sum(excess[i] for i in stall_layers) / 1000,
            "critical_rail_excess_ms": sum(critical_excess) / 1000,
            "critical_rail_excess_stall_layers_ms": sum(critical_excess[i] for i in stall_layers) / 1000,
            "critical_wait_layer0_ms": critical_wait[0] / 1000,
            "critical_wait_layers1_ms": sum(critical_wait[i] for i in later) / 1000,
            "critical_wait_layers1_stall_layers_ms": sum(critical_wait[i] for i in later if i in stall_layers) / 1000,
            "critical_wait_layer0_late_launch_ms": (critical_wait[0] if 0 in late_layers else 0.) / 1000,
            "critical_wait_layers1_late_launch_ms": sum(critical_wait[i] for i in later if i in late_layers) / 1000,
            "late_launches": late_launches,
            "launch_gaps_over_200us": sum(1 for row in rows for cell in row
                                          for gap in cell["launch_gaps_us"] if gap > 200.),
            "critical_wait_layers1_spike_layers": [(i, critical_wait[i]) for i in later
                                                   if critical_wait[i] > args.wait_spike_us],
            "stalls": stalls,
            "runs": runs_for(rows, medians[call], args.elevated_threshold_us)[:5]}
    return record


def summarize(steps: list) -> dict:
    keys = [k for k, v in steps[0]["dispatch"].items() if isinstance(v, float)]
    summary = {"steps": len(steps)}
    for call, _ in CALLS:
        summary[call] = {f"mean_{k}": statistics.fmean(s[call][k] for s in steps) for k in keys}
        stalls = [stall for s in steps for stall in s[call]["stalls"]]
        summary[call].update({
            "steps_with_stall": sum(1 for s in steps if s[call]["stalls"]),
            "stall_calls": len(stalls),
            "stall_calls_at_layer0": sum(1 for stall in stalls if stall["layer"] == 0),
            "stall_rails": dict(sorted(Counter(stall["rail"] for stall in stalls).items())),
            "stall_above_median_ms": sorted((round(stall["above_median_us"] / 1000, 2) for stall in stalls),
                                            reverse=True),
            "stall_aligned_start_spread_us_median": (statistics.median(stall["aligned_start_spread_us"]
                                                                       for stall in stalls) if stalls else None)})
        late = [item for s in steps for item in s[call]["late_launches"]]
        summary[call].update({
            "steps_with_late_launch": sum(1 for s in steps if s[call]["late_launches"]),
            "late_launches": len(late),
            "late_launches_at_layer0": sum(1 for item in late if item["layer"] == 0),
            "late_launch_gaps_ms": sorted((round(item["gap_us"] / 1000, 2) for item in late), reverse=True),
            "launch_gaps_over_200us": sum(s[call]["launch_gaps_over_200us"] for s in steps)})
    summary["tp_all_reduce"] = {
        "calls": sum(s["tp_all_reduce"]["calls"] for s in steps),
        "stall_calls": sum(s["tp_all_reduce"]["stall_calls"] for s in steps),
        "max_above_median_us": max(s["tp_all_reduce"]["max_above_median_us"] for s in steps)}
    with_intervals = [s["layer0"] for s in steps if s.get("layer0")]
    if with_intervals:
        summary["layer0"] = {
            "steps": len(with_intervals),
            "late_engine_counts": dict(sorted(Counter(item["late_engine"] for item in with_intervals).items())),
            "mean_late_minus_early_ms": statistics.fmean(i["late_minus_early_us"] for i in with_intervals) / 1000,
            "mean_late_minus_early_busy_ms": statistics.fmean(i["late_minus_early_busy_us"]
                                                              for i in with_intervals) / 1000,
            "mean_late_minus_early_idle_ms": statistics.fmean(i["late_minus_early_idle_us"]
                                                              for i in with_intervals) / 1000}
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("native", "profiled"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--base-time-ns", type=int, help="Kineto baseTimeNanoseconds of the raw native traces")
    parser.add_argument("--elevated-threshold-us", type=float, required=True)
    parser.add_argument("--stall-threshold-us", type=float, required=True)
    parser.add_argument("--wait-spike-us", type=float, default=200.)
    parser.add_argument("--max-clock-offset-us", type=float, default=6000.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    moe_layers = len(layer_dispatch_from(args.model_config))
    buckets = defaultdict(list)
    if args.source == "native":
        if args.base_time_ns is None:
            parser.error("--base-time-ns is required for native traces")
        with gzip.open(args.path, "rt") as handle:
            exports = json.load(handle)
        ranks = {(item["dp"], item["tp"]): item["steps"] for item in exports}
        index_of = {rank: {id(step): i for i, step in enumerate(steps)} for rank, steps in ranks.items()}
        groups, matching = native.match_steps(ranks, args.max_clock_offset_us, moe_layers)
        for group, _ in groups:
            dp_size = 1 + max(r[0] for r in group)
            table = layer_table(group, moe_layers, native.collective_indices)
            meta = {"epoch_s": args.base_time_ns / 1e9 + group[min(group)]["ts"] / 1e6,
                    "decode_requests": [group[(dp, 0)]["decode"] for dp in range(dp_size)],
                    "layer0": layer0_intervals(group, table, ranks, index_of)}
            buckets["native"].append((meta, table))
    else:
        matching = {"case_suffix": ":spin=1:expert=1"}
        with args.path.open() as handle:
            for line in handle:
                replay = json.loads(line)
                if not replay["case"].endswith(matching["case_suffix"]):
                    continue
                group = {(int(r["dp"]), int(r["tp"])): r["steps"][0] for r in replay["exports"]}
                meta = {"case": replay["case"], "replay": replay["replay"]}
                buckets[replay["case"]].append((meta, layer_table(group, moe_layers, profiled_indices)))
    steps, summaries, medians_by_bucket = [], {}, {}
    for bucket, items in buckets.items():
        tp_size = len(items[0][1]["dispatch"][0]["rails"])
        medians = {call: [statistics.median(layer["rails"][rail]["transport_us"]
                                            for _, table in items for layer in table[call])
                          for rail in range(tp_size)] for call, _ in CALLS}
        tp_median = statistics.median(t for _, table in items for engine in table["tp_all_reduce"] for t in engine)
        medians_by_bucket[bucket] = {**medians, "tp_all_reduce_node_transport": tp_median}
        bucket_steps = []
        for ordinal, (meta, table) in enumerate(items):
            tp_above = [t - tp_median for engine in table["tp_all_reduce"] for t in engine]
            bucket_steps.append({"bucket": bucket, "ordinal": ordinal, **meta, **step_record(table, medians, args),
                                 "tp_all_reduce": {"calls": len(tp_above),
                                                   "stall_calls": sum(1 for a in tp_above if a > args.stall_threshold_us),
                                                   "max_above_median_us": max(tp_above)}})
        summaries[bucket] = summarize(bucket_steps)
        steps.extend(bucket_steps)
    result = {"diagnostic_only": True, "source": args.source, "path": str(args.path), "matching": matching,
              "elevated_threshold_us": args.elevated_threshold_us, "stall_threshold_us": args.stall_threshold_us,
              "wait_spike_us": args.wait_spike_us, "medians_us": medians_by_bucket, "summary": summaries,
              "steps": steps}
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(summaries, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
