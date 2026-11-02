"""Diagnostic only (D31.13 follow-up): split decode DP collective time into transport and peer wait.

Usage:
  python dp_wait_decomposition.py native <compact export .json.gz> --model-config <json> --output <json>
  python dp_wait_decomposition.py profiled <sequence_profiled.jsonl> --scenario <name> --model-config <json> --output <json>

On each TP rail, the DP peers of one dispatch (AllGather) or combine
(ReduceScatter) call are assumed to finish at the same instant. Under that
assumption, and on each rank's own clock:
- transport is the shortest peer kernel, that of the last peer to arrive;
- the wait of a peer is its kernel duration minus transport;
- the gap before the call on a peer (end of the previous DP collective on that
  rank to the start of this one) explains the wait: wait = largest gap - own gap.
The output records how well the assumption holds: the spread of collective ends
after a constant per-rank clock offset, and the measured wait minus the
gap-explained wait.

Under the same assumption, the lateness of a peer within one call is the mean
peer duration minus its own duration (clock-free; it averages to zero over the
peers). The mean peer wait of a step then splits exactly into a systematic
part, layers x (largest per-engine mean lateness - mean of the per-engine mean
lateness), and a per-layer variation part, the remainder. Dispatch lateness
comes from the attention phase, combine lateness from the expert phase. The
layer-0 dispatch has no previous DP collective; its wait (step-start skew plus
dense-prefix variation) is reported on its own. The share of calls in which
each engine arrives last is reported as a second, estimate-free view of the
same split.

Collective ends depend on the arrival order by a few microseconds (ring
propagation), so per-call lateness carries a bias of that size; over 87 layers
it bounds the systematic part to within a few tenths of a millisecond.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics

from frontier.profiling.collectives.decode_sequence import BF16_DISPATCH, FP8_DISPATCH
from frontier.profiling.collectives.decode_sequence_profile import collective_indices as profiled_indices
from frontier.profiling.collectives.vllm_forward_collectives import ModelShape
from tests.integration.step5_pd import native_decode_critical_path as native

LAYER_KINDS = ("dp_all_gather", "dp_reduce_scatter", "tp_all_reduce", "tp_all_reduce", "tp_all_reduce")


def split_variation(lateness: list[list[float]], last: list[int]) -> dict:
    """lateness[layer][engine] -> exact split of sum(max - mean) into systematic and per-layer parts."""
    layers, engines = len(lateness), len(lateness[0])
    engine_means = [statistics.fmean(row[d] for row in lateness) for d in range(engines)]
    total = sum(max(row) - statistics.fmean(row) for row in lateness)
    systematic = layers * (max(engine_means) - statistics.fmean(engine_means))
    return {"mean_wait_us": total, "systematic_us": systematic,
            "per_layer_variation_us": total - systematic, "engine_mean_lateness_us": engine_means,
            "last_arriver_share": [count / layers for count in last]}


def group_decomposition(group: dict, layer_dispatch: tuple[str, ...], classify) -> dict:
    kinds = {rank: classify(step["kernels"]) for rank, step in group.items()}
    first = list(next(iter(kinds.values())).values())
    prefix = first.index("dp_all_gather")
    expected = ["tp_all_reduce"] * prefix + list(LAYER_KINDS) * len(layer_dispatch) + ["tp_all_gather"]
    if any(list(values.values()) != expected for values in kinds.values()):
        raise ValueError("Collective sequence differs from the dense prefix + 88 MoE layer layout")
    order = {rank: list(values) for rank, values in kinds.items()}
    dp_size = 1 + max(rank[0] for rank in group)
    tp_size = 1 + max(rank[1] for rank in group)

    def kernel(rank, ordinal):
        return group[rank]["kernels"][order[rank][ordinal]]

    def end(rank, ordinal):
        start, duration = kernel(rank, ordinal)[:2]
        return start + duration

    dp_ordinals = [prefix + 5 * layer + call for layer in range(len(layer_dispatch)) for call in (0, 1)]
    rails, critical = [], defaultdict(float)
    for rail in range(tp_size):
        members = [(dp, rail) for dp in range(dp_size)]
        offsets = [statistics.median(end(members[0], o) - end(m, o) for o in dp_ordinals) for m in members]
        end_spreads = [max(end(m, o) + offset for m, offset in zip(members, offsets))
                       - min(end(m, o) + offset for m, offset in zip(members, offsets)) for o in dp_ordinals]
        starts = [group[m]["kernels"][0][0] + offset for m, offset in zip(members, offsets)]
        sums, residuals = defaultdict(float), []
        lateness = {"dispatch": [], "combine": []}
        last = {"dispatch": [0] * dp_size, "combine": [0] * dp_size}
        for layer, dispatch in enumerate(layer_dispatch):
            a_ord = prefix + 5 * layer
            for call, ordinal, previous in (("dispatch", a_ord, a_ord - 4 if layer else None),
                                            ("combine", a_ord + 1, a_ord)):
                durations = [kernel(m, ordinal)[1] for m in members]
                transport = min(durations)
                waits = [duration - transport for duration in durations]
                name = dispatch if call == "dispatch" else "combine"
                sums[f"transport_{name}"] += transport
                sums[f"duration_{name}"] += statistics.fmean(durations)
                if previous is None:
                    sums["mean_wait_dispatch_layer0"] += statistics.fmean(waits)
                    prefix_lengths = [kernel(m, ordinal)[0] - group[m]["kernels"][0][0] for m in members]
                    continue
                sums[f"mean_wait_{call}"] += statistics.fmean(waits)
                lateness[call].append([statistics.fmean(durations) - d for d in durations])
                last[call][durations.index(transport)] += 1
                gaps = [kernel(m, ordinal)[0] - end(m, previous) for m in members]
                residuals.extend(w - (max(gaps) - g) for w, g in zip(waits, gaps))
        rails.append({
            "rail": rail, "clock_offsets_us": offsets,
            "end_spread_p50_us": statistics.median(end_spreads),
            "end_spread_p99_us": sorted(end_spreads)[int(.99 * len(end_spreads))],
            "start_skew_us": max(starts) - min(starts),
            "prefix_length_us": prefix_lengths,
            "wait_minus_gap_explained_mean_us": statistics.fmean(residuals),
            "wait_minus_gap_explained_abs_p50_us": statistics.median(abs(r) for r in residuals),
            "sums_us": dict(sums),
            "dispatch_split": split_variation(lateness["dispatch"], last["dispatch"]),
            "combine_split": split_variation(lateness["combine"], last["combine"])})
    # Native rule (decode_sequence_profile): per engine and layer, the rank
    # with the latest start of the first TP all-reduce after the combine.
    for dp in range(dp_size):
        members = [(dp, tp) for tp in range(tp_size)]
        for layer, dispatch in enumerate(layer_dispatch):
            a_ord = prefix + 5 * layer
            rank = max(members, key=lambda m: kernel(m, a_ord + 2)[0])
            peers = [(peer, rank[1]) for peer in range(dp_size)]
            for call, ordinal in (("dispatch", a_ord), ("combine", a_ord + 1)):
                duration = kernel(rank, ordinal)[1]
                transport = min(kernel(p, ordinal)[1] for p in peers)
                wait = duration - transport
                name = dispatch if call == "dispatch" else "combine"
                critical[f"duration_{name}"] += duration / dp_size
                critical[f"transport_{name}"] += transport / dp_size
                key = "dispatch_layer0" if call == "dispatch" and layer == 0 else call
                critical[f"wait_{key}"] += wait / dp_size
    return {"decode_requests": [group[(dp, 0)]["decode"] for dp in range(dp_size)],
            "rails": rails, "critical_rank_sums_us": dict(critical)}


def step_summary(record: dict) -> dict:
    """Per step, in ms: rail-mean values and the critical-rank (native rule) values."""
    rails = record["rails"]

    def mean(getter):
        return statistics.fmean(getter(r) for r in rails) / 1000

    sums = lambda key: mean(lambda r: r["sums_us"].get(key, 0.))
    critical = {k: v / 1000 for k, v in record["critical_rank_sums_us"].items()}
    both = lambda key: critical.get(f"{key}_{FP8_DISPATCH}", 0.) + critical.get(f"{key}_{BF16_DISPATCH}", 0.)
    transport_dispatch = sums(f"transport_{FP8_DISPATCH}") + sums(f"transport_{BF16_DISPATCH}")
    transport_combine = sums("transport_combine")
    engines = len(record["decode_requests"])

    def shares(call):
        return [statistics.fmean(r[f"{call}_split"]["last_arriver_share"][d] for r in rails) for d in range(engines)]

    return {
        "decode_requests": record["decode_requests"],
        "transport_dispatch_ms": transport_dispatch,
        "transport_combine_ms": transport_combine,
        "mean_wait_dispatch_layer0_ms": sums("mean_wait_dispatch_layer0"),
        "mean_wait_dispatch_layers1_ms": sums("mean_wait_dispatch"),
        "mean_wait_combine_ms": sums("mean_wait_combine"),
        "dispatch_systematic_ms": mean(lambda r: r["dispatch_split"]["systematic_us"]),
        "dispatch_per_layer_variation_ms": mean(lambda r: r["dispatch_split"]["per_layer_variation_us"]),
        "combine_systematic_ms": mean(lambda r: r["combine_split"]["systematic_us"]),
        "combine_per_layer_variation_ms": mean(lambda r: r["combine_split"]["per_layer_variation_us"]),
        "critical_duration_dispatch_ms": both("duration"),
        "critical_duration_combine_ms": critical.get("duration_combine", 0.),
        "critical_rail_excess_dispatch_ms": both("transport") - transport_dispatch,
        "critical_rail_excess_combine_ms": critical.get("transport_combine", 0.) - transport_combine,
        "critical_wait_dispatch_layer0_ms": critical.get("wait_dispatch_layer0", 0.),
        "critical_wait_dispatch_layers1_ms": critical.get("wait_dispatch", 0.),
        "critical_wait_combine_ms": critical.get("wait_combine", 0.),
        "start_skew_us": statistics.fmean(r["start_skew_us"] for r in rails),
        "prefix_length_spread_us": statistics.fmean(max(r["prefix_length_us"]) - min(r["prefix_length_us"])
                                                    for r in rails),
        "end_spread_p50_us": statistics.median(r["end_spread_p50_us"] for r in rails),
        "end_spread_p99_max_us": max(r["end_spread_p99_us"] for r in rails),
        "wait_minus_gap_explained_mean_us": statistics.fmean(r["wait_minus_gap_explained_mean_us"] for r in rails),
        "dispatch_top_last_arriver_share": max(shares("dispatch")),
        "combine_top_last_arriver_share": max(shares("combine")),
        "dispatch_last_arriver_share": shares("dispatch"),
        "combine_last_arriver_share": shares("combine"),
        "dispatch_engine_mean_lateness_us": [
            statistics.fmean(r["dispatch_split"]["engine_mean_lateness_us"][d] for r in rails) for d in range(engines)],
        "combine_engine_mean_lateness_us": [
            statistics.fmean(r["combine_split"]["engine_mean_lateness_us"][d] for r in rails) for d in range(engines)]}


def aggregate(rows: list[dict], reduce) -> dict:
    return {key: reduce(row[key] for row in rows) for key in rows[0] if isinstance(rows[0][key], float)}


def layer_dispatch_from(model_config: Path) -> tuple[str, ...]:
    model = ModelShape.from_hf_config(json.loads(model_config.read_text()))
    return tuple(FP8_DISPATCH if layer in model.fp8_moe_layers else BF16_DISPATCH
                 for layer in model.moe_layer_ids())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("native", "profiled"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--scenario", help="Profiled scenario name, for example graph_decode_b16")
    parser.add_argument("--max-clock-offset-us", type=float, default=6000.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    layer_dispatch = layer_dispatch_from(args.model_config)
    records = []
    if args.source == "native":
        with gzip.open(args.path, "rt") as handle:
            exports = json.load(handle)
        ranks = {(item["dp"], item["tp"]): item["steps"] for item in exports}
        groups, matching = native.match_steps(ranks, args.max_clock_offset_us, len(layer_dispatch))
        for group, _ in groups:
            records.append(group_decomposition(group, layer_dispatch, native.collective_indices))
    else:
        if not args.scenario:
            parser.error("--scenario is required for profiled replays")
        matching = {"case_prefix": f"{args.scenario}:spin=1:expert=1"}
        with args.path.open() as handle:
            for line in handle:
                replay = json.loads(line)
                if replay["case"] != matching["case_prefix"]:
                    continue
                group = {(r["dp"], r["tp"]): r["steps"][0] for r in replay["exports"]}
                records.append(group_decomposition(group, layer_dispatch, profiled_indices))
    if not records:
        raise ValueError("No complete step or replay was decomposed")
    steps = [step_summary(record) for record in records]
    buckets = defaultdict(list)
    for step in steps:
        buckets[max(step["decode_requests"])].append(step)
    result = {"diagnostic_only": True, "source": args.source, "path": str(args.path),
              "matching": matching, "steps_decomposed": len(steps),
              "mean_all_steps": aggregate(steps, statistics.fmean),
              "median_all_steps": aggregate(steps, statistics.median),
              "median_by_max_requests_per_engine": {f"max_req{k}": {"steps": len(v), **aggregate(v, statistics.median)}
                                                    for k, v in sorted(buckets.items())},
              "steps": steps, "records": records}
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("steps_decomposed", "mean_all_steps", "median_all_steps")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
