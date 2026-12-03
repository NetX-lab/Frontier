"""Diagnose native decode phases across all TP/DP ranks; never a prediction input.

This extends the D31 DP2 scratch analysis to the DP4 allgather/reduce-scatter
path. Rank timelines are matched by their ordered collective endpoints, with
one-to-one matches and an explicit maximum clock-offset tolerance. Within each
engine, the last rank to enter a TP collective supplies the preceding segment.
Complete steps must contain one dispatch/combine per configured backbone MoE
layer and the terminal TP logits all-gather. Overlapping device intervals count
once. DP collective duration is split into
the minimum across every DP peer at the same TP rank and the residual wait;
this is a diagnostic estimate, not an independently measured transport price.

Input is the compact per-rank kernel export produced by the existing D31
extract.py: [{dp, tp, steps: [{ts, context, decode, kernels}]}]. Every kernel is
[start_us, duration_us, name, category]. The output retains per-step closure,
matching offsets and unassigned/mixed steps so an incomplete window cannot
silently establish phase coverage.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics

from tests.integration.step5_pd import native_decode_timeline as timeline


def collective_indices(kernels: list) -> dict[int, str]:
    last_combine = max((i for i, k in enumerate(kernels) if "ReduceScatter" in k[2]), default=-1)
    result = {}
    tp_fragments = dict(timeline.KERNEL_CATEGORIES)["tp_all_reduce"]
    for i, (_, _, name, category) in enumerate(kernels):
        if category == "kernel" and any(fragment in name for fragment in tp_fragments):
            result[i] = "tp_all_reduce"
        elif "AllGather" in name:
            result[i] = "tp_all_gather" if i > last_combine else "dp_all_gather"
        elif "ReduceScatter" in name:
            result[i] = "dp_reduce_scatter"
    return result


def match_steps(ranks: dict, max_offset_us: float, moe_layers: int) -> tuple[list, dict]:
    """Match complete rank steps; reject duplicate matches and large clock offsets."""
    signatures = {}
    for rank, steps in ranks.items():
        signatures[rank] = []
        for step in steps:
            kinds = collective_indices(step["kernels"])
            ends = [step["kernels"][i][0] + step["kernels"][i][1] for i in kinds]
            sequence = tuple(kinds.values())
            counts = Counter(sequence)
            complete = (counts["dp_all_gather"] == moe_layers
                        and counts["dp_reduce_scatter"] == moe_layers
                        and counts["tp_all_gather"] == 1
                        and sequence[-1] == "tp_all_gather")
            signatures[rank].append((sequence, ends, complete))
    reference = min(ranks)
    used = defaultdict(set)
    groups, rejected = [], Counter()
    for ref_index, step in enumerate(ranks[reference]):
        sequence, ends, complete = signatures[reference][ref_index]
        if not complete:
            rejected["incomplete_forward"] += 1
            continue
        chosen, offsets = {reference: ref_index}, {reference: 0.0}
        for rank in ranks:
            if rank == reference:
                continue
            candidates = []
            for index, (other_sequence, other_ends, other_complete) in enumerate(signatures[rank]):
                if other_complete and other_sequence == sequence:
                    offset = statistics.median(a - b for a, b in zip(ends, other_ends))
                    candidates.append((abs(offset), index, offset))
            if not candidates:
                rejected["collective_sequence_mismatch"] += 1
                break
            distance, index, offset = min(candidates)
            if distance > max_offset_us:
                rejected["clock_offset_or_missing_step"] += 1
                break
            if index in used[rank]:
                rejected["duplicate_rank_step"] += 1
                break
            chosen[rank], offsets[rank] = index, offset
        else:
            for rank, index in chosen.items():
                used[rank].add(index)
            if any(ranks[rank][index]["context"] for rank, index in chosen.items()):
                rejected["mixed_prefill"] += 1
                continue
            groups.append(({rank: ranks[rank][index] for rank, index in chosen.items()}, offsets))
    return groups, {"rejected_reference_steps": dict(rejected),
                    "unmatched_steps_by_rank": {f"dp{dp}_tp{tp}": len(steps) - len(used[dp, tp])
                                                for (dp, tp), steps in ranks.items()}}


def engine_phases(group: dict, dp: int) -> dict:
    members = sorted(rank for rank in group if rank[0] == dp)
    kinds = {rank: collective_indices(step["kernels"]) for rank, step in group.items()}
    tp_calls = {rank: [i for i, kind in kinds[rank].items() if kind.startswith("tp_")]
                for rank in members}
    dp_calls = {rank: [i for i, kind in values.items() if kind.startswith("dp_")]
                for rank, values in kinds.items()}
    first = min(group[rank]["kernels"][0][0] for rank in members)
    previous_end = first
    previous_index = {rank: -1 for rank in members}
    phases, overlap = Counter(), Counter()
    end_spreads = []
    for ordinal in range(len(tp_calls[members[0]])):
        calls = {rank: group[rank]["kernels"][tp_calls[rank][ordinal]] for rank in members}
        last = max(members, key=lambda rank: calls[rank][0])
        call_start, call_duration, _, _ = calls[last]
        ends = [call[0] + call[1] for call in calls.values()]
        end_spreads.append(max(ends) - min(ends))
        if call_start < previous_end:
            raise ValueError("TP barrier starts before the previous barrier ends; alignment is unverified")
        prefix = "prefix_" if ordinal == 0 else ""
        front = previous_end
        for index in range(previous_index[last] + 1, tp_calls[last][ordinal]):
            start, duration, name, category = group[last]["kernels"][index]
            stop = min(start + duration, call_start)
            start = max(start, previous_end)
            if stop <= start:
                continue
            phases[prefix + "idle"] += max(0.0, start - front)
            advance = max(0.0, stop - max(start, front))
            kind = kinds[last].get(index)
            if kind and kind.startswith("dp_"):
                dp_ordinal = dp_calls[last].index(index)
                peers = [rank for rank in group if rank[1] == last[1]]
                shortest = min(group[rank]["kernels"][dp_calls[rank][dp_ordinal]][1] for rank in peers)
                own = min(advance, shortest)
                phases[prefix + kind] += own
                phases[prefix + kind + "_wait_estimate"] += advance - own
            else:
                kind = timeline.kernel_category({"name": name, "cat": category})
                phases[prefix + kind] += advance
            overlap[prefix + kind] += stop - start - advance
            front = max(front, stop)
        phases[prefix + "idle"] += max(0.0, call_start - front)
        phases[kinds[last][tp_calls[last][ordinal]]] += call_duration
        phases["tp_exit_skew"] += max(ends) - (call_start + call_duration)
        previous_end = max(ends)
        previous_index = {rank: tp_calls[rank][ordinal] for rank in members}
    final_end = max(start + duration for rank in members
                    for start, duration, _, _ in group[rank]["kernels"])
    phases["tail"] += final_end - previous_end
    span = final_end - first
    prefix = sum(value for key, value in phases.items() if key.startswith("prefix_"))
    return {"dp": dp, "decode_requests": group[members[0]]["decode"],
            "span_ms": span / 1000, "prefix_ms": prefix / 1000,
            "body_ms": (span - prefix) / 1000,
            "phases_ms": {key: value / 1000 for key, value in sorted(phases.items())},
            "excluded_overlap_ms": {key: value / 1000 for key, value in sorted(overlap.items())},
            "closure_error_us": sum(phases.values()) - span,
            "tp_end_spread_p50_us": statistics.median(end_spreads)}


def analyze(exports: list, *, dp_size: int, tp_size: int, max_offset_us: float, moe_layers: int) -> dict:
    ranks = {(item["dp"], item["tp"]): item["steps"] for item in exports}
    expected = {(dp, tp) for dp in range(dp_size) for tp in range(tp_size)}
    if len(ranks) != len(exports) or set(ranks) != expected:
        raise ValueError("Expected exactly one trace for every configured DP/TP rank")
    groups, matching = match_steps(ranks, max_offset_us, moe_layers)
    records = []
    for ordinal, (group, offsets) in enumerate(groups):
        for dp in range(dp_size):
            record = engine_phases(group, dp)
            record.update(matched_step=ordinal, max_matching_offset_us=max(map(abs, offsets.values())))
            records.append(record)
    buckets = defaultdict(list)
    for record in records:
        buckets[record["dp"], record["decode_requests"]].append(record)
    summary = {}
    for (dp, requests), rows in sorted(buckets.items()):
        names = sorted({name for row in rows for name in row["phases_ms"]})
        summary[f"dp{dp}_req{requests}"] = {
            "steps": len(rows),
            **{field: statistics.median(row[field] for row in rows)
               for field in ("span_ms", "prefix_ms", "body_ms", "tp_end_spread_p50_us")},
            "phase_medians_ms": {name: statistics.median(row["phases_ms"].get(name, 0) for row in rows)
                                 for name in names}}
    return {"diagnostic_only": True, "dp_size": dp_size, "tp_size": tp_size, "moe_layers": moe_layers,
            "matching_tolerance_us": max_offset_us, "matching": matching,
            "matched_groups": len(groups), "summary": summary, "steps": records,
            "limitations": ["Minimum DP-peer duration estimates transport cost; it is not an operator profile.",
                            "Matching assumes clock offsets smaller than the supplied tolerance.",
                            "Phase medians need not sum to the median body; use per-step closure."]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("--dp-size", type=int, required=True)
    parser.add_argument("--tp-size", type=int, required=True)
    parser.add_argument("--max-clock-offset-us", type=float, required=True)
    parser.add_argument("--moe-layers", type=int, required=True,
                        help="Number of backbone MoE layers from the native model configuration")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.kernels, "rt") as handle:
        exports = json.load(handle)
    result = analyze(exports, dp_size=args.dp_size, tp_size=args.tp_size,
                     max_offset_us=args.max_clock_offset_us, moe_layers=args.moe_layers)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("matched_groups", "matching", "summary")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
