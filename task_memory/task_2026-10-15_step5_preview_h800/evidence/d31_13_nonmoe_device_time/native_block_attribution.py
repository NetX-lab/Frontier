"""Diagnostic only (D31.13 follow-up 2): native decode critical path per layer block.

Usage: native_block_attribution.py <compact export .json.gz> --output <json>

Walks the same critical path as native_decode_critical_path.engine_phases (per engine, the
last rank to enter each TP all-reduce supplies the segment before it) and tags every interval
with the layer block that the segment belongs to. Step-5 decode issues 273 TP all-reduces:
embedding; attention and dense MLP of layers 0-2; attention and shared expert of layer 3; then,
per MoE layer, the routed-expert all-reduce after the combine, the attention of the next layer
and its shared expert (dense MLP for layer 91). Blocks:
- step_start: before the embedding all-reduce (excluded from the body, as `prefix_` there);
- embedding: the embedding all-reduce itself;
- attention_swa, attention_dsa, dense_mlp, shared_expert: the segment ending at that block's TP
  all-reduce; an attention segment that launches a sparse-decode kernel is a DSA layer;
- moe_pre_dispatch, moe_dispatch, moe_expert, moe_combine, moe_post_combine: the segment
  ending at the routed-expert all-reduce, split at the dispatch and combine on that rank;
- tail: after the last TP all-reduce.
Per block it records device time by kernel category and by kernel name, kernel count, idle time
(gaps before kernels and before the TP call), the gap-size histogram, the TP all-reduce time and
the TP exit skew. DP collective time is kept whole here; the wait split is in
d31_13_dp4_wait_decomposition.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics

from tests.integration.step5_pd import native_decode_critical_path as native
from tests.integration.step5_pd import native_decode_timeline as timeline

MOE_LAYERS = 88
PREFIX_BLOCKS = ("step_start",) + ("attention", "dense_mlp") * 3 + ("attention", "shared_expert")
DSA_MARKER = "_sparse_decode"
LARGE_GAP_US = 20.0
GAP_BINS_US = (0.5, 1.0, 2.0, 5.0, 10.0, 50.0, float("inf"))


def block_of(ordinal: int) -> str:
    if ordinal < len(PREFIX_BLOCKS):
        return PREFIX_BLOCKS[ordinal]
    position = (ordinal - len(PREFIX_BLOCKS)) % 3
    layer = (ordinal - len(PREFIX_BLOCKS)) // 3
    if position == 0:
        return "moe"
    if position == 1:
        return "attention"
    return "dense_mlp" if layer == MOE_LAYERS - 1 else "shared_expert"


def engine_blocks(group: dict, dp: int) -> dict:
    members = sorted(rank for rank in group if rank[0] == dp)
    kinds = {rank: native.collective_indices(step["kernels"]) for rank, step in group.items()}
    tp_calls = {rank: [i for i, kind in kinds[rank].items() if kind.startswith("tp_")] for rank in members}
    if len(tp_calls[members[0]]) != len(PREFIX_BLOCKS) + 3 * MOE_LAYERS + 1:
        raise ValueError("Unexpected TP call count for the Step-5 decode layout")
    first = min(group[rank]["kernels"][0][0] for rank in members)
    previous_end = first
    previous_index = {rank: -1 for rank in members}
    device = defaultdict(Counter)       # block -> category -> us
    names = defaultdict(Counter)        # block -> kernel name -> us
    name_counts = defaultdict(Counter)  # block -> kernel name -> launches
    counts = defaultdict(Counter)       # block -> {"kernels", "gaps"}
    idle = Counter()
    gaps = defaultdict(Counter)         # block -> gap bin -> us
    gap_counts = defaultdict(Counter)
    tp = Counter()
    skew = Counter()

    large_gaps = []                     # (TP ordinal, block, gap us, next launch)

    def add_gap(block, value, ordinal, following):
        if value <= 0:
            return
        if value > LARGE_GAP_US:
            large_gaps.append((ordinal, block, value, following[:60]))
        idle[block] += value
        counts[block]["gaps"] += 1
        upper = next(b for b in GAP_BINS_US if value <= b)
        gaps[block][upper] += value
        gap_counts[block][upper] += 1

    for ordinal in range(len(tp_calls[members[0]])):
        calls = {rank: group[rank]["kernels"][tp_calls[rank][ordinal]] for rank in members}
        last = max(members, key=lambda rank: calls[rank][0])
        call_start, call_duration, call_name, _ = calls[last]
        ends = [call[0] + call[1] for call in calls.values()]
        if call_start < previous_end:
            raise ValueError("TP barrier starts before the previous barrier ends")
        segment = "tail_logits" if ordinal == len(tp_calls[members[0]]) - 1 else block_of(ordinal)
        if segment == "attention":
            launched = group[last]["kernels"][previous_index[last] + 1:tp_calls[last][ordinal]]
            segment += "_dsa" if any(DSA_MARKER in kernel[2] for kernel in launched) else "_swa"
        sub = "moe_pre_dispatch" if segment == "moe" else segment
        front = previous_end
        for index in range(previous_index[last] + 1, tp_calls[last][ordinal]):
            start, duration, name, category = group[last]["kernels"][index]
            stop = min(start + duration, call_start)
            start = max(start, previous_end)
            if stop <= start:
                continue
            kind = kinds[last].get(index)
            if kind == "dp_all_gather":
                sub = "moe_dispatch"
            elif kind == "dp_reduce_scatter":
                sub = "moe_combine"
            add_gap(sub, start - front, ordinal, name)
            advance = max(0.0, stop - max(start, front))
            label = kind or timeline.kernel_category({"name": name, "cat": category})
            device[sub][label] += advance
            names[sub][name[:90]] += advance
            name_counts[sub][name[:90]] += 1
            counts[sub]["kernels"] += 1
            front = max(front, stop)
            if kind == "dp_all_gather":
                sub = "moe_expert"
            elif kind == "dp_reduce_scatter":
                sub = "moe_post_combine"
        add_gap(sub, call_start - front, ordinal, call_name)
        tp_block = {"moe": "moe_post_combine", "step_start": "embedding"}.get(segment, segment)
        tp[tp_block] += call_duration
        counts[tp_block]["tp_calls"] += 1
        skew[tp_block] += max(ends) - (call_start + call_duration)
        previous_end = max(ends)
        previous_index = {rank: tp_calls[rank][ordinal] for rank in members}
    final_end = max(start + duration for rank in members for start, duration, _, _ in group[rank]["kernels"])
    blocks = sorted(set(device) | set(idle) | set(tp))
    result = {}
    for block in blocks:
        total = sum(device[block].values()) + idle[block] + tp[block] + skew[block]
        result[block] = {
            "total_us": total, "device_us": dict(device[block]), "idle_us": idle[block],
            "tp_all_reduce_us": tp[block], "tp_exit_skew_us": skew[block],
            "counts": dict(counts[block]),
            "gap_us_by_bin": {str(k): v for k, v in sorted(gaps[block].items())},
            "gap_count_by_bin": {str(k): v for k, v in sorted(gap_counts[block].items())},
            "kernels_us": dict(names[block]), "kernel_launches": dict(name_counts[block]),
        }
    span = final_end - first
    closure = sum(r["total_us"] for r in result.values()) + (final_end - previous_end) - span
    return {"dp": dp, "decode_requests": group[members[0]]["decode"],
            "body_us": span - result["step_start"]["total_us"], "tail_us": final_end - previous_end,
            "closure_error_us": closure, "large_gaps": large_gaps, "blocks": result}


def summarize(records: list[dict]) -> dict:
    """Mean over engine-steps of each block's quantities, in ms per step."""
    blocks = sorted({b for r in records for b in r["blocks"]})
    out = {}
    for block in blocks:
        rows = [r["blocks"].get(block) for r in records]
        rows = [row for row in rows if row is not None]
        mean = lambda getter: statistics.fmean(getter(row) for row in rows) / 1000
        categories = sorted({c for row in rows for c in row["device_us"]})
        bins = sorted({b for row in rows for b in row["gap_us_by_bin"]}, key=float)
        out[block] = {
            "total_ms": mean(lambda row: row["total_us"]),
            "device_ms": {c: mean(lambda row: row["device_us"].get(c, 0.)) for c in categories},
            "idle_ms": mean(lambda row: row["idle_us"]),
            "tp_all_reduce_ms": mean(lambda row: row["tp_all_reduce_us"]),
            "tp_exit_skew_ms": mean(lambda row: row["tp_exit_skew_us"]),
            "kernels": statistics.fmean(row["counts"].get("kernels", 0) for row in rows),
            "gaps": statistics.fmean(row["counts"].get("gaps", 0) for row in rows),
            "tp_calls": statistics.fmean(row["counts"].get("tp_calls", 0) for row in rows),
            "gap_ms_by_bin_us": {b: mean(lambda row: row["gap_us_by_bin"].get(b, 0.)) for b in bins},
            "gap_count_by_bin_us": {b: statistics.fmean(row["gap_count_by_bin"].get(b, 0) for row in rows)
                                    for b in bins},
        }
    names, launches = defaultdict(Counter), defaultdict(Counter)
    for r in records:
        for block, row in r["blocks"].items():
            for name, us in row["kernels_us"].items():
                names[block][name] += us / len(records) / 1000
                launches[block][name] += row["kernel_launches"][name] / len(records)
    for block in out:
        out[block]["kernels_ms"] = {n: [v, launches[block][n]] for n, v in names[block].most_common()}
    return {"engine_steps": len(records),
            "body_ms": statistics.fmean(r["body_us"] for r in records) / 1000,
            "tail_ms": statistics.fmean(r["tail_us"] for r in records) / 1000,
            "max_abs_closure_error_us": max(abs(r["closure_error_us"]) for r in records),
            "blocks": out}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--max-clock-offset-us", type=float, default=6000.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.path, "rt") as handle:
        exports = json.load(handle)
    ranks = {(item["dp"], item["tp"]): item["steps"] for item in exports}
    del exports
    groups, matching = native.match_steps(ranks, args.max_clock_offset_us, MOE_LAYERS)
    dp_size = 1 + max(dp for dp, _ in ranks)
    records = [engine_blocks(group, dp) for group, _ in groups for dp in range(dp_size)]
    result = {"diagnostic_only": True, "path": str(args.path), "matching": matching,
              "matched_steps": len(groups), "summary": summarize(records), "records": records}
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    summary = result["summary"]
    print(json.dumps({k: summary[k] for k in ("engine_steps", "body_ms", "tail_ms", "max_abs_closure_error_us")}))
    print(f"{'block':18} {'total':>7} {'compute':>8} {'idle':>6} {'tp_ar':>6} {'skew':>5} {'kernels':>8} {'gaps':>7}")
    for block, row in summary["blocks"].items():
        compute = sum(v for k, v in row["device_ms"].items())
        print(f"{block:18} {row['total_ms']:7.3f} {compute:8.3f} {row['idle_ms']:6.3f} {row['tp_all_reduce_ms']:6.3f} "
              f"{row['tp_exit_skew_ms']:5.3f} {row['kernels']:8.1f} {row['gaps']:7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
