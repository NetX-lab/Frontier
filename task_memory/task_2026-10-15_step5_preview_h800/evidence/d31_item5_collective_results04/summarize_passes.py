"""Pass-preserving summary of the D31 paired collective experiment (diagnostic only)."""
import json, math, statistics
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
analysis = json.loads((root / "analysis.json").read_text())
inputs = analysis["inputs"]
raw = {label: [json.loads(line) for line in (Path(path) / "collectives" / "measurements.jsonl").read_text().splitlines()]
       for label, path in inputs.items()}

def s(v):
    v = list(v)
    return {"count": len(v), "median": statistics.median(v), "mean": statistics.fmean(v),
            "min": min(v), "max": max(v),
            "cv": (statistics.stdev(v) / statistics.fmean(v)) if len(v) > 1 and statistics.fmean(v) > 0 else None}

rows = []
for label, records in raw.items():
    for r in records:
        times = r["per_rank_call_us"]
        ranks = r["participating_ranks"]
        lengths = {len(times[rank]) for rank in ranks}
        assert len(lengths) == 1, (label, r["scenario"], r["call"], lengths)
        n = lengths.pop()
        maximum = [max(times[rank][i] for rank in ranks) for i in range(n)]
        gmin = [max(min(times[rank][i] for rank in group) for group in r["group_ranks"]) for i in range(n)]
        queue = ([v for rank in ranks for v in r["per_rank_queue_held"][rank]]
                 if r["op"] != "cpu_all_reduce" else None)
        rows.append({
            "label": label, "scenario": r["scenario"], "call": r["call"], "op": r["op"],
            "pass": r["pass"], "group": r["group"], "group_size": r["group_size"],
            "participating_ranks": len(ranks),
            "per_rank_times": n,
            "max_rank": s(maximum), "group_min": s(gmin),
            "queue_held": all(queue) if queue is not None else None,
            "queue_failed": sum(1 for q in queue if not q) if queue is not None else None,
            "queue_samples": len(queue) if queue is not None else None,
            "all_positive_finite": all(math.isfinite(x) and x > 0 for rank in ranks for x in times[rank]),
            "cuda_graph": r["cuda_graph"],
            "max_input_bytes": r["max_input_bytes"], "max_output_bytes": r["max_output_bytes"],
        })

# per-cell paired comparison, pass by pass
lookup = {(r["label"], r["scenario"], r["call"], r["pass"]): r for r in rows}
cells = sorted({(r["scenario"], r["call"], r["pass"]) for r in rows if r["label"] != "control5"})
comparisons = []
for scenario, call, p in cells:
    rec = {label: lookup[(label, scenario, call, p)] for label in ("before5", "single1", "after5")}
    entry = {"scenario": scenario, "call": call, "pass": p,
             "op": {label: rec[label]["op"] for label in rec},
             "all_positive_finite": all(rec[label]["all_positive_finite"] for label in rec),
             "queue_failed": {label: rec[label]["queue_failed"] for label in rec},
             "cuda_graph": {label: rec[label]["cuda_graph"] for label in rec}}
    for stat in ("max_rank", "group_min"):
        b, o, a = (rec[label][stat]["median"] for label in ("before5", "single1", "after5"))
        cv = {label: rec[label][stat]["cv"] for label in ("before5", "single1", "after5")}
        entry[stat] = {
            "before5": b, "single1": o, "after5": a,
            "single_to_before": o / b, "after_to_before": a / b, "single_to_after": o / a,
            "single_minus_before": o - b, "after_minus_before": a - b,
            "cv": cv, "cv_max": max(v for v in cv.values() if v is not None),
            "cv_fail_labels": [label for label, v in cv.items() if v is not None and v > 0.05],
            "all_cv_le_5pct": all(v is not None and v <= 0.05 for v in cv.values()),
        }
    comparisons.append(entry)

# per-cell summary over the three passes (all passes retained; no filtering)
cell_summary = []
for scenario, call in sorted({(c["scenario"], c["call"]) for c in comparisons}):
    cs = [c for c in comparisons if c["scenario"] == scenario and c["call"] == call]
    entry = {"scenario": scenario, "call": call, "passes": len(cs), "op": cs[0]["op"],
             "queue_failed": {label: sum(c["queue_failed"][label] for c in cs) for label in ("before5", "single1", "after5")},
             "cuda_graph": cs[0]["cuda_graph"]}
    for stat in ("max_rank", "group_min"):
        entry[stat] = {}
        for label in ("before5", "single1", "after5"):
            med = [c[stat][label] for c in cs]
            cv = [c[stat]["cv"][label] for c in cs]
            entry[stat][label] = {"pass_medians": med, "median_of_pass_medians": statistics.median(med),
                                  "pass_cv": cv, "passes_cv_over_5pct": sum(1 for v in cv if v is not None and v > 0.05),
                                  "passes_cv_le_5pct": sum(1 for v in cv if v is not None and v <= 0.05)}
        ratios = [c[stat] for c in cs]
        entry[stat]["ratios"] = {
            "single_to_before": [c["single_to_before"] for c in ratios],
            "after_to_before": [c["after_to_before"] for c in ratios],
            "single_to_after": [c["single_to_after"] for c in ratios],
            "single_gt_after_baseline_all_passes": all(c["single_to_before"] > c["after_to_before"] for c in ratios),
            "single_gt_one_all_passes": all(c["single_to_before"] > 1.0 for c in ratios),
            "after_to_before_max_abs_dev": max(abs(c["after_to_before"] - 1.0) for c in ratios),
        }
    cell_summary.append(entry)

# allocating control5 vs before5 on matching b16 cells
control_cells = []
controls = {(r["call"], r["pass"]): r for r in rows if r["label"] == "control5" and r["scenario"] == "graph_decode_b16"}
for call in ["attention_all_reduce", "moe_dispatch_all_gatherv_fp8", "moe_dispatch_all_gatherv_bf16",
             "moe_combine_reduce_scatterv"]:
    for p in (0, 1, 2):
        c = controls[(call, p)]
        b = lookup[("before5", "graph_decode_b16", call, p)]
        e = {"call": call, "pass": p, "control_op": c["op"], "before_op": b["op"],
             "control_queue_failed": c["queue_failed"], "before_queue_failed": b["queue_failed"],
             "control_cv": c["max_rank"]["cv"], "before_cv": b["max_rank"]["cv"],
             "control_group_min_cv": c["group_min"]["cv"], "before_group_min_cv": b["group_min"]["cv"]}
        for stat in ("max_rank", "group_min"):
            e[stat] = {"control": c[stat]["median"], "before5": b[stat]["median"],
                       "control_to_before5": c[stat]["median"] / b[stat]["median"],
                       "delta_us": c[stat]["median"] - b[stat]["median"]}
        control_cells.append(e)

# kernel pass summary from raw kernel rows
kern = {label: [json.loads(line) for line in (Path(path) / "collectives" / "kernels.jsonl").read_text().splitlines()]
        for label, path in inputs.items()}
kernel_rows = []
for label, recs in kern.items():
    for r in recs:
        calls = r["profiled_calls"]
        ranks = []
        inactive = []
        for rank, events in enumerate(r["per_rank_timeline"]):
            dev = sorted([e for e in events if e["kind"] == "device"], key=lambda e: e["start_us"])
            graphs = sorted([e for e in events if e["kind"] == "graph_launch"], key=lambda e: e["start_us"])
            if not dev:
                inactive.append(rank)
                ranks.append(None)
                continue
            front = dev[0]["start_us"]
            busy = 0.0
            for e in dev:
                if e["end_us"] < e["start_us"]:
                    raise ValueError("negative kernel interval")
                busy += max(0.0, e["end_us"] - max(front, e["start_us"]))
                front = max(front, e["end_us"])
            span = front - dev[0]["start_us"]
            g_start = min((g["start_us"] for g in graphs), default=None)
            g_end = max((g["end_us"] for g in graphs), default=None)
            ranks.append({
                "rank": rank, "events": len(dev), "events_per_call": len(dev) / calls,
                "busy_per_call": busy / calls, "span_per_call": span / calls,
                "gap_per_call": (span - busy) / calls,
                "duration_per_instance": [e["end_us"] - e["start_us"] for e in dev],
                "first_kernel_us": dev[0]["end_us"] - dev[0]["start_us"],
                "later_kernel_us": statistics.median([e["end_us"] - e["start_us"] for e in dev[1:]]) if len(dev) > 1 else None,
                "graph_launch_count": len(graphs),
                "graph_start_us": g_start, "graph_end_us": g_end,
                "pre_graph_gap_us": (dev[0]["start_us"] - g_start) if g_start is not None else None,
                "post_graph_gap_us": (g_end - front) if g_end is not None else None,
                "graph_span_us": (g_end - g_start) if g_start is not None else None,
                "names": sorted({e["name"] for e in dev}),
            })
        active = [x for x in ranks if x]
        entry = {"label": label, "scenario": r["scenario"], "call": r["call"], "calls": calls,
                 "communicator": r["communicator"], "ranks": len(ranks), "active_ranks": len(active),
                 "inactive_ranks": inactive, "errors": r["per_rank_timeline_errors"],
                 "names": r["kernels"], "kernel_count_per_call_by_rank": sorted({x["events_per_call"] for x in active}),
                 "graph_launch_per_rank": sorted({x["graph_launch_count"] for x in active}),
                 "copy_events": r["per_rank_copy_events"]}
        for stat in ("busy_per_call", "span_per_call", "gap_per_call", "first_kernel_us", "later_kernel_us",
                     "pre_graph_gap_us", "post_graph_gap_us", "graph_span_us"):
            vals = [x[stat] for x in active if x[stat] is not None]
            entry[stat] = s(vals) if vals else None
        kernel_rows.append(entry)

# kernel control vs before5 on matching b16 calls
kernel_control = []
kidx = {(x["label"], x["scenario"], x["call"]): x for x in kernel_rows}
for call in ["attention_all_reduce", "moe_dispatch_all_gatherv_fp8", "moe_dispatch_all_gatherv_bf16",
             "moe_combine_reduce_scatterv"]:
    c = kidx[("control5", "graph_decode_b16", call)]
    b = kidx[("before5", "graph_decode_b16", call)]
    same = c["names"] == b["names"]
    e = {"call": call, "same_kernel_names": same, "control_calls": c["calls"], "before_calls": b["calls"],
         "control_active_ranks": c["active_ranks"], "before_active_ranks": b["active_ranks"],
         "control_kernel_count_per_call": c["kernel_count_per_call_by_rank"],
         "before_kernel_count_per_call": b["kernel_count_per_call_by_rank"]}
    for stat in ("busy_per_call", "span_per_call", "gap_per_call", "first_kernel_us", "later_kernel_us",
                 "post_graph_gap_us", "graph_span_us"):
        e[stat] = {"control": c[stat]["median"] if c[stat] else None,
                   "before5": b[stat]["median"] if b[stat] else None,
                   "ratio": (c[stat]["median"] / b[stat]["median"]) if c[stat] and b[stat] and b[stat]["median"] else None}
    kernel_control.append(e)

out = {"diagnostic_only": True, "inputs": inputs, "rows": rows,
       "comparisons_pass": comparisons, "cell_summary": cell_summary,
       "control_vs_before5_measurements": control_cells,
       "kernel_rows": kernel_rows, "kernel_control_vs_before5": kernel_control}
(root / "summary_passes.json").write_text(json.dumps(out, indent=2) + "\n")

# compact console table
print("PASS-COUNTS", {label: len(v) for label, v in raw.items()})
print("COMPARISONS", len(comparisons), "CELLS", len(cell_summary))
print("CONTROL-CELLS", len(control_cells))
print("\nPER-PASS (max_rank median us / CV / queue_failed / group_min median us / CV)")
for c in comparisons:
    print(f'{c["scenario"]:16s} {c["call"]:38s} p{c["pass"]}  '
          f'max {c["max_rank"]["before5"]:8.2f}/{c["max_rank"]["single1"]:8.2f}/{c["max_rank"]["after5"]:8.2f}  '
          f'cv {c["max_rank"]["cv"]["before5"]:.3f}/{c["max_rank"]["cv"]["single1"]:.3f}/{c["max_rank"]["cv"]["after5"]:.3f} '
          f'qf {c["queue_failed"]} '
          f'gmin {c["group_min"]["before5"]:8.2f}/{c["group_min"]["single1"]:8.2f}/{c["group_min"]["after5"]:8.2f} '
          f'cv {c["group_min"]["cv"]["before5"]:.3f}/{c["group_min"]["cv"]["single1"]:.3f}/{c["group_min"]["cv"]["after5"]:.3f}')
