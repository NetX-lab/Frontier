"""Export machine-readable tables from summary_passes.json."""
import csv, json
from pathlib import Path

root = Path(__file__).resolve().parent
d = json.loads((root / "summary_passes.json").read_text())

# 36 pass comparisons
with (root / "paired_comparisons.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "call", "pass", "op_before", "op_single", "op_after",
                "max_before_us", "max_single_us", "max_after_us",
                "max_single_to_before", "max_after_to_before", "max_single_to_after",
                "max_cv_before", "max_cv_single", "max_cv_after", "max_all_cv_le_5pct",
                "gmin_before_us", "gmin_single_us", "gmin_after_us",
                "gmin_single_to_before", "gmin_after_to_before", "gmin_single_to_after",
                "gmin_cv_before", "gmin_cv_single", "gmin_cv_after", "gmin_all_cv_le_5pct",
                "queue_failed_before", "queue_failed_single", "queue_failed_after",
                "all_positive_finite"])
    for c in d["comparisons_pass"]:
        m, g = c["max_rank"], c["group_min"]
        w.writerow([c["scenario"], c["call"], c["pass"], c["op"]["before5"], c["op"]["single1"], c["op"]["after5"],
                    f'{m["before5"]:.6f}', f'{m["single1"]:.6f}', f'{m["after5"]:.6f}',
                    f'{m["single_to_before"]:.6f}', f'{m["after_to_before"]:.6f}', f'{m["single_to_after"]:.6f}',
                    f'{m["cv"]["before5"]:.6f}', f'{m["cv"]["single1"]:.6f}', f'{m["cv"]["after5"]:.6f}', m["all_cv_le_5pct"],
                    f'{g["before5"]:.6f}', f'{g["single1"]:.6f}', f'{g["after5"]:.6f}',
                    f'{g["single_to_before"]:.6f}', f'{g["after_to_before"]:.6f}', f'{g["single_to_after"]:.6f}',
                    f'{g["cv"]["before5"]:.6f}', f'{g["cv"]["single1"]:.6f}', f'{g["cv"]["after5"]:.6f}', g["all_cv_le_5pct"],
                    c["queue_failed"]["before5"], c["queue_failed"]["single1"], c["queue_failed"]["after5"],
                    c["all_positive_finite"]])

# 138 raw measurement rows with flags
with (root / "cv_queue_flags.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["label", "scenario", "call", "pass", "op", "participating_ranks", "per_rank_samples",
                "max_median_us", "max_cv", "max_cv_gt_5pct", "gmin_median_us", "gmin_cv", "gmin_cv_gt_5pct",
                "queue_failed_samples", "queue_samples", "queue_held", "all_positive_finite"])
    for r in d["rows"]:
        w.writerow([r["label"], r["scenario"], r["call"], r["pass"], r["op"], r["participating_ranks"], r["per_rank_times"],
                    f'{r["max_rank"]["median"]:.6f}', f'{r["max_rank"]["cv"]:.6f}', r["max_rank"]["cv"] > 0.05,
                    f'{r["group_min"]["median"]:.6f}', f'{r["group_min"]["cv"]:.6f}', r["group_min"]["cv"] > 0.05,
                    r["queue_failed"], r["queue_samples"], r["queue_held"], r["all_positive_finite"]])

# kernel rows
with (root / "kernel_summary.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["label", "scenario", "call", "communicator", "profiled_calls", "participating_ranks", "active_ranks",
                "inactive_ranks", "device_events_per_call", "kernel_names", "graph_launch_per_rank",
                "busy_per_call_median_us", "busy_per_call_min_us", "busy_per_call_max_us", "busy_per_call_cv",
                "span_per_call_median_us", "internal_gap_per_call_median_us",
                "first_kernel_median_us", "first_kernel_min_us", "first_kernel_max_us",
                "later_kernel_median_us", "pre_graph_gap_median_us", "post_graph_gap_median_us",
                "graph_span_median_us", "timeline_errors"])
    for k in d["kernel_rows"]:
        def v(stat, field="median"):
            x = k.get(stat)
            return "" if not x or x.get(field) is None else f'{x[field]:.6f}'
        w.writerow([k["label"], k["scenario"], k["call"], k["communicator"], k["calls"], k["ranks"], k["active_ranks"],
                    ";".join(map(str, k["inactive_ranks"])), ";".join(map(str, k["kernel_count_per_call_by_rank"])),
                    " | ".join(k["names"]), ";".join(map(str, k["graph_launch_per_rank"])),
                    v("busy_per_call"), v("busy_per_call", "min"), v("busy_per_call", "max"), v("busy_per_call", "cv"),
                    v("span_per_call"), v("gap_per_call"), v("first_kernel_us"), v("first_kernel_us", "min"),
                    v("first_kernel_us", "max"), v("later_kernel_us"), v("pre_graph_gap_us"), v("post_graph_gap_us"),
                    v("graph_span_us"), ";".join(";".join(e) for e in k["errors"])])
print("wrote paired_comparisons.csv cv_queue_flags.csv kernel_summary.csv")
