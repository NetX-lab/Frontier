"""Summarize the same-pass attribution diagnostic: ABBA perturbation and per-operator event decomposition."""
import argparse, json, statistics
from pathlib import Path

DECOMPOSITION = ("event_us", "kernel_sum_us", "device_activity_sum_us", "span_us", "internal_gap_us",
                 "boundary_residual_us", "cpu_scope_us")


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    mean, std = statistics.fmean(values), statistics.pstdev(values)
    return dict(n=len(values), median=statistics.median(values), mean=mean, std=std,
                cv=std / mean if mean else None, min=min(values), max=max(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    options = parser.parse_args()
    observations = json.loads((options.result_dir / "observations.json").read_text())
    attribution = json.loads((options.result_dir / "attribution.json").read_text())
    abba = {}
    for record in observations["records"]:
        events = next(c["times_ms"] for c in record["captures"] if c["method"] == "CUDA_EVENT")
        for operator, samples in events.items():
            entry = abba.setdefault(record["group"], {}).setdefault(operator, [])
            entry.append(dict(order=record["order_index"], variant=record["variant"],
                              event_us=stats([t * 1e3 for t in samples]),
                              native_kernel_count=record["row"]["time_stats"][operator].get("kernel_count"),
                              recording_failures=len(record.get("recording_failures", []))))
    for group in abba.values():
        for operator, runs in group.items():
            median = {run["order"]: run["event_us"]["median"] for run in runs}
            baseline = statistics.fmean([median[0], median[3]])
            runs.append(dict(traced_vs_baseline=statistics.fmean([median[1], median[2]]) / baseline - 1,
                             baseline_drift=median[3] / median[0] - 1))
    decomposition = []
    for entry in attribution["attribution"]:
        item = dict(group=entry["group"], order=entry["order_index"], binding=entry.get("binding"),
                    association_error=entry.get("association_error"), operators={})
        for operator, record in (entry.get("operators") or {}).items():
            rows = [r for r in record["rows"] if "kernel_count" in r]
            item["operators"][operator] = dict(
                verdict=record["verdict"], reasons=record["reasons"][:5], reason_count=len(record["reasons"]),
                **{key: stats([r.get(key) for r in rows]) for key in DECOMPOSITION},
                launch_gaps_us=stats([g for r in rows for g in r["cpu_launch_end_to_start_gaps_us"]]),
                corr_event_span=record["summary"]["corr_event_span"],
                corr_event_boundary_residual=record["summary"]["corr_event_boundary_residual"])
        decomposition.append(item)
    summary = dict(identity=observations["identity"], abba=abba, decomposition=decomposition)
    (options.result_dir / "summary01.json").write_text(json.dumps(summary, indent=1) + "\n")
    for item in decomposition:
        for operator, record in item["operators"].items():
            cells = [record[key] and f"{record[key]['median']:.3f}/{record[key]['cv']:.3f}" for key in DECOMPOSITION[:6]]
            print(item["group"], item["order"], operator, record["verdict"], record["reason_count"], *cells)
    for group, operators in abba.items():
        for operator, runs in operators.items():
            print(group, operator, [run["event_us"]["median"] for run in runs[:4]], runs[4])


if __name__ == "__main__":
    main()
