"""Analyze the one D31 burst experiment without exporting prediction inputs."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics


def stats(values):
    values = list(values)
    if not values or any(not math.isfinite(x) for x in values):
        return {"count": len(values), "status": "UNVERIFIED"}
    mean = statistics.fmean(values)
    return {"count": len(values), "mean": mean, "median": statistics.median(values),
            "min": min(values), "max": max(values),
            "sample_cv": statistics.stdev(values) / mean if len(values) > 1 and mean > 0 else None}


def measurement(row):
    times = row["per_rank_call_us"]
    ranks = row["participating_ranks"]
    lengths = {len(times[rank]) for rank in ranks}
    if len(lengths) != 1:
        raise ValueError("Ranks have different repeat counts")
    count, = lengths
    maximum = [max(times[rank][i] for rank in ranks) for i in range(count)]
    group_minimum = [max(min(times[rank][i] for rank in group) for group in row["group_ranks"])
                     for i in range(count)]
    cpu = row["op"] == "cpu_all_reduce"
    queue = None if cpu else [value for rank in ranks for value in row["per_rank_queue_held"][rank]]
    return {"scenario": row["scenario"], "call": row["call"], "op": row["op"],
            "group": row["group"], "pass": row["pass"],
            "group_ranks": row["group_ranks"], "tensor_shapes": row.get("tensor_shapes"),
            "max_rank_us": stats(maximum), "max_group_min_rank_us": stats(group_minimum),
            "queue_held": None if cpu else all(queue),
            "queue_failed_samples": None if cpu else sum(not value for value in queue),
            "timing_domain": "host" if cpu else "device",
            "all_positive_finite": all(math.isfinite(value) and value > 0
                                       for rank in ranks for value in times[rank]),
            "buffer_receipt": row.get("buffer_receipt"),
            "execution_policy": row.get("execution_policy")}


def kernel_record(row):
    calls = row["profiled_calls"]
    ranks = []
    for rank, events in enumerate(row["per_rank_timeline"]):
        device = sorted((event for event in events if event["kind"] == "device"), key=lambda event: event["start_us"])
        if not device:
            ranks.append(None)
            continue
        front = device[0]["start_us"]
        busy = 0.0
        for event in device:
            if event["end_us"] < event["start_us"]:
                raise ValueError("Negative kernel interval")
            busy += max(0.0, event["end_us"] - max(front, event["start_us"]))
            front = max(front, event["end_us"])
        span = front - device[0]["start_us"]
        ranks.append({"rank": rank, "device_event_count": len(device),
                      "events_per_call": len(device) / calls,
                      "kernel_busy_us_per_call": busy / calls,
                      "kernel_span_us_per_call": span / calls,
                      "internal_gap_us_per_call": (span - busy) / calls,
                      "graph_launch_count": sum(event["kind"] == "graph_launch" for event in events),
                      "names": sorted({event["name"] for event in device})})
    return {"scenario": row["scenario"], "call": row["call"], "calls": calls,
            "communicator": row["communicator"], "ranks": ranks,
            "errors": row["per_rank_timeline_errors"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="JSON mapping sequence labels to downloaded artifact roots")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = json.loads(args.inputs.read_text())
    result = {"diagnostic_only": True, "inputs": paths, "measurements": {}, "kernels": {}, "runtime": {}}
    lookup = {}
    for label, source in paths.items():
        root = Path(source) / "collectives"
        records = [measurement(json.loads(line)) for line in (root / "measurements.jsonl").read_text().splitlines()]
        kernels = [kernel_record(json.loads(line)) for line in (root / "kernels.jsonl").read_text().splitlines()]
        result["measurements"][label] = records
        result["kernels"][label] = kernels
        result["runtime"][label] = json.loads((root / "plan.json").read_text())["runtime"]
        lookup[label] = {(row["scenario"], row["call"], row["pass"]): row for row in records}
    comparisons = []
    for key, first in lookup["before5"].items():
        single = lookup["single1"][key]
        last = lookup["after5"][key]
        records = [first, single, last]
        entry = {"scenario": key[0], "call": key[1], "pass": key[2],
                 "same_group_ranks": all(row["group_ranks"] == first["group_ranks"] for row in records),
                 "all_queue_held": all(row["queue_held"] for row in records)}
        for statistic in ["max_rank_us", "max_group_min_rank_us"]:
            before, one, after = [row[statistic]["median"] for row in records]
            entry[statistic] = {"before5": before, "single1": one, "after5": after,
                "single_to_before": one / before, "after_to_before": after / before,
                "single_to_after": one / after,
                "all_pass_cv_le_5pct": all(row[statistic]["sample_cv"] <= 0.05 for row in records)}
        comparisons.append(entry)
    result["comparisons"] = comparisons
    result["limitations"] = ["CUDA-event graph-boundary differences do not establish per-operator cost.",
        "Profiler kernel durations are independent diagnostics, not prediction inputs.",
        "Rank clocks are local; no cross-rank start/end subtraction is performed.",
        "Group minimum remains diagnostic pending native DP endpoint/scope evidence.",
        "No failed pass is filtered or pooled into a prediction table by this analysis."]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "row_counts": {k: len(v) for k, v in result["measurements"].items()},
                      "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
