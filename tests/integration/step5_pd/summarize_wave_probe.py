"""Summarize retained wave_probe2 PREFILL logs: <log> <trace.csv> <output>.

Legacy recovery only: these logs cover one replica with one pipeline stage,
FIFO execution per lane, and exactly one real batch per request (no chunked
prefill or retries). Real ordinals are not stable batch IDs:
BaseReplicaScheduler._assign_lane_identity initializes _forward_cohort_id;
ForwardSyncState.resolve_step replaces it as synchronization rooms change.
Pair real issues and completions chronologically within each lane, requiring
complete counts, distinct timestamps, nonoverlapping stages and unique request
coverage. The log omits replica/stage IDs: verify that scope from its run config
before using this recovery; it cannot establish identity for general traces.
Dummy ordinals remain forward_index and are matched exactly by (lane, ordinal).

BatchStage.on_stage_end asserts end = scheduled_at + execution_time, and
prefill_collective finalization retains elapsed time from the original stage
start. Thus start = end t - exec_s; exec_s includes waits inside the stage,
including peer synchronization, and is not isolated GPU compute. Historical
output labels dev_start_s/dev_end_s/exec_ms and dummy device span are retained.
Request IDs index the supplied CSV rows; arrivals must be chronological.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics


def match_real(issues, ends):
    """Return one completion per issue, preserving the input issue order."""
    matched = [None] * len(issues)
    lanes = sorted({row["lane"] for row in issues + ends})
    for lane in lanes:
        indices = sorted(
            (i for i, row in enumerate(issues) if row["lane"] == lane),
            key=lambda i: issues[i]["t"],
        )
        completions = sorted(
            (row for row in ends if row["lane"] == lane), key=lambda row: row["t"]
        )
        if len(indices) != len(completions):
            raise ValueError(
                f"unmatched real records lane {lane}: "
                f"issues {len(indices)} stage_ends {len(completions)}"
            )
        for label, times in (
            ("real issues", [issues[i]["t"] for i in indices]),
            ("real stage ends", [row["t"] for row in completions]),
        ):
            if len(set(times)) != len(times):
                raise ValueError(f"ambiguous FIFO order lane {lane}: tied {label}")
        for i, end in zip(indices, completions):
            matched[i] = end
    return matched


def index_dummy(rows, label):
    indexed = {}
    for row in rows:
        key = (row["lane"], row["ordinal"])
        if key in indexed:
            raise ValueError(f"duplicate dummy {label} key {key}")
        indexed[key] = row
    return indexed


def summarize(rows, arrivals):
    """Validate the complete trace before producing any summary output."""
    if not arrivals or not all(math.isfinite(a) for a in arrivals):
        raise ValueError("trace arrivals must be nonempty and finite")
    if arrivals != sorted(arrivals):
        raise ValueError("trace arrivals must be chronological")
    by_kind = {kind: [] for kind in (
        "real_issue", "dummy_issue", "stage_end", "host_tick", "dummy_blocking_end"
    )}
    stages_by_lane = defaultdict(list)
    for line, row in enumerate(rows, 1):
        if row["kind"] not in by_kind:
            raise ValueError(f"unsupported record kind at line {line}: {row['kind']}")
        if not math.isfinite(row["t"]):
            raise ValueError(f"nonfinite timestamp at line {line}")
        by_kind[row["kind"]].append(row)
        if row["kind"] == "stage_end":
            if type(row["dummy"]) is not bool:
                raise ValueError(f"stage_end dummy must be boolean at line {line}")
            if not math.isfinite(row["exec_s"]) or row["exec_s"] < 0:
                raise ValueError(f"invalid stage duration at line {line}")
            stages_by_lane[row["lane"]].append(row)

    issues = by_kind["real_issue"]
    dummy_issues = by_kind["dummy_issue"]
    real_ends = [row for row in by_kind["stage_end"] if not row["dummy"]]
    matched = match_real(issues, real_ends)
    dummy_starts = index_dummy(dummy_issues, "issue")
    dummy_ends = index_dummy(
        [row for row in by_kind["stage_end"] if row["dummy"]], "stage end"
    )
    if dummy_starts.keys() != dummy_ends.keys():
        raise ValueError(
            f"unmatched dummy records: issues_without_end "
            f"{sorted(dummy_starts.keys() - dummy_ends.keys())}; "
            f"ends_without_issue {sorted(dummy_ends.keys() - dummy_starts.keys())}"
        )
    pairs = list(zip(issues, matched))
    for issue, end in pairs + [
        (issue, dummy_ends[key]) for key, issue in dummy_starts.items()
    ]:
        start = end["t"] - end["exec_s"]
        if not issue["t"] <= start <= end["t"]:
            raise ValueError(
                f"invalid issue <= stage_start <= stage_end for {issue['kind']} "
                f"lane {issue['lane']} ordinal {issue['ordinal']}: "
                f"{issue['t']} <= {start} <= {end['t']}"
            )
    for lane, stages in stages_by_lane.items():
        stages.sort(key=lambda row: row["t"])
        for previous, current in zip(stages, stages[1:]):
            if previous["t"] == current["t"]:
                raise ValueError(f"ambiguous stage completion order lane {lane}")
            if previous["t"] > current["t"] - current["exec_s"]:
                raise ValueError(f"overlapping stages violate single-stage FIFO lane {lane}")

    coverage = Counter()
    for issue in issues:
        if not issue["request_ids"]:
            raise ValueError("real issue has no request IDs")
        for rid in issue["request_ids"]:
            if type(rid) is not int or not 0 <= rid < len(arrivals):
                raise ValueError(f"request ID {rid!r} is not a trace row index")
            if arrivals[rid] > issue["t"]:
                raise ValueError(f"request {rid} was issued before arrival")
            coverage[rid] += 1
    missing = sorted(set(range(len(arrivals))) - coverage.keys())
    duplicates = sorted(rid for rid, count in coverage.items() if count > 1)
    if missing or duplicates:
        raise ValueError(f"request coverage mismatch: missing {missing}; duplicate {duplicates}")

    out = [
        f"rows {len(rows)} real_issue {len(issues)} dummy_issue {len(dummy_issues)} "
        f"host_tick {len(by_kind['host_tick'])} "
        f"dummy_blocking_end {len(by_kind['dummy_blocking_end'])}",
        "req lane arrival_s issue_s dev_start_s dev_end_s backlog_ms queued_dummy prefill_ms exec_ms",
    ]
    backlogs, prefills = [], []
    for issue, end in pairs:
        lane = issue["lane"]
        start = end["t"] - end["exec_s"]
        queued = sum(
            1 for d in dummy_issues
            if d["lane"] == lane and d["t"] <= issue["t"]
            and dummy_ends[(lane, d["ordinal"])]["t"] > issue["t"]
        )
        for rid in issue["request_ids"]:
            arrival = arrivals[rid]
            backlogs.append((start - issue["t"]) * 1e3)
            prefills.append((end["t"] - arrival) * 1e3)
            out.append(
                f"{rid:3d} {lane} {arrival:8.3f} {issue['t']:8.3f} {start:8.3f} {end['t']:8.3f} "
                f"{(start - issue['t']) * 1e3:8.1f} {queued:3d} {(end['t'] - arrival) * 1e3:8.1f} "
                f"{end['exec_s'] * 1e3:7.1f}"
            )
    for label, values in (("backlog_ms", backlogs), ("prefill_ms", prefills)):
        out.append(
            f"{label} mean {statistics.mean(values):.1f} median {statistics.median(values):.1f} "
            f"min {min(values):.1f} max {max(values):.1f}"
        )
    # Preserve the original arrival windows and dummy summary formatting.
    lanes = sorted({d["lane"] for d in dummy_issues})
    for i, a in enumerate(arrivals):
        b = arrivals[i + 1] if i + 1 < len(arrivals) else float("inf")
        counts, last_dev = [], []
        for lane in lanes:
            window = [
                d for d in dummy_issues if d["lane"] == lane and a <= d["t"] < b
            ]
            counts.append(len(window))
            last_dev.append(max(
                (dummy_ends[(lane, d["ordinal"])]["t"] for d in window), default=None
            ))
        out.append(
            f"window {i} [{a:.0f},{b:.0f}) dummy_issues_per_lane {counts} "
            f"last_dummy_device_end_minus_arrival_ms "
            f"{[None if x is None else round((x - a) * 1e3, 1) for x in last_dev]}"
        )
    spans = [end["exec_s"] * 1e3 for end in dummy_ends.values()]
    if spans:
        out.append(
            f"dummy device span ms: n {len(spans)} median {statistics.median(spans):.2f} "
            f"mean {statistics.mean(spans):.2f}"
        )
    out.extend([
        f"legacy FIFO join: real_batches {len(pairs)}/{len(issues)} "
        f"requests {len(coverage)}/{len(arrivals)} dummy_passes {len(dummy_ends)}/{len(dummy_issues)}; "
        "unmatched 0 ambiguous 0",
        "scope: one replica, one stage, FIFO per lane, one real batch per request; "
        "real ordinals are mutable sync-room IDs; dummy ordinals are forward_index.",
        "timing: dev_start_s = stage_end t - exec_s; dev_end_s = stage_end t; "
        "exec_s/exec_ms and dummy device span include waits inside the stage, "
        "not isolated GPU compute; backlog_ms is the wait before stage start.",
    ])
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        with args.log.open() as stream:
            rows = [json.loads(line) for line in stream]
        with args.trace.open(newline="") as stream:
            arrivals = [float(row["arrived_at"]) for row in csv.DictReader(stream)]
        result = summarize(rows, arrivals)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    args.output.write_text(result)


if __name__ == "__main__":
    main()
