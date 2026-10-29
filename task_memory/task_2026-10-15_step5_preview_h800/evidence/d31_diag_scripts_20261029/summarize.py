"""Diagnostic only: summarize a wave_probe2 JSONL log per real PREFILL batch.

For each real batch: arrival (trace), host issue, device start and end on the stage, backlog
(device start - host issue), queued paced dummy passes on its lane at issue, prefill time
(device end - arrival), and the dummy passes issued per lane between consecutive arrivals.
Usage: summarize.py <log.jsonl> <trace.csv> <output.txt>"""
import csv, json, statistics, sys

log_path, trace_path, out_path = sys.argv[1:4]
rows = [json.loads(line) for line in open(log_path)]
arrivals = [float(r["arrived_at"]) for r in csv.DictReader(open(trace_path))]
ends = {}
for r in rows:
    if r["kind"] == "stage_end":
        ends[(r["lane"], r["ordinal"], r["dummy"])] = r
issues = [r for r in rows if r["kind"] == "real_issue"]
dummy_issues = [r for r in rows if r["kind"] == "dummy_issue"]
paced_ordinals = {}
ticks = [r for r in rows if r["kind"] == "host_tick"]
blocking = [r for r in rows if r["kind"] == "dummy_blocking_end"]
out = []
out.append(f"rows {len(rows)} real_issue {len(issues)} dummy_issue {len(dummy_issues)} "
           f"host_tick {len(ticks)} dummy_blocking_end {len(blocking)}")
out.append("req lane arrival_s issue_s dev_start_s dev_end_s backlog_ms queued_dummy prefill_ms exec_ms")
backlogs, prefills = [], []
for r in issues:
    lane, ordinal = r["lane"], r["ordinal"]
    end = ends.get((lane, ordinal, False))
    if end is None:
        out.append(f"missing stage end lane {lane} ordinal {ordinal}")
        continue
    start = end["t"] - end["exec_s"]
    queued = sum(
        1 for d in dummy_issues
        if d["lane"] == lane and d["t"] <= r["t"]
        and (lane, d["ordinal"], True) in ends and ends[(lane, d["ordinal"], True)]["t"] > r["t"]
    )
    for rid in r["request_ids"]:
        arrival = arrivals[rid]
        backlogs.append((start - r["t"]) * 1e3)
        prefills.append((end["t"] - arrival) * 1e3)
        out.append(f"{rid:3d} {lane} {arrival:8.3f} {r['t']:8.3f} {start:8.3f} {end['t']:8.3f} "
                   f"{(start - r['t']) * 1e3:8.1f} {queued:3d} {(end['t'] - arrival) * 1e3:8.1f} "
                   f"{end['exec_s'] * 1e3:7.1f}")
if backlogs:
    out.append(f"backlog_ms mean {statistics.mean(backlogs):.1f} median {statistics.median(backlogs):.1f} "
               f"min {min(backlogs):.1f} max {max(backlogs):.1f}")
    out.append(f"prefill_ms mean {statistics.mean(prefills):.1f} median {statistics.median(prefills):.1f} "
               f"min {min(prefills):.1f} max {max(prefills):.1f}")
# Dummy passes per lane between consecutive arrivals, and the device span of dummy passes.
lanes = sorted({d["lane"] for d in dummy_issues})
for i, a in enumerate(arrivals):
    b = arrivals[i + 1] if i + 1 < len(arrivals) else float("inf")
    counts = [sum(1 for d in dummy_issues if d["lane"] == lane and a <= d["t"] < b) for lane in lanes]
    last_dev = [max((ends[(lane, d["ordinal"], True)]["t"] for d in dummy_issues
                     if d["lane"] == lane and a <= d["t"] < b and (lane, d["ordinal"], True) in ends),
                    default=None) for lane in lanes]
    out.append(f"window {i} [{a:.0f},{b:.0f}) dummy_issues_per_lane {counts} "
               f"last_dummy_device_end_minus_arrival_ms "
               f"{[None if x is None else round((x - a) * 1e3, 1) for x in last_dev]}")
spans = [e["exec_s"] * 1e3 for k, e in ends.items() if k[2]]
if spans:
    out.append(f"dummy device span ms: n {len(spans)} median {statistics.median(spans):.2f} "
               f"mean {statistics.mean(spans):.2f}")
open(out_path, "w").write("\n".join(out) + "\n")
