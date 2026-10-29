"""Diagnostic only (D31.10): native decode step components per requests-per-engine bucket from
the host-probe step stamps of TP rank 0 of every DECODE DP engine.

Per pure decode step (tokens == reqs, not dummy, not profile): period to the next step's enter,
device span (CUDA events), host part before the launch (enter -> launch), the KV side-storage
reset (zero.exit - zero.enter), the DP all-reduce wait (reduce_exit - reduce_enter), and the
share of resetting steps. Usage: native_decode_steps.py <stage evidence dir> <output.txt>"""
import collections, glob, gzip, json, statistics, sys

evidence, out_path = sys.argv[1:3]
rows = collections.defaultdict(list)
for path in glob.glob(f"{evidence}/nodes/*/host_probe/decode_*.jsonl.gz"):
    with gzip.open(path, "rt") as handle:
        header = json.loads(handle.readline())
        if header["tp_rank"] != 0:
            continue
        steps = [json.loads(line) for line in handle]
    steps = [s for s in steps if s.get("kind") == "step"]
    for current, following in zip(steps, steps[1:]):
        if current["dummy"] or current["profile"] or current["tokens"] != current["reqs"]:
            continue
        if following["dummy"] or "launch" not in current or "exit" not in current:
            continue
        zero = current.get("zero")
        sync = current.get("sync")
        rows[current["reqs"]].append(dict(
            dp=header["dp_rank"],
            period=(following["enter"] - current["enter"]) / 1e6,
            span=current["span_ms"],
            pre_launch=(current["launch"] - current["enter"]) / 1e6,
            zero=0.0 if zero is None else (zero["exit"] - zero["enter"]) / 1e6,
            resets=zero is not None and zero["blocks"] > 0,
            reduce=0.0 if sync is None else (sync["reduce_exit"] - sync["reduce_enter"]) / 1e6,
        ))
out = ["reqs steps period_p50 span_p50 pre_launch_p50 zero_mean reduce_p50 reset_share period_mean span_mean"]
total_steps, weighted = 0, collections.defaultdict(float)
for reqs in sorted(rows):
    items = rows[reqs]
    if len(items) < 20:
        continue
    med = lambda key: statistics.median(r[key] for r in items)
    mean = lambda key: statistics.mean(r[key] for r in items)
    share = sum(r["resets"] for r in items) / len(items)
    out.append(f"{reqs:4d} {len(items):5d} {med('period'):8.2f} {med('span'):8.2f} {med('pre_launch'):8.2f} "
               f"{mean('zero'):8.2f} {med('reduce'):8.2f} {share:6.2f} {mean('period'):8.2f} {mean('span'):8.2f}")
# Request-weighted means: each step serves `reqs` requests, the TPOT view.
for reqs, items in rows.items():
    for r in items:
        for key in ("period", "span", "pre_launch", "zero", "reduce"):
            weighted[key] += reqs * r[key]
        total_steps += reqs
out.append("request-weighted means (ms): " + " ".join(f"{k} {v / total_steps:.2f}" for k, v in weighted.items()))
open(out_path, "w").write("\n".join(out) + "\n")
