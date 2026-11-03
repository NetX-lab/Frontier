"""Compare the measured collective prices before and after the last-entry statistic (option 4).

``dump`` loads one source tree's ``MeasuredCCBackend`` curves from a summary CSV and writes
every measured point. ``compare`` joins the old and new dumps by curve and size. The old tree
pools TP all-reduce graph and eager calls under one key; each new graph-mode curve is compared
with that pooled curve at the same size. ``cv`` reports, per curve and size, the coefficient of
variation of the per-row critical-path medians and of the per-row last-entry medians.

Usage:
  compare_prices.py dump --root <tree> --summary <summary.csv> --output <dump.json>
  compare_prices.py compare --old <dump.json> --new <dump.json> --output <compare.json>
  compare_prices.py cv --summary <summary.csv> --output <cv.json>
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def dump(root: Path, summary: Path, output: Path) -> None:
    sys.path.insert(0, str(root))
    from frontier.cc_backend.backends.measured_cc_backend import MeasuredCCBackend

    backend = object.__new__(MeasuredCCBackend)
    backend._source_path = str(summary.resolve())
    curves, dp_curves = backend._load_curves()
    rows = []
    for family, table in (("non_dp", curves), ("dp", dp_curves)):
        for key, curve in sorted(table.items(), key=lambda item: repr(item[0])):
            for size, time_us in zip(curve.sizes, curve.times_us):
                rows.append({"family": family, "key": list(key), "bytes": size, "us": time_us})
    output.write_text(json.dumps({"root": str(root), "summary": str(summary), "points": rows}, indent=1))


def _old_key(new_key: list) -> tuple:
    # The old non-DP key had no graph element.
    return tuple(new_key[:3]) if len(new_key) == 4 else tuple(new_key)


def compare(old_path: Path, new_path: Path, output: Path) -> None:
    old = {(p["family"], tuple(p["key"]), p["bytes"]): p["us"] for p in json.loads(old_path.read_text())["points"]}
    rows = []
    for point in json.loads(new_path.read_text())["points"]:
        key = tuple(point["key"])
        old_key = _old_key(point["key"]) if point["family"] == "non_dp" else key
        old_us = old.get((point["family"], old_key, point["bytes"]))
        rows.append({
            "family": point["family"], "key": list(key), "bytes": point["bytes"],
            "old_us": old_us, "new_us": point["us"],
            "delta_us": None if old_us is None else point["us"] - old_us,
            "relative": None if old_us is None else (point["us"] - old_us) / old_us,
        })
    per_key = defaultdict(list)
    for row in rows:
        if row["relative"] is not None:
            per_key[repr(row["key"])].append(row["relative"])
    summary = {
        key: {"points": len(values), "min": min(values), "median": statistics.median(values), "max": max(values)}
        for key, values in sorted(per_key.items())
    }
    unmatched = [row for row in rows if row["old_us"] is None]
    output.write_text(json.dumps({"rows": rows, "per_key": summary, "unmatched": len(unmatched)}, indent=1))


def cv(summary: Path, output: Path) -> None:
    groups = defaultdict(lambda: {"critical": [], "last_entry": []})
    with summary.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["op"] == "cpu_all_reduce":
                continue
            key = (row["op"], row["group"], row["cuda_graph"], row["tokens_per_dp_rank"], row["max_input_bytes"],
                   row["dtypes"])
            groups[key]["critical"].append(float(row["median_us"]))
            groups[key]["last_entry"].append(float(row["last_entry_median_us"]))

    def coefficient(values):
        return statistics.pstdev(values) / statistics.fmean(values) if len(values) > 1 else None

    rows = []
    for key, values in sorted(groups.items()):
        rows.append({
            "op": key[0], "group": key[1], "cuda_graph": key[2], "tokens_per_dp_rank": key[3],
            "max_input_bytes": int(key[4]), "dtypes": key[5], "samples": len(values["critical"]),
            "critical_cv": coefficient(values["critical"]), "last_entry_cv": coefficient(values["last_entry"]),
        })
    output.write_text(json.dumps(rows, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--root", type=Path, required=True)
    d.add_argument("--summary", type=Path, required=True)
    d.add_argument("--output", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--old", type=Path, required=True)
    c.add_argument("--new", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    v = sub.add_parser("cv")
    v.add_argument("--summary", type=Path, required=True)
    v.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "dump":
        dump(args.root, args.summary, args.output)
    elif args.command == "compare":
        compare(args.old, args.new, args.output)
    else:
        cv(args.summary, args.output)


if __name__ == "__main__":
    main()
