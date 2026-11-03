"""Join two G/E generations' gate comparisons against native, metric by metric.

Each input is a ``compare_gate_<gate>.json`` written by ``frontier_workload.py compare``.
The output lists, per metric, native, both Frontier values, both relative errors, the
change between generations, and the pass status at 0.1 and 0.3.

Usage:
  compare_ge.py --old <compare_gate_0.1.json> --new <compare_gate_0.1.json> --output <table.md>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def table(old_path: Path, new_path: Path) -> str:
    old = {row["metric"]: row for row in json.loads(old_path.read_text())["rows"]}
    new_rows = json.loads(new_path.read_text())["rows"]
    if [row["metric"] for row in new_rows] != list(old):
        raise ValueError("The two comparisons list different metrics.")
    lines = [
        f"old: `{old_path}`", f"new: `{new_path}`", "",
        "| Metric | Native | Old Frontier | Old rel. error | New Frontier | New rel. error | New - old (Frontier) | New <= 0.1 | New <= 0.3 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    passed = {0.1: 0, 0.3: 0}
    for row in new_rows:
        before = old[row["metric"]]
        if before["native"] != row["native"]:
            raise ValueError(f"{row['metric']}: native values differ between the comparisons.")
        error = abs(row["rel_error"])
        for gate in passed:
            passed[gate] += error <= gate
        lines.append(
            f"| {row['metric']} | {row['native']:.3f} | {before['frontier']:.3f} | {before['rel_error']:+.4f} "
            f"| {row['frontier']:.3f} | {row['rel_error']:+.4f} | {row['frontier'] - before['frontier']:+.3f} "
            f"| {'PASS' if error <= 0.1 else 'FAIL'} | {'PASS' if error <= 0.3 else 'FAIL'} |")
    lines += ["", f"New: {passed[0.1]}/{len(new_rows)} metrics within 0.1, {passed[0.3]}/{len(new_rows)} within 0.3."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(table(args.old, args.new))


if __name__ == "__main__":
    main()
