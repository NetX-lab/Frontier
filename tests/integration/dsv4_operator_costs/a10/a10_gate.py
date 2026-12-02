"""A10 operator-path client reading against the persisted native reference.

The native side is rebuilt from the persisted copies of the reference run: the run files of the
case's input set, checked against that set's manifest.json, and the R4 run-check result pinned
in CASES. The layout puts the result where run_gate.py binds a run check to its run directory.
The matrix holds one client cell over the canonical workload in TRACE.

Usage: a10_gate.py <case> <frontier run dir> <output dir>   # p2_32 or p2_64
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from a10_common import REPO, TASK, sha256

TRACE = REPO / "data/processed_traces/canonical_fixed_6144_1024_req128_qps1"
H200_INPUTS = TASK / "h200_mainline/diagnostic/inputs"
CASES = {
    "p2_32": dict(
        tag="dsv4-h200-p2-canonical-20261025-01", case_id="dsv4-h200-p2-canonical-fixed128-qps1",
        inputs=H200_INPUTS, input_name="p2_32r",
        r4=H200_INPUTS / "p2_32r/run_check_status.groundtruth_clean.json",
        r4_sha256="8cc662e69a6f10c093e703e9280b6336fe910374e44953b48f2f8d1a119204a1"),
    "p2_64": dict(
        tag="dsv4-h200-p2-64-canonical-20261025-01", case_id="dsv4-h200-p2-64-canonical-fixed128-qps1",
        inputs=H200_INPUTS, input_name="p2_64r",
        r4=H200_INPUTS / "p2_64r/run_check_status.groundtruth_clean.json",
        r4_sha256="e1da1a98b36aa051b062ac902217238069ab083162d6440122c913e848ce3b00"),
}
GATE_TIMEOUT_S = 300
ROUTING_REASON = (
    "R0 and A13 (b), H3o design §3.7: pinned native balanced_topk and "
    "determine_expert_map give the same per-expert and per-EP-rank counts "
    "as Frontier at DP2 / EP16 and DP4 / EP32 on synchronized SP-local rows."
)


def record(path):
    return {"path": str(path), "sha256": sha256(path)}


def restore_recorded_times(run, manifest):
    """Git keeps no file times; the reader needs each run file newer than run_manifest.json."""
    for entry in manifest:
        if "mtime_ns" not in entry:
            raise SystemExit(f"{run / entry['path']} has no recorded mtime_ns")
        os.utime(run / entry["path"], ns=(entry["mtime_ns"], entry["mtime_ns"]))


def native_layout(name, case, out):
    """<case>/analysis/run_check_status.groundtruth_clean.json and <case>/runs/groundtruth_clean/<tag>/."""
    if sha256(case["r4"]) != case["r4_sha256"] or \
            json.loads(case["r4"].read_text())["runs"][case["tag"]]["status"] != "PASS":
        raise SystemExit(f"{case['r4']} is not the pinned R4 PASS result of {case['tag']}")
    root = out / f"{name}_r4_case"
    receipt = root / "analysis/run_check_status.groundtruth_clean.json"
    receipt.parent.mkdir(parents=True)
    shutil.copy2(case["r4"], receipt)
    run = root / "runs/groundtruth_clean" / case["tag"]
    manifest = json.loads((case["inputs"] / "manifest.json").read_text())[case["input_name"]]["files"]
    for entry in manifest:
        source = case["inputs"] / case["input_name"] / entry["path"]
        if sha256(source) != entry["sha256"]:
            raise SystemExit(f"persisted copy differs from its manifest: {source}")
        target = run / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    restore_recorded_times(run, manifest)
    return run, receipt


def matrix(case, cell_id, out, receipt):
    entry = {"architecture": "pd-disaggregation",
             "routing": {"status": "MATCH", "reason": ROUTING_REASON}}
    cell = {
        "cell_id": cell_id, "case_id": case["case_id"], "status": "claimed", "gate": "client",
        "label": "A10 operator-path client reading",
        "trace": {"request_ids": record(TRACE / "request_ids.json"),
                  "workload": record(TRACE / "manifest.json")},
        "run_check": record(receipt),
    }
    path = out / "matrix.json"
    path.write_text(json.dumps({"cases": {case["case_id"]: entry}, "cells": [cell]}, indent=1) + "\n")
    return path


def print_metrics(reading):
    for row in reading["metrics"]:
        native, frontier = row["vllm"], row["frontier"]
        absolute = abs(frontier - native) if native is not None and frontier is not None else None
        print(f"{row['metric']}: native={native} frontier={frontier} "
              f"absolute_error={absolute} relative_error={row['relative_error']}")


def main(name, frontier_run, out):
    case = CASES[name]
    cell_id = f"{case['case_id']}/a10_operator_path"
    out.mkdir(parents=True, exist_ok=False)
    run, receipt = native_layout(name, case, out)
    matrix_path = matrix(case, cell_id, out, receipt)
    gate = [sys.executable, str(REPO / "tests/comparison/e2e_gate/run_gate.py")]
    common = ["--matrix", str(matrix_path), "--cell", cell_id]
    subprocess.run([*gate, "normalize", *common, "--artifacts-root", str(out), "--vllm-run-dir", str(run),
                    "--frontier-run", f"a10={frontier_run}", "--output-dir", str(out / "rows")],
                   cwd=REPO, check=True, timeout=GATE_TIMEOUT_S)
    subprocess.run([*gate, "gate", *common, "--rows", str(out / "rows"), "--output", str(out / "reading.json")],
                   cwd=REPO, check=True, timeout=GATE_TIMEOUT_S)
    reading = json.loads((out / "reading.json").read_text())
    print_metrics(reading)
    return reading


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in CASES:
        raise SystemExit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
