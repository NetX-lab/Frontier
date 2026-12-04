"""Gate readings of the E2E scenario-matrix cells from normalized request rows.

A cell's rows directory holds ``sample.json`` and one CSV per side: ``vllm/<run>.csv`` for each
ground-truth vLLM run and ``frontier/<label>.csv`` for each Frontier run, with the normalized
columns of e2e_metrics_gap.py indexed by the trace's request id. ``normalize.py`` writes it from
raw runs; the fixtures ship it.

The metric contract is e2e_metrics_gap.py's: mean TTFT, mean TPOT over requests with more than
one output token, mean request E2E time, request throughput and token throughput over the formal
window (first formal arrival to last formal completion, each side on its own clock), each passing
when abs(frontier - vllm) / abs(vllm) <= RELATIVE_ERROR_LIMIT. The five metrics are decided
independently; the cell passes when all of its gated metrics pass.

Evidence admission, before any number is gated:

- request identity: every side holds each formal request exactly once and no other request;
- token counts: each Frontier row has the vLLM row's prompt and output token counts;
- clocks and units: seconds for arrival_s and completion_s, milliseconds for the latencies, with
  request_e2e_time_ms = 1000 (completion_s - arrival_s) and 0 <= ttft_ms <= request_e2e_time_ms;
- routing: the case's MoE routing-alignment status, from the scenario matrix (ROUTING_GATE:
  MISMATCH fails the cell, UNSET leaves it without evidence).

A failed identity, token or clock check makes every metric INSUFFICIENT_EVIDENCE.

Gate kinds (scenario matrix ``gate``):

- ``single``: one Frontier run against the cell's vLLM runs, pooled (decision PD-POOL): each
  metric's numerator and denominator are summed over the runs. Every run replays the same formal
  requests, so a latency reference is the mean of the runs' means and a throughput reference is
  their formal requests or tokens over their summed formal windows. One run gives its own value.
- ``pd_s33``: as ``single``, but each run's vLLM TTFT is reduced by that run's minimum endpoint
  offset of the formal requests (proxy hop plus prefill API-server offset, column
  endpoint_offset_proxy_api_ms of the vLLM rows), decision S33-TTFT (ii).
- ``dp_pp_pairs``: decision T43-PAIRGATE. Every ground-truth run is paired with every Frontier
  ensemble member; a request's TTFT counts for mode M when its ttft_mode is M on both sides, its
  TPOT when its tpot_mode is. A (mode, metric) pool is gated when MIN_MODE_REQUESTS distinct
  requests reached it. An empty gated set is INSUFFICIENT_EVIDENCE: no single numerical
  comparison exists. The modes holding REQUIRED_MODE_SHARE of the vLLM runs' windows are the
  reference modes; more than one is a multi-mode reference. The whole-cell metrics (mean of the
  vLLM runs, mean of the members) are reported, not gated.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from pathlib import Path

import pandas as pd

from tests.comparison.calibration.e2e_metrics_gap import (
    NORMALIZED_COLUMNS,
    RELATIVE_ERROR_LIMIT,
    ROUTING_GATE,
    metric_row,
    metric_values,
    token_count_mismatches,
)
from tests.comparison.calibration.client_metrics import TTFT_SEMANTIC

MIN_MODE_REQUESTS = 20
REQUIRED_MODE_SHARE = 0.2
CLOCK_TOLERANCE_MS = 1e-3
MODE_METRICS = ("ttft_ms", "tpot_ms")


def read_rows(rows_dir: Path) -> tuple[dict, dict[str, pd.DataFrame]]:
    sample = json.loads((rows_dir / "sample.json").read_text())
    sides = {side: pd.read_csv(rows_dir / f"{side}.csv", dtype={"request_id": str},
                               float_precision="round_trip").set_index("request_id")
             for side in sample["sides"]}
    return sample, sides


def evidence_gaps(rows: pd.DataFrame, formal_ids: list[str], recorded: dict) -> dict:
    """Identity and clock violations of one side's rows, with the gaps normalize.py recorded (it
    writes one row per request, so duplicates are known only from its record)."""
    index = rows.index
    elapsed_ms = (rows["completion_s"] - rows["arrival_s"]) * 1000.0
    clock = ((elapsed_ms - rows["request_e2e_time_ms"]).abs() > CLOCK_TOLERANCE_MS) | (rows["ttft_ms"] < 0) | (
        rows["ttft_ms"] > rows["request_e2e_time_ms"])
    gaps = {
        "missing_request_ids": sorted(set(recorded.get("missing", [])) | (set(formal_ids) - set(index))),
        "duplicate_request_ids": recorded.get("duplicates", []),
        "unclassified_request_ids": sorted(set(recorded.get("unclassified", [])) | (set(index) - set(formal_ids))),
        "clock_unit_violations": sorted(index[clock.to_numpy()]),
    }
    return {kind: ids for kind, ids in gaps.items() if ids}


def verdict(statuses: list[str]) -> str:
    if statuses and all(status == "PASS" for status in statuses):
        return "PASS"
    return "FAIL" if "FAIL" in statuses else "INSUFFICIENT_EVIDENCE"


def admission(sample: dict, sides: dict[str, pd.DataFrame], routing_status: str) -> dict:
    formal_ids = sample["formal_request_ids"]
    gaps = {side: found for side, rows in sides.items()
            if (found := evidence_gaps(rows, formal_ids, sample["sides"][side]))}
    vllm_sides = [side for side in sides if side.startswith("vllm/")]
    mismatches = {}
    for side in sides:
        if side.startswith("frontier/"):
            found = sorted({request_id for vllm in vllm_sides
                            for request_id in token_count_mismatches(sides[vllm], sides[side])})
            if found:
                mismatches[side] = found
    blocked = ROUTING_GATE[routing_status] or ("INSUFFICIENT_EVIDENCE" if gaps or mismatches else None)
    return {"routing_status": routing_status, "request_id_gaps": gaps, "token_count_mismatches": mismatches,
            "blocked_status": blocked}


def s33_vllm_ttft(rows: pd.DataFrame) -> tuple[tuple, dict]:
    bound = float(rows["endpoint_offset_proxy_api_ms"].min())
    count = len(rows)
    numerator = float(rows["ttft_ms"].sum()) - bound * count
    return (numerator, count, count), {"bound_ms": bound, "vllm_ttft_mean_ms": float(rows["ttft_ms"].mean()),
                                       "vllm_ttft_adjusted_ms": numerator / count}


def single_reading(cell: dict, sample: dict, sides: dict[str, pd.DataFrame], checks: dict) -> dict:
    vllm_sides = [side for side in sides if side.startswith("vllm/")]
    [frontier_side] = [side for side in sides if side.startswith("frontier/")]
    run_values = {side: metric_values(sides[side]) for side in vllm_sides}
    runs = {}
    if cell["gate"] == "pd_s33":
        for side in vllm_sides:
            run_values[side]["ttft_ms"], runs[side] = s33_vllm_ttft(sides[side])
    # Decision PD-POOL: each metric's numerator and denominator are summed over the runs.
    vllm_metrics = {metric: tuple(map(sum, zip(*(values[metric] for values in run_values.values()))))
                    for metric in run_values[vllm_sides[0]]}
    reading = {}
    if runs:
        numerator, denominator, _ = vllm_metrics["ttft_ms"]
        reading["ttft_s33"] = {"decision": "S33-TTFT (ii)", "bound": "endpoint_offset_proxy_api_ms.min",
                               "runs": runs, "vllm_ttft_adjusted_ms": numerator / denominator}
    frontier_metrics = metric_values(sides[frontier_side])
    count = len(sample["formal_request_ids"])
    metrics = [metric_row(metric, frontier_side, vllm_metrics[metric], frontier_metrics[metric], count,
                          checks["blocked_status"]) for metric in vllm_metrics]
    return {**reading, "metrics": metrics, "verdict": verdict([row["status"] for row in metrics])}


def mode_pairs(sides: dict[str, pd.DataFrame]) -> dict[tuple[str, str], dict]:
    """Per (mode, metric), the values of the requests that reached that mode on both sides."""
    vllm_sides = [side for side in sides if side.startswith("vllm/")]
    members = [side for side in sides if side.startswith("frontier/")]
    pairs: dict[tuple[str, str], dict] = {}
    for run in vllm_sides:
        for member in members:
            joined = sides[run].join(sides[member], rsuffix="_member", how="inner")
            for metric in MODE_METRICS:
                mode_column = metric.replace("_ms", "_mode")
                agree = joined[joined[mode_column].notna() & (joined[mode_column] == joined[f"{mode_column}_member"])]
                if metric == "tpot_ms":
                    agree = agree[agree["request_num_decode_tokens"] > 1]
                for request_id, row in agree.iterrows():
                    entry = pairs.setdefault((row[mode_column], metric), {"vllm": [], "frontier": [], "requests": set()})
                    entry["vllm"].append(row[metric])
                    entry["frontier"].append(row[f"{metric}_member"])
                    entry["requests"].add(request_id)
    return pairs


def dp_pp_reading(cell: dict, sample: dict, sides: dict[str, pd.DataFrame], checks: dict) -> dict:
    vllm_sides = [side for side in sides if side.startswith("vllm/")]
    members = [side for side in sides if side.startswith("frontier/")]
    vllm_windows = Counter()
    for side in vllm_sides:
        vllm_windows.update(sample["sides"][side]["windows"])
    share = {mode: count / sum(vllm_windows.values()) for mode, count in sorted(vllm_windows.items())}
    reference_modes = sorted(mode for mode, value in share.items() if value >= REQUIRED_MODE_SHARE)
    per_mode, gated = {}, []
    for (mode, metric), entry in sorted(mode_pairs(sides).items()):
        vllm, frontier = statistics.mean(entry["vllm"]), statistics.mean(entry["frontier"])
        relative_error = abs(frontier - vllm) / abs(vllm) if vllm != 0 else None
        reading = {"vllm": vllm, "frontier": frontier, "relative_error": relative_error,
                   "pairs_n": len(entry["vllm"]), "requests_n": len(entry["requests"]),
                   "gated": len(entry["requests"]) >= MIN_MODE_REQUESTS}
        if reading["gated"]:
            reading["status"] = checks["blocked_status"] or (
                "INSUFFICIENT_EVIDENCE" if relative_error is None
                else "PASS" if relative_error <= RELATIVE_ERROR_LIMIT else "FAIL")
            gated.append(reading["status"])
        per_mode.setdefault(mode, {})[metric] = reading
    cell_metrics = {}
    vllm_values = [metric_values(sides[side]) for side in vllm_sides]
    member_values = [metric_values(sides[side]) for side in members]
    for metric in vllm_values[0]:
        vllm = statistics.mean(numerator / denominator for numerator, denominator, _ in
                               (values[metric] for values in vllm_values))
        frontier = statistics.mean(numerator / denominator for numerator, denominator, _ in
                                   (values[metric] for values in member_values))
        cell_metrics[metric] = {"vllm": vllm, "frontier": frontier,
                                "relative_error": abs(frontier - vllm) / abs(vllm) if vllm else None}
    return {
        "dp_pp_modes": {
            "decision": "T43-PAIRGATE", "mode_window_s": cell["dp_pp_gate"]["mode_window_s"],
            "windows": {side: sample["sides"][side]["windows"] for side in sides},
            "vllm_window_share": share, "reference_modes": reference_modes,
            "multi_mode_reference": len(reference_modes) > 1,
            "reference_modes_without_gated_pairs": [mode for mode in reference_modes
                                                    if not any(r["gated"] for r in per_mode.get(mode, {}).values())],
            "mode_outcome": "paired" if gated else "empty_pair_set",
            "modes": per_mode,
        },
        "cell_metrics_reported": cell_metrics,
        "verdict": verdict(gated) if gated else "INSUFFICIENT_EVIDENCE",
    }


def client_reading(cell: dict, sample: dict, sides: dict[str, pd.DataFrame], checks: dict) -> dict:
    """The canonical four gates, retaining and gating every independent repetition."""
    workload = sample["client_workload"]
    trace_schema = workload.get("schema") == "frontier.canonical_trace_workload.v1"
    expected = workload["lengths"]
    expected_rows = sample.get("client_request_tokens", {})
    problems = []
    references = sample["reference_admission"]
    vllm = [side for side in sides if side.startswith("vllm/")]
    members = [side for side in sides if side.startswith("frontier/")]
    if (len(references) != 1 or len(members) != 1
            or len(vllm) != workload["repetitions"]["clean_repetitions"]
            or any(status != "PASS" for status in references.values())
            or len(sample["formal_request_ids"]) != workload["selection"]["num_formal_requests"]):
        problems.append("reference_repetition_admission")
    for side, rows in sides.items():
        numeric = rows[NORMALIZED_COLUMNS[1:]]
        tpot = (rows["request_e2e_time_ms"] - rows["ttft_ms"]) / (rows["request_num_decode_tokens"] - 1)
        if trace_schema:
            token_mismatch = (set(rows.index) != set(expected_rows)
                              or any(request_id not in expected_rows
                                     or row["request_num_prefill_tokens"] != expected_rows[request_id]["prompt_tokens"]
                                     or row["request_num_decode_tokens"] != expected_rows[request_id]["output_tokens"]
                                     for request_id, row in rows.iterrows()))
        else:
            token_mismatch = (
                not rows["request_num_prefill_tokens"].eq(expected["prompt_tokens_per_request"]).all()
                or not rows["request_num_decode_tokens"].eq(expected["output_tokens_per_request"]).all())
        if ("ttft_semantic" not in rows or not rows["ttft_semantic"].eq(TTFT_SEMANTIC).all()
                or not all(math.isfinite(x) for x in numeric.to_numpy().flat)
                or token_mismatch
                or (tpot - rows["tpot_ms"]).abs().gt(CLOCK_TOLERANCE_MS).any()
                or rows.index.has_duplicates):
            problems.append(side)
    checks["client_metric_gaps"] = problems
    if problems:
        checks["blocked_status"] = checks["blocked_status"] or "INSUFFICIENT_EVIDENCE"

    def four(reading):
        reading["metrics"] = [r for r in reading["metrics"] if r["metric"] != "request_throughput_rps"]
        for row in reading["metrics"]:
            row["signed_delta"] = row["absolute_error"]
            row["absolute_error"] = abs(row["absolute_error"])
        reading["verdict"] = verdict([r["status"] for r in reading["metrics"]])
        return reading

    pooled = four(single_reading(cell, sample, sides, checks))
    repetitions = {side: four(single_reading(cell, sample,
                    {name: rows for name, rows in sides.items() if name == side or name in members}, checks))
                   for side in vllm}
    windows = {side: dict(first_submission_s=float(rows["arrival_s"].min()),
                         last_token_s=float(rows["completion_s"].max()),
                         window_s=float(rows["completion_s"].max() - rows["arrival_s"].min()),
                         total_tokens=int(rows[["request_num_prefill_tokens", "request_num_decode_tokens"]]
                                          .to_numpy().sum())) for side, rows in sides.items()}
    diagnostics = {side: dict(output_token_throughput_tps=float(rows["request_num_decode_tokens"].sum()) / windows[side]["window_s"],
                              request_throughput_rps=len(rows) / windows[side]["window_s"])
                   for side, rows in sides.items()}
    return {**pooled, "repetitions": repetitions, "formal_windows": windows,
            "pooled_diagnostic": pooled, "throughput_diagnostics": diagnostics,
            "reference_admission": references,
            "aggregation": "Every native repetition is gated independently against the same deterministic Frontier replay; pooled metrics are diagnostic, throughput is total tokens / summed formal windows",
            "verdict": verdict([r["verdict"] for r in repetitions.values()])}


def gate_reading(cell: dict, case: dict, rows_dir: Path) -> dict:
    sample, sides = read_rows(rows_dir)
    if sample["cell_id"] != cell["cell_id"]:
        raise ValueError(f"{rows_dir} holds the rows of {sample['cell_id']}, not {cell['cell_id']}")
    for side, rows in sides.items():
        missing = set(NORMALIZED_COLUMNS[1:]) - set(rows.columns)
        if missing:
            raise ValueError(f"{rows_dir / side}.csv lacks the normalized columns {sorted(missing)}")
        if cell["gate"] == "client" and rows.index.has_duplicates:
            sample["sides"][side].setdefault("duplicates", []).extend(rows.index[rows.index.duplicated()].tolist())
            sides[side] = rows[~rows.index.duplicated()]
    checks = admission(sample, sides, case["routing"]["status"])
    reader = {"dp_pp_pairs": dp_pp_reading, "client": client_reading}.get(cell["gate"], single_reading)
    reading = reader(cell, sample, sides, checks)
    return {"cell_id": cell["cell_id"], "gate": cell["gate"], "relative_error_limit": RELATIVE_ERROR_LIMIT,
            "ttft_semantic": TTFT_SEMANTIC if cell["gate"] == "client" else "request_arrival_to_prefill_completion",
            "sides": sorted(sides),
            "formal_request_count": len(sample["formal_request_ids"]), **checks, **reading}
