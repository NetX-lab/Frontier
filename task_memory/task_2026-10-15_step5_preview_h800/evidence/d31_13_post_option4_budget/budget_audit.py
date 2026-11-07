"""Reprice ge08's fixed footprint and check an optional observed ge10 ledger.

Imports follow-up-2's native_classes/FRONTIER_TERMS and uses the frozen ge10
MeasuredCCBackend public lookups. No simulator execution, profile edits, fitting,
or pricing admission. Complete expert phase plus combine remains one block.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
GE10 = ROOT.parent / "step5-d31-13-payload"
sys.path.insert(0, str(HERE.parent / "d31_13_nonmoe_device_time"))
from nonmoe_reconciliation import FRONTIER_TERMS, native_classes
sys.path.insert(0, str(GE10))
from frontier.cc_backend.backends.measured_cc_backend import MeasuredCCBackend

NONMOE = Path("/data/ycfeng/tmp/d31_13_nonmoe")
RAILS = Path("/data/ycfeng/tmp/d31_13_dispatch")
TOLERANCE_MS = 0.01
TP_COUNTS = {
    "stage:attention_all_reduce_time": 92,
    "stage:mlp_all_reduce_time": 4,
    "pre_dispatch:share_expert_tensor_parallel_allreduce": 88,
    "post_combine:moe_tensor_parallel_allreduce": 88,
}
EXPECTED = {"tp_all_reduce": -1.248154, "moe_dispatch": -0.665318,
            "moe_combine": -1.398144, "total": -3.311616}


def load(path):
    return json.loads(path.read_text())


def checked(error):
    return abs(error) <= TOLERANCE_MS


def frontier_classes(median):
    return {name: sum(median.get(term, 0.) for term in terms)
            for name, terms in FRONTIER_TERMS.items()}


def body(median):
    return median["step_ms"] - median["outside_waves_ms"] + median["stage_scalar:total_time_ms"]


def partition(native, native_body, frontier, frontier_body):
    names = [n for n in FRONTIER_TERMS if not n.startswith("moe_")]
    rows = {
        "non_moe": (sum(native[n] for n in names), sum(frontier[n] for n in names)),
        "dispatch_block": (native["moe_dispatch"], frontier["moe_dispatch"]),
        "expert_phase_plus_combine": (native["moe_expert"] + native["moe_combine"],
                                       frontier["moe_expert"] + frontier["moe_combine"]),
        "native_tail": (native_body - sum(native.values()), 0.),
        "unmatched_frontier": (0., frontier_body - sum(frontier.values())),
    }
    table = {n: {"native_ms": a, "frontier_ms": b, "native_minus_frontier_ms": a - b}
             for n, (a, b) in rows.items()}
    errors = {
        "native_ms": sum(v[0] for v in rows.values()) - native_body,
        "frontier_ms": sum(v[1] for v in rows.values()) - frontier_body,
        "gap_ms": sum(a - b for a, b in rows.values()) - (native_body - frontier_body),
        "non_moe_mapping_ms": sum(table["non_moe"][k] for k in ("native_minus_frontier_ms",))
        - sum(native[n] - frontier[n] for n in names),
    }
    return {"rows": table, "native_body_ms": native_body, "frontier_body_ms": frontier_body,
            "body_gap_ms": native_body - frontier_body, "closure_errors": errors,
            "status": "PASS" if all(checked(e) for e in errors.values()) else "FAIL"}


def dispatch_detail(native, frontier, rail):
    d = rail["dispatch"]
    transport = d["mean_transport_mean_ms"]
    excess = d["mean_critical_rail_excess_ms"]
    wait0, wait1 = (d[f"mean_critical_wait_{n}_ms"] for n in ("layer0", "layers1"))
    preceding_idle = native["moe_dispatch"] - transport - excess - wait0 - wait1
    rare = (d["mean_critical_rail_excess_stall_layers_ms"]
            + d["mean_critical_wait_layer0_late_launch_ms"]
            + d["mean_critical_wait_layers1_late_launch_ms"]
            + d["mean_critical_wait_layers1_stall_layers_ms"])
    structural = (excess - d["mean_critical_rail_excess_stall_layers_ms"]
                  + wait1 - d["mean_critical_wait_layers1_late_launch_ms"]
                  - d["mean_critical_wait_layers1_stall_layers_ms"])
    arrival = wait0 - d["mean_critical_wait_layer0_late_launch_ms"]
    parts = {"transport_minus_price_ms": transport - frontier["moe_dispatch"],
             "rare_events_ms": rare, "ordinary_rail_peer_wait_ms": structural,
             "engine_arrival_layer0_ms": arrival, "preceding_idle_ms": preceding_idle}
    error = sum(parts.values()) - (native["moe_dispatch"] - frontier["moe_dispatch"])
    return {"parts": parts, "closure_error_ms": error, "status": "PASS" if checked(error) else "FAIL"}


def expert_combine_detail(native, frontier, rail):
    c = rail["combine"]
    difference = native["moe_expert"] + native["moe_combine"] - frontier["moe_expert"] - frontier["moe_combine"]
    transport = c["mean_transport_mean_ms"] - frontier["moe_combine"]
    excess = c["mean_critical_rail_excess_ms"]
    remainder = difference - transport - excess
    parts = {"combine_transport_minus_price_ms": transport, "combine_critical_rail_excess_ms": excess,
             "expert_work_peer_wait_and_boundary_remainder_ms": remainder}
    error = sum(parts.values()) - difference
    return {"parts": parts, "closure_error_ms": error,
            "native_peer_wait_ms_diagnostic_only": c["mean_critical_wait_layer0_ms"] + c["mean_critical_wait_layers1_ms"],
            "status": "PASS" if checked(error) else "FAIL"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ge10-steps", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = GE10 / "data/profiling/network/h200_dgx/step5_tp8_dp4/summary.csv"
    backend = object.__new__(MeasuredCCBackend)
    backend._source_path = str(summary)
    backend._curves, backend._dp_curves = backend._load_curves()
    tp = backend.predict_allreduce(16 * 8192, 8, comm_domain="ATTN_TP", cuda_graph=True)
    dispatch_fp8 = backend.predict_dp_rows("all_gatherv", (16,) * 4, 4288, True, "dp")
    dispatch_bf16 = backend.predict_dp_rows("all_gatherv", (16,) * 4, 8256, True, "dp")
    combine = backend.predict_dp_rows("reduce_scatterv", (16,) * 4, 8192, True, "dp")
    prices = {"tp_all_reduce": 272 * tp, "moe_dispatch": 85 * dispatch_fp8 + 3 * dispatch_bf16,
              "moe_combine": 88 * combine}
    baseline = load(NONMOE / "frontier_steps.json")
    observed = load(args.ge10_steps) if args.ge10_steps else None
    columns = []
    for tag, size in (("t036", 9), ("t048", 13)):
        key = f"{size}:no_host_delay"
        old = baseline["sizes"][key]["median"]
        old_classes = frontier_classes(old)
        blocks_input = load(NONMOE / f"native/blocks_{tag}.json")
        native, native_body = native_classes(NONMOE / f"native/blocks_{tag}.json")
        native_blocks = blocks_input["summary"]["blocks"]
        native_errors = {
            "max_record_closure_error_ms": blocks_input["summary"]["max_abs_closure_error_us"] / 1000,
            "class_sum_plus_retained_tail_minus_body_ms": sum(native.values()) + blocks_input["summary"]["tail_ms"] - native_body,
            "block_sum_plus_retained_tail_minus_body_ms": sum(v["total_ms"] for n, v in blocks_input["summary"]["blocks"].items()
                if n != "step_start") + blocks_input["summary"]["tail_ms"] - native_body,
        }
        fixed_classes = {**old_classes, **prices}
        repricing = {n: {"ge08_ms": old_classes[n], "ge10_fixed_ms": prices[n],
                         "signed_change_ms": prices[n] - old_classes[n],
                         "reference_signed_change_ms": EXPECTED[n],
                         "reference_error_ms": prices[n] - old_classes[n] - EXPECTED[n]}
                     for n in prices}
        delta = sum(r["signed_change_ms"] for r in repricing.values())
        fixed_body = body(old) + delta
        rail = load(RAILS / f"rails_{tag}.json")["summary"]["native"]
        fixed = partition(native, native_body, fixed_classes, fixed_body)
        unmatched_names = ("stage:input_cast", "stage:final_residual", "stage:input_cast_kernel_gap_time",
                           "stage:final_residual_kernel_gap_time")
        fixed_unmatched_error = fixed_body - sum(fixed_classes.values()) - sum(old[n] for n in unmatched_names)
        tp_scope = {
            "inherited_tp_ending_class_ms": native["tp_all_reduce"],
            "native_embedding_reduction_ms": native_blocks["embedding"]["tp_all_reduce_ms"],
            "native_logits_all_gather_ms": native_blocks["tail_logits"]["tp_all_reduce_ms"],
        }
        tp_scope["matched_272_native_reductions_ms"] = (native["tp_all_reduce"]
            - tp_scope["native_embedding_reduction_ms"] - tp_scope["native_logits_all_gather_ms"])
        tp_scope["matched_272_native_minus_ge10_ms"] = tp_scope["matched_272_native_reductions_ms"] - prices["tp_all_reduce"]
        column = {"native_window": tag, "frontier_requests": size,
                  "baseline_steps": baseline["sizes"][key]["steps"],
                  "fixed_footprint_repricing": repricing, "total_signed_change_ms": delta,
                  "total_reference_error_ms": delta - EXPECTED["total"], "fixed_partition": fixed,
                  "native_classes_ms": native, "native_independent_closure_errors": native_errors,
                  "native_tp_scope": tp_scope,
                  "native_dispatch_idle_ms": native_blocks["moe_dispatch"]["idle_ms"],
                  "fixed_unmatched_independent_closure_error_ms": fixed_unmatched_error,
                  "native_retained_tail_ms": blocks_input["summary"]["tail_ms"],
                  "ge08_classes_ms": old_classes,
                  "fixed_classes_ms": fixed_classes,
                  "fixed_dispatch_detail": dispatch_detail(native, fixed_classes, rail),
                  "fixed_expert_combine_detail": expert_combine_detail(native, fixed_classes, rail)}
        if observed:
            new = observed["sizes"][key]["median"]
            new_classes = frontier_classes(new)
            checks = {n: {"observed_ge10_ms": new_classes[n],
                          "observed_signed_change_ms": new_classes[n] - old_classes[n],
                          "fixed_signed_change_ms": repricing[n]["signed_change_ms"],
                          "observed_minus_fixed_ms": new_classes[n] - prices[n],
                          "status": "PASS" if checked(new_classes[n] - prices[n]) else "FAIL"}
                      for n in prices}
            observed_total = sum(r["observed_signed_change_ms"] for r in checks.values())
            column["observed_total_collective_check"] = {
                "observed_signed_change_ms": observed_total,
                "fixed_signed_change_ms": delta,
                "observed_minus_fixed_ms": observed_total - delta,
                "status": "PASS" if checked(observed_total - delta) else "FAIL",
            }
            atomic = {n for terms in FRONTIER_TERMS.values() for n in terms}
            atomic.update(n for n in old if n.startswith(("stage:", "gap:", "pre_dispatch:",
                                                          "routed_compute:", "post_combine:")))
            cc = set(TP_COUNTS)
            changes = {n: {"ge08_ms": old.get(n, 0.), "ge10_ms": new.get(n, 0.),
                           "signed_change_ms": new.get(n, 0.) - old.get(n, 0.),
                           "is_atomic_cost": n in atomic,
                           "is_tp_cost": n in cc}
                       for n in sorted(set(old) | set(new))}
            non_cc = {n: row for n, row in changes.items() if n in atomic - cc
                      and not n.startswith("phase:") and abs(row["signed_change_ms"]) > TOLERANCE_MS}
            unmatched_error = body(new) - sum(new_classes.values()) - sum(new[n] for n in unmatched_names)
            column["unmatched_independent_closure_error_ms"] = unmatched_error
            column["observed_body_signed_change_ms"] = body(new) - body(old)
            column["observed_body_change_minus_fixed_collectives_ms"] = body(new) - body(old) - delta
            column["observed_tp_term_checks"] = {n: {
                "count": count, "ge08_ms": old[n], "ge10_ms": new[n], "fixed_ge10_ms": count * tp,
                "observed_minus_fixed_ms": new[n] - count * tp,
                "status": "PASS" if checked(new[n] - count * tp) else "FAIL"}
                for n, count in TP_COUNTS.items()}
            column.update({"observed_steps": observed["sizes"][key]["steps"],
                           "observed_partition": partition(native, native_body, new_classes, body(new)),
                           "observed_classes_ms": new_classes, "observed_vs_repriced": checks,
                           "all_term_changes": changes, "noncollective_changes_over_0_01_ms": non_cc,
                           "observed_dispatch_detail": dispatch_detail(native, new_classes, rail),
                           "observed_expert_combine_detail": expert_combine_detail(native, new_classes, rail),
                           "unmatched_stage_operators_ms": {n: new[n] for n in
                               ("stage:input_cast", "stage:final_residual", "stage:input_cast_kernel_gap_time",
                                "stage:final_residual_kernel_gap_time")}})
        columns.append(column)
    tests = []
    for c in columns:
        tests += [checked(c["total_reference_error_ms"]), checked(c["fixed_unmatched_independent_closure_error_ms"])]
        tests += [checked(e) for e in c["native_independent_closure_errors"].values()]
        tests += [checked(r["reference_error_ms"]) for r in c["fixed_footprint_repricing"].values()]
        tests += [c[n]["status"] == "PASS" for n in ("fixed_partition", "fixed_dispatch_detail", "fixed_expert_combine_detail")]
        if observed:
            tests += [checked(c["unmatched_independent_closure_error_ms"]), c["observed_total_collective_check"]["status"] == "PASS"]
            tests += [r["status"] == "PASS" for r in c["observed_tp_term_checks"].values()]
            tests += [c[n]["status"] == "PASS" for n in ("observed_partition", "observed_dispatch_detail", "observed_expert_combine_detail")]
            tests += [r["status"] == "PASS" for r in c["observed_vs_repriced"].values()]
    result = {"diagnostic_only": True, "mode": "observed_and_fixed" if observed else "fixed_only",
              "source": str(GE10), "summary_path": str(summary),
              "summary_sha256": hashlib.sha256(summary.read_bytes()).hexdigest(),
              "price_per_call_ms": {"tp": tp, "dispatch_fp8": dispatch_fp8,
                                    "dispatch_bf16": dispatch_bf16, "combine": combine},
              "tolerance_ms": TOLERANCE_MS, "columns": columns,
              "status": "PASS" if all(tests) else "FAIL"}
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(result["mode"], result["status"])
    for c in columns:
        print(c["native_window"], "collective delta", c["total_signed_change_ms"],
              "fixed gap", c["fixed_partition"]["body_gap_ms"],
              "observed gap", c.get("observed_partition", {}).get("body_gap_ms"))
    if not all(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
