"""Classify the diagnostic ledger without admitting a candidate price.

Budget rows are exclusive algebraic allocations, not a causal fit. The known
routing allocation uses a rounded retained position-profile median; its kernel
gap allocation is conditional on the existing once-per-kernel rule. Neither is
an observed correction. Unresolved amounts stay signed. No runtime model runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parent.parent
C = "C/vllm/"
N = "N/vllm/models/step5/nvidia/model.py:"
F = "frontier/"
CATEGORIES = {"a": "residual under YC's principle", "b": "native benchmark difference",
              "c": "confirmed payload- or configuration-determined price error", "unresolved": "unresolved"}

# Native caller, profile boundary, Frontier owner, and evidence still needed.
OWNERS = {
 "attention": (N+"1409,1423; N/vllm/models/step5/nvidia/sparse_attention.py:17-21,66 ; P/vllm/v1/attention/backends/flash_attn.py:813-847,1599,1754-1771 -> P/vllm/vllm_flash_attn/flash_attn_interface.py:122-173,393-424 (Python interface retained; exact C++ prepare_varlen launch unresolved)",
  F+"profiling/step5/vllm_wrapper.py:202-203,252,293-306,552-566: full clean attention callable, TP excluded; metadata prepared before timing; separate trace at579-587",
  "stage:step5_layer_e2e; separate stage norms; attention gaps suppressed at frontier/execution_time_predictor/kernel_gap.py:195-198",
  "Reconcile whether native forwards cached scheduler metadata versus a runtime FA3 preparation path; exact C++ prepare_varlen launch and matched untraced timing remain unavailable. New collection needs approval."),
 "norm": (N+"2025,2029,2036", F+"profiling/linear_op/linear_op_impl.py:981-989: input norm, residual fused where native norm fuses it", "stage:attn_norm_time / input_layernorm", "Match exact fused norm/precision rows and untraced timing; do not add residual work already inside norm."),
 "merge": (N+"1976-1979,2001", F+"profiling/linear_op/linear_op_impl.py:99-103,964-970: native add_fp32 merge timer", "post_combine:step5_ffn_merge", "Reconcile native separate attention residual/add class with the FFN merge owner and fused norm scopes; then match timing basis."),
 "shared": (N+"1817,2050,2057", F+"profiling/linear_op/linear_op_impl.py:958-970,1004-1009: shared up/act/down and post-attention norm; collectives separate", "pre_dispatch:post_attention_layernorm,share_expert_up_proj,share_expert_act,share_expert_down_proj", "Match the complete shared block and its post-attention norm/precision basis; the inherited class includes norm."),
 "router": (N+"1819", F+"profiling/moe/moe_wrapper.py:222-235: gating-linear and routing producers are distinct", "pre_dispatch:moe_gating_linear", "Match FP32 gating input/output and source kernel timing; a traced difference is insufficient for a value change."),
 "routing": (N+"1821-1823; C/vllm/model_executor/layers/fused_moe/layer.py:295 selects router ; P/vllm/model_executor/layers/fused_moe/router/routing_simulator_router.py:236-260,382-405 (published position-scoped native router)", F+"profiling/moe/moe_impl.py:294-312,348-360: balanced fused top-k versus native Simulated position route", "pre_dispatch:moe_gating_routing_topk; current balanced routing remains", "Representative position median is 0.015054 ms at EP32/b16 (rounded retained routing_prices.txt); a switch is parked and needs YC's decision."),
 "quant": (C+"model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:37-45,155-157 (before dispatch)",
  F+"profiling/moe/moe_vllm_kernel.py:938-944 -> fp8_block_experts.py:9-13,182-208: grouped composite includes local no-DP quantization; CC _tensors casts outside timer at vllm_collective_benchmark.py:433-441",
  "No separate follow-up-2 class owner; candidate owner moe_grouped_gemm/routed_compute and its kernel count (inclusive); source-local versus gathered allocation unresolved",
  "Compare source-local quantization of 16 rows with exact inclusive grouped-expert features/input rows/defer flags. Do not append +0.20 ms to the routed composite."),
 "dense": (N+"2011", F+"profiling/linear_op/linear_op_impl.py:958-963,1004-1009: dense MLP and its norm; down-proj TP separate", "stage:mlp_norm_time,mlp_layer_up_proj_execution_time,mlp_layer_act_execution_time,mlp_layer_down_proj_execution_time", "Match layer-specific precision/width and native untraced timing before a price edit."),
 "logits": (N+"2413-2416; C/vllm/v1/worker/gpu/model_runner.py:1641-1642,2164-2166", "Absent from merged04 linear/attention compute tables; a sampler host scope can include output work when enabled (cpu_overhead/vllm_cpu_probe.py:34,338)", "No matched body operator; stage:sampler_e2e_time is zero with skip_cpu_overhead_modeling (sklearn_execution_time_predictor.py:7023-7031). Tail/global ownership unresolved", "Establish output-device versus host/sampler boundary and matched timing basis. CPU sampler inclusion is a possible owner, not evidence of a current nonzero charge."),
 "tp": (C+"model_executor/layers/linear.py:1781 (attention/dense/shared); C/vllm/model_executor/layers/fused_moe/runner/moe_runner.py:483-515 (routed)", F+"profiling/collectives/vllm_collective_benchmark.py:467-470,555-593: BF16 TP8 graph collective only, shortest-rank five-call event batch, payload-specific last-entry medians at214-279", "272 CC all_reduce costs: attention92,dense4,shared88,routed88; current price 0.007622400 ms/call", "Obtain per-call native payload receipts and matching single-call/event estimator, interleaving and buffer registration. Remaining signed difference is not confirmed price error."),
 "embedding": (C+"model_executor/layers/vocab_parallel_embedding.py:529-563", "Separate collective benchmark embedding row; measured stage input_cast profile excludes embedding reduction", "No matched measured embedding CC owner; dummy stage has embedding_tensor_parallel_allreduce at sklearn_moe_execution_time_predictor.py:1634, inactive here", "Match embedding dtype/payload and model-input/host boundary; neither dummy ownership nor a benchmark row proves measured-path coverage."),
 "logits_gather": (C+"model_executor/layers/logits_processor.py:128-135,187-195; "+N+"2415-2416", "Separate all_gather benchmark row, BF16[16112], not a TP all_reduce; no logits compute-table operator", "No matched body CC owner; sampler/output scope unresolved and CPU modeling skipped", "Match actual useful logits rows, bytes and sampler boundary; do not equate live-request all_gather to padded TP reductions."),
 "tp_skew": (C+"model_executor/layers/linear.py:1781; C/vllm/model_executor/layers/fused_moe/runner/moe_runner.py:515 (collective exits)", "Last-entry price removes the approved benchmark entry-skew component; no rank/exit-skew profile term", "Recorded native residual only; no rank-specific Frontier owner", "No price under current principle. Equal-end/clock alignment uncertainty stays visible."),
 "pause": (N+"2041 (layer-0 self_attn), after C/vllm/model_executor/layers/vocab_parallel_embedding.py:562-563", "Native idle interval, not operator work; no separately priced profile", "Recorded residual, once in idle_layer0_pause", "No price under current principle; a fine-grained causal explanation would not itself authorize a term."),
 "gaps": (N+"1817-1823,2041,2050 (intervals between the named native kernels)", F+"execution_time_predictor/kernel_gap.py:95-126,157-180,195-207; Qwen3-235B gap proxy 0.429872644 us/graph gap", "stage:kernel_gap_time,gap:pre_dispatch,gap:post_combine; gap:routed_compute already in expert composite", "Reconcile exact count ownership and composite timing before using a deficit; proxy stack differs from Step5 (torch2.8/cu128 versus2.13/cu130). Attention event-composite suppression is intentional."),
 "dispatch": (C+"model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:181-187 -> distributed/device_communicators/all2all.py:85-97,144-152", F+"profiling/collectives/vllm_collective_benchmark.py:481-493,555-593: all_gatherv only; preparation casts outside timer", "phase:dispatch, CC predict_dp_rows(all_gatherv), 85 FP8+3 BF16 calls over eight concurrent DP4 rails", "Confirm bytes/dtypes/graph/buffer receipts and matched single-call versus five-call estimator. Native min-peer transport alone is not a deterministic price error."),
 "dispatch_residual": (C+"distributed/device_communicators/all2all.py:148-152 (arrivals/rail exits)", "No separately admitted skew/stall profile term; isolated benchmark estimator is not native residual re-collection", "Residual inside dispatch block; no rank/rail correction", "No price under current principle. Native traced frequency and equal-end uncertainty persist."),
 "dispatch_idle": (C+"model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:155-187 (interval before dispatch kernel)", "Standalone benchmark event batch can cover internal call gaps; native preceding idle has no separately matched operator profile", "Native residual within dispatch block, not an extra non-MoE row or a new CC gap term", "No new term under the current principle; preserve trace-only idle/boundary uncertainty."),
 "combine": (C+"model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:210-245 -> distributed/device_communicators/all2all.py:163-173,193-205", F+"profiling/collectives/vllm_collective_benchmark.py:494-496: historical reduce_scatterv; retained native combine_into_output shares communicator _reduce_scatterv at cuda_communicator.py:512-620", "phase:combine, CC predict_dp_rows(reduce_scatterv), 88 BF16 calls over DP4 rails", "Match historical buffer/API policy, actual bytes, graph/interleaving and estimator. API naming difference alone does not prove a timed copy or payload error."),
 "combine_residual": (C+"distributed/device_communicators/all2all.py:172,204-205", "No separately admitted slowest-rail or stall term", "Residual inside combined expert-plus-combine block", "No price under current principle; no native expert peer wait is appended."),
 "expert_remainder": (N+"1821-1823; C/vllm/model_executor/layers/fused_moe/modular_kernel.py:1200,1382,1424-1501 (prepare/experts/finalize)", F+"profiling/moe/moe_vllm_kernel.py:938-944 and fp8_block_experts.py:182-208: inclusive local routed composite; separate shuffling suppressed at moe_operator_times.py:599-604", "phase:routed_compute uses per-layer max EP lane, plus phase:combine; quant/gaps/work and clipped/full-kernel boundaries not independently reconciled", "Retain one combined block; resolve inclusive quantization, local features and boundaries before extracting any price. Native expert peer wait2.485837/3.229432 is diagnostic only."),
 "tail": (C+"model_executor/layers/logits_processor.py:128-135; C/vllm/v1/worker/gpu/model_runner.py:1642,2164-2166 (nearest output caller; tail not operator-attributed)", "Native tail after the final logits collective to last per-step kernel; no matched standalone tail profile", "Unresolved output/sampler scope; no new tail term", "Attribute retained tail intervals to output operators and host boundary with like timing; native tail is not an approved residual offset."),
 "unmatched": (N+"2131 (input cast),2142-2143 (final residual)", F+"profiling/linear_op/linear_op_impl.py:1162-1196: input_cast/final_residual; one gap each", "stage:input_cast,stage:final_residual and corresponding gap terms; explicit stage scopes in sklearn_moe_execution_time_predictor.py:1564-1616", "Reconcile native class ownership for these already charged terms; do not remove them merely to improve the gap."),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    budget = json.loads(args.budget.read_text())
    proxy = json.loads((HERE / "audit_inputs.json").read_text())
    graph_gap_ms = float(next(r["kernel_gap_us"] for r in proxy["gap_proxy"] if r["execution_mode"] == "cuda_graph")) / 1000
    # Rounded existing summary. This is a policy allocation only, never a proposed price.
    routing_position_ms = 0.015054
    rows = []
    def add(key, label, category, values, owner_key=None, basis="observed budget allocation"):
        native, profile, frontier, needed = OWNERS[owner_key or key]
        rows.append({"id": key, "label": label, "category": category, "category_label": CATEGORIES[category],
                     "signed_native_minus_frontier_ms": dict(zip(("t036", "t048"), values)),
                     "size_basis": basis, "native_caller": native, "profile_inclusion_exclusion": profile,
                     "frontier_owner": frontier, "evidence_needed": needed,
                     "pricing_requires_yc_approval": "No price eligible under settled principle/decision; changing modeling or routing needs YC's decision" if category in ("a", "b") else "Yes: any new modeling, profile-value change or re-collection; further existing-data CPU audit needs none",
                     "price_approved_implemented_or_admitted": False})
    classes_key = "observed_classes_ms" if budget["mode"] == "observed_and_fixed" else "fixed_classes_ms"
    partition_key = "observed_partition" if budget["mode"] == "observed_and_fixed" else "fixed_partition"
    cols = budget["columns"]
    dif = lambda name: [c["native_classes_ms"][name] - c[classes_key][name] for c in cols]
    for key, label, cl in (("attention", "Attention callable / timing basis", "attention_layer_kernels"),
                           ("norm", "Input norm", "input_norm"), ("merge", "Residual/add versus FFN merge", "residual_add_or_ffn_merge"),
                           ("shared", "Shared expert plus post-attention norm", "shared_expert_compute"),
                           ("router", "Router GEMM", "router_gemm")):
        add(key, label, "unresolved", dif(cl))
    route = [88*routing_position_ms - c[classes_key]["routing_chain"] for c in cols]
    add("routing", "Position routing policy allocation", "b", route,
        basis="representative rounded EP32/b16 position-profile median minus observed balanced cost, not a simulated switch")
    add("routing_remainder", "Routing class beyond representative policy allocation", "unresolved",
        [d-r for d, r in zip(dif("routing_chain"), route)], "routing",
        "algebraic remainder; traced and representative profile medians are not identical")
    add("quant", "FP8 source dispatch quantization", "unresolved", dif("dispatch_fp8_quant"),
        basis="empty inherited local mapping, inclusive routed profile may already price quantization")
    add("dense", "Dense MLP", "unresolved", dif("dense_mlp_compute"))
    add("logits", "Logits-tail compute", "unresolved", dif("logits_tail_compute"))
    add("tp", "Matched 272 TP reductions", "unresolved", [c["native_tp_scope"]["matched_272_native_reductions_ms"] - c[classes_key]["tp_all_reduce"] for c in cols])
    add("embedding", "Native embedding reduction within inherited TP class", "unresolved", [c["native_tp_scope"]["native_embedding_reduction_ms"] for c in cols])
    add("logits_gather", "Native logits all-gather within inherited TP class", "unresolved", [c["native_tp_scope"]["native_logits_all_gather_ms"] for c in cols])
    add("tp_skew", "TP exit skew, counted once", "a", dif("tp_exit_skew"))
    add("pause", "Layer-0 pause, counted once", "a", dif("idle_layer0_pause"))
    gap_extra = 88*11*graph_gap_ms
    add("routing_gaps", "Extra position routing kernels under existing gap rule", "b", [gap_extra]*2, "gaps",
        "conditional count allocation (11 extra kernels x88 layers xexisting graph gap); already inside idle class, not an additional body cost")
    add("gaps", "Remaining non-MoE idle/count/proxy allocation", "unresolved", [v-gap_extra for v in dif("idle_between_kernels")],
        basis="algebraic idle remainder after conditional routing allocation; contains attention-composite scope uncertainty")
    detail_prefix = "observed" if budget["mode"] == "observed_and_fixed" else "fixed"
    dispatch = [c[detail_prefix+"_dispatch_detail"]["parts"] for c in cols]
    for key, name, label, cat, owner in (
        ("dispatch", "transport_minus_price_ms", "Dispatch transport minus price", "unresolved", "dispatch"),
        ("dispatch_rare", "rare_events_ms", "Dispatch rare stalls/late launches", "a", "dispatch_residual"),
        ("dispatch_ordinary", "ordinary_rail_peer_wait_ms", "Dispatch ordinary rail/peer wait", "a", "dispatch_residual"),
        ("dispatch_arrival", "engine_arrival_layer0_ms", "Layer-0 engine arrival inside dispatch", "a", "dispatch_residual"),
        ("dispatch_idle", "preceding_idle_ms", "Dispatch preceding idle / boundary rounding", "a", "dispatch_idle")):
        add(key, label, cat, [d[name] for d in dispatch], owner)
    combine = [c[detail_prefix+"_expert_combine_detail"]["parts"] for c in cols]
    for key, name, label, cat in (
        ("combine", "combine_transport_minus_price_ms", "Combine transport minus price", "unresolved"),
        ("combine_residual", "combine_critical_rail_excess_ms", "Combine critical-rail excess", "a"),
        ("expert_remainder", "expert_work_peer_wait_and_boundary_remainder_ms", "Expert/combine work and boundary remainder", "unresolved")):
        add(key, label, cat, [c[name] for c in combine])
    for key, label, row in (("tail", "Native post-collective tail", "native_tail"),
                            ("unmatched", "Already priced unmatched Frontier stage terms", "unmatched_frontier")):
        add(key, label, "unresolved", [c[partition_key]["rows"][row]["native_minus_frontier_ms"] for c in cols])
    errors = {tag: sum(r["signed_native_minus_frontier_ms"][tag] for r in rows) - c[partition_key]["body_gap_ms"]
              for tag,c in zip(("t036","t048"),cols)}
    subtotals = {cat:{tag:sum(r["signed_native_minus_frontier_ms"][tag] for r in rows if r["category"]==cat)
                      for tag in ("t036","t048")} for cat in CATEGORIES}
    baselines = {}
    for case in ("h200_32", "h200_64"):
        data=json.loads((TASK / "evidence/d31_13_option4/ge10" / f"{case}_compare_gate_0.1.json").read_text())
        mean=next(r for r in data["rows"] if r["metric"]=="tpot_ms.mean")
        baselines[case]={"measured_tpot_mean":mean,"gate_passes":sum(r["status"]=="PASS" for r in data["rows"]),
                         "gate_failures":[r["metric"] for r in data["rows"] if r["status"]=="FAIL"]}
    eligible=[r["id"] for r in rows if r["category"]=="c"]
    result={"diagnostic_only":True,"budget_mode":budget["mode"], "budget_path":str(args.budget),
            "budget_sha256":hashlib.sha256(args.budget.read_bytes()).hexdigest(),
            "rows":rows,"category_subtotals_ms":subtotals,"classification_closure_error_ms":errors,
            "eligible_category_c_candidates":eligible,"measured_ge10_baselines":baselines,
            "hypothetical_sensitivity":{
                "label":"Hypothetical sensitivity analysis for YC's decision. No candidate price is approved, implemented, or admitted. It is not a simulated result or a calibration PASS.",
                "eligible_set":eligible,"signed_changes_ms":{"h200_32":0.0,"h200_64":0.0},
                "projection_status":"UNVERIFIED for a nonzero correction: no established category-(c) price, no workload weighting or DP2 transfer evidence",
                "empty_set_arithmetic":"Only the empty sum is +0.000000 ms. Under unchanged scheduling it leaves the measured baseline numerically unchanged, and establishes no improved metric or calibration gate.",
                "workload_assumptions":"No weighting of t036/t048 as the full workload. A nonzero projection would need workload-frequency/critical-path weights and unchanged scheduling, or a simulator rerun after separate approval.",
                "case_transfer":"No DP4 window transfer to E/DP2. E's TPOT mean already passes; TPOT p50/E2E p50 fail."},
            "status":"PASS" if all(abs(e)<=0.01 for e in errors.values()) and len({r['id'] for r in rows})==len(rows) else "FAIL"}
    args.output.write_text(json.dumps(result,indent=1)+"\n")
    print(result["status"],len(rows),"exclusive classified rows; closure",errors,"eligible category(c)",eligible)
    if result["status"]!="PASS": raise SystemExit(1)

if __name__=="__main__": main()
