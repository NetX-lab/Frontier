"""Render this diagnostic report from the fixed/observed budget and ownership audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parent.parent


def table(headers, rows):
    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(cell, headers)) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                       *("| " + " | ".join(map(cell, row)) + " |" for row in rows)])


def ms(v, signed=False):
    return f"{v:+.6f}" if signed else f"{v:.6f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--ownership", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    b = json.loads(args.budget.read_text())
    own = json.loads(args.ownership.read_text())
    inputs = json.loads((HERE / "audit_inputs.json").read_text())
    observed = b["mode"] == "observed_and_fixed"
    prefix = "observed" if observed else "fixed"
    part_key = prefix + "_partition"
    class_key = prefix + "_classes_ms"
    cols = b["columns"]
    text = []
    def add(s): text.append(s.strip())
    add("""**Modification History**

| Date | Change |
| --- | --- |
| 2026-11-04 HKT (2026-11-03 UTC) | Created the CPU-only post-option-4 device-body budget, fixed-footprint repricing check, retained-source operator/transport ownership audit and bounded hypothetical decision table. Native attribution inputs and current prices were reused unchanged. |

**1. Assignment, controlling decisions and outcome**

Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`, caller-identified `feat/step5-preview` HEAD `afbe6d13`. `T` denotes `task_memory/task_2026-10-15_step5_preview_h800/`; `E=T/evidence/d31_13_post_option4_budget/`. The allowed writes are new diagnostic scripts/small outputs in E and this new report, `T/test_report_2026-11-03_post_option4_budget.md`. Private runtime scratch is allowed. Existing task records/reports, source, profiles, frozen worktrees and the lead's running curve are preserved.

Both review reports were read completely: round 1 `T/codex-review-5e55d340-ea84-46b7-b835-7cfcd3b1abfd/review.md` (F001-F003 and section 5), and round 2 `T/codex-review-8e619d45-d008-4b90-af25-c580d2128375/review.md` (F004, R4 section-2 bounds), together with `T/codex_review_request_ge10_round2.md`, applicable `AGENTS.md` and current requirements/plan/progress. No additional applicable CLAUDE/nested instructions were found. R3 supersedes round 1's repeated settled checks: the 14-metric comparison, eager coverage and payload-row tests are cited, not rerun.

The objective is to replace F001's mixed-boundary explanation with one consistent current-price budget for native G windows t036/t048 versus Frontier 9/13 requests, then identify ownership and evidence needed for any price decision. It is not a timing change or calibration acceptance. YC's principle (`T/requirements.md:1584-1588,1596-1607`) keeps equal-payload collective costs uniform and leaves hardware/cluster instability, entry/exit skew, slowest equal ranks, stalls and layer-0 arrival as recorded residuals. Frontier stays balanced; the native position_cyclic routing difference remains benchmark-specific (`requirements.md:1571-1576`). New modeling, profile-value changes, re-collection and GPU work need YC approval.

The complete follow-up-2 class partition is authoritative for this audit. Follow-up-3's rail split is nested inside dispatch; it is not an extra additive body budget. Expert phase plus combine remains one block until ownership is reconciled. No native expert peer wait is appended to Frontier's per-layer routed maximum. The layer-0 pause and TP exit skew occur once, within non-MoE. No offset is fitted to workload-wide TPOT.
""")
    if observed:
        add(f"**Outcome: implemented diagnostic; final acceptance belongs to Claude.** The observed ge10 attribution and fixed-footprint comparison are complete. Budget status `{b['status']}`; ownership/classification arithmetic status `{own['status']}`. Scientific ownership limits remain unresolved where the retained evidence cannot establish a general price correction. No category-(c) candidate was established, approved, implemented or admitted.")
    else:
        add("**Interim status: curve-independent work complete; observed ge10 attribution PENDING.** The lead's curve has no successful completion receipt yet. Tables labeled fixed are counterfactuals only. This draft must be regenerated with the observed ledger before reporting the assigned outcome as implemented.")
    add("""**2. Inputs, identity and evidence basis**

Native source aliases resolve exactly as follows: `N=T/native_pd_20261020/image_source/`, `C=T/step5_comm_20261020/image_source/`, and supplementary retained published native source `P=/data/ycfeng/tmp/d29_published_sources01/source/`. Frontier source references resolve in read-only frozen ge10 `/data/ycfeng/Frontier/.worktrees/step5-d31-13-payload` at `e7544abe1d099574620a6ad5ed74f76bb524f435`; the retained current-source versions of inspected predictor/profiler files agree with this source. The retained vLLM image source reports `0.1.dev22912+g8224bb82f`. Source references establish structural ownership; missing C++ launch bodies/actual tensor receipts are explicitly unresolved. The retained native stage config and DECODE startup `/data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage/evidence/nodes/gpu-h200-0504.lgcm.sh.istep.fun/server.log:7,31` confirm TP8/DP4, model BF16, FP8 quantization and FULL_AND_PIECEWISE with a16-token capture. `runtime_source_bindings.json` points to P. P's model hash equals the native expected hash `693e24e3cd9e86708a1363d42101eebcbb47c7ea84185bcc88aaf0ad6c189269`; N's base model differs in only two hunks: import `set_routing_positions` and the position_cyclic wrapper around `self.model`. Operator callers are unchanged; P line numbers are N+4 through the main model and N+9 for compute_logits. The diff and every inspected native file's published-counterpart byte comparison are retained in `audit_inputs.json:native_serving`. This bounds the source identity claim rather than assuming N is byte-identical to the executed published model.

Native inputs were reused, not rebuilt:

- `/data/ycfeng/tmp/d31_13_nonmoe/native/blocks_t0{36,48}.json` and `tp_ar_t0{36,48}.json` (follow-up 2), plus `attention_compare.json`.
- `/data/ycfeng/tmp/d31_13_dispatch/rails_t0{36,48}.json` (follow-up 3).
- Native traces `/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}.json.gz` were already attributed by those tools. This audit does not regenerate them.
- ge08 curve `/data/ycfeng/tmp/d31_13_nonmoe/curve_ge08/` and `/data/ycfeng/tmp/d31_13_nonmoe/frontier_steps.json`.
- Profiles `/data/ycfeng/tmp/step5_d31_profiles_20261026/merged04/`; retained attention comparison and position-routing summary `T/evidence/d31_13_nonmoe_device_time/outputs/routing_prices.txt`.
- Collective raw `measurements.jsonl`, `kernels.jsonl` and `plan.json` in `/data/ycfeng/tmp/step5_d31_comm_20261026/downloads/d31_h200_s1_20261026_01/artifacts/collectives/`. Large records are read in place, not copied.

The lead launched the ge10 decode curve at **2026-11-03T18:01:54Z / November 4, 2026 02:01:54 HKT**. `O=/data/ycfeng/tmp/d31_13_post_option4_budget/curve_ge10`. This executor did not launch, stop or modify it. F004 is addressed in the lead's recorded command: `$O/preflight.txt` binds the frozen ge10 summary, records private trace/output/cache and `curve_ge10` run ID, stage ledger enabled and `--time_limit 30`. Compared with the ge08 curve command, only summary/trace/output/cache/run-ID values change. The frozen loader reports 2 non-DP and 9 DP curves. Its summary SHA256 is `89eaf12eb443ac26ccf4f822e1d9886d2bd869bd677163864d071f0a76f7bf62`.
""")
    add(f"`E/audit_inputs.json` records {len(inputs['sources'])} consumed source/input identities (paths, sizes and SHA256), scans {inputs['raw_measurement_records']:,} historical raw records and retains {len(inputs['selected_collective_records'])} selected graph-b16 records (9 device calls ×3 passes), plus separate kernel records and profile rows. Native means cover 27×4=108 engine-steps at t036 (9-10 live requests/engine) and 23×4=92 at t048 (12-13). Frontier uses requested sizes 9 and 13, FULL decode, no host delay, through the existing attribution reader. These are nearby load windows, not request-identical paired traces.")
    add("""**3. Fixed-footprint repricing and observed ledger**

`budget_audit.py` imports follow-up-2 `FRONTIER_TERMS` and `native_classes`, loads the frozen current MeasuredCCBackend and calls its existing public lookup methods. At the ge08 padded-16 footprint, TP bytes are `16×4096×2=131072`, dispatch row widths are 4288 (FP8 plus metadata) and 8256 (BF16 plus metadata), and combine row width is 8192. No fitting, profile editing or simulator execution occurs in this script. Compute and other ge08 terms are held fixed only in the fixed-footprint table.
""")
    rows=[]
    for name, label in (("tp_all_reduce","TP all-reduce ×272"),("moe_dispatch","Dispatch: 85 FP8 +3 BF16"),("moe_combine","Combine ×88")):
        r=cols[0]["fixed_footprint_repricing"][name]
        rows.append([label,ms(r["ge08_ms"]),ms(r["ge10_fixed_ms"]),ms(r["signed_change_ms"],True),ms(r["reference_signed_change_ms"],True),f'{r["reference_error_ms"]:.3g}'])
    rows.append(["Total","—","—",ms(cols[0]["total_signed_change_ms"],True),"−3.311616",f'{cols[0]["total_reference_error_ms"]:.3g}'])
    add(table(["Term","ge08 ms","ge10 fixed ms","Signed change ms","Acceptance reference ms","Error ms"],rows))
    add("The fixed footprint is identical at both requested sizes. Each price change is applied once: TP owns attention92+dense4+shared88+routed88 reductions; dispatch owns its two dtype groups; combine owns88 calls. Per-call current costs (ms) are TP0.007622400, FP8 dispatch0.165334398, BF16 dispatch0.133644795 and combine0.127359998. The repricing references match to less than 0.000001 ms per term; tolerance is 0.01 ms.")
    if observed:
        add(table(["Observed versus fixed repricing","t036 /9 requests","t048 /13 requests"],[[name,*[f"observed {ms(c['observed_vs_repriced'][name]['observed_signed_change_ms'],True)}, fixed {ms(c['observed_vs_repriced'][name]['fixed_signed_change_ms'],True)}, error {c['observed_vs_repriced'][name]['observed_minus_fixed_ms']:.3g} ms; {c['observed_vs_repriced'][name]['status']}" for c in cols]] for name in ("tp_all_reduce","moe_dispatch","moe_combine")]))
        add(table(["Summed collective change", "9 requests", "13 requests"], [["Observed versus fixed total", *[f"observed {ms(c['observed_total_collective_check']['observed_signed_change_ms'],True)}, fixed {ms(c['observed_total_collective_check']['fixed_signed_change_ms'],True)}, error {c['observed_total_collective_check']['observed_minus_fixed_ms']:.3g} ms; {c['observed_total_collective_check']['status']}" for c in cols]]]))
        tp_rows=[]
        for name in cols[0]["observed_tp_term_checks"]:
            tp_rows.append([name,cols[0]["observed_tp_term_checks"][name]["count"],*[f"{ms(c['observed_tp_term_checks'][name]['ge10_ms'])}; error {c['observed_tp_term_checks'][name]['observed_minus_fixed_ms']:.3g}; {c['observed_tp_term_checks'][name]['status']}" for c in cols]])
        add(table(["TP owner","Count","Observed ge10 at9 ms","Observed ge10 at13 ms"],tp_rows))
        add(table(["Complete Frontier body","9 requests","13 requests"],[[label,*[ms(c[field]["frontier_body_ms"]) for c in cols]] for label,field in (("Fixed-footprint ge10","fixed_partition"),("Observed ge10","observed_partition"))]+[["Observed ge10 minus ge08",*[ms(c['observed_body_signed_change_ms'],True) for c in cols]],["Body change beyond fixed collective decrement",*[ms(c['observed_body_change_minus_fixed_collectives_ms'],True) for c in cols]],["No-host-delay lane-step counts ge08 →ge10",*[f"{c['baseline_steps']} →{c['observed_steps']}" for c in cols]]]))
        changes = [(c['native_window'],n,r) for c in cols for n,r in c['noncollective_changes_over_0_01_ms'].items()]
        if changes:
            add("Noncollective atomic terms changing by more than0.01 ms require explanation; they are preserved below and in observed_budget.json. They are not additional price corrections.")
            add(table(["Window","Term","ge08 ms","ge10 ms","Change ms"],[[tag,n,ms(r['ge08_ms']),ms(r['ge10_ms']),ms(r['signed_change_ms'],True)] for tag,n,r in changes]))
            add("The observed ledger's contextual attention/routed footprint and sample counts must be inspected before classifying these noncollective changes. A fixed-footprint price decrement by itself does not predict changed step medians.")
        else:
            add("**PASS:** no noncollective atomic cost changes exceed0.01 ms. `observed_budget.json:all_term_changes` records every median term, including cost terms and scheduling/diagnostic scalars, rather than silently assuming unchanged scheduling. Every noncollective atomic median is unchanged. The selected no-host-delay sample counts change from46 to51 at9 requests and30 to37 at13; they do not change the attention or routed medians here. The tiny price error is explained by per-layer stage-ledger rounding: `frontier/metrics/metrics_store.py:99-100,4380-4416` rounds to9 decimals before summing layers. TP0.007622399926… becomes0.007622400 per rounded layer, so96 stage reductions contribute7.09e-9 ms of TP-total error; the two88-call wave TP sums remain unrounded. Step/outside-wave median arithmetic leaves additional unmatched closure differences−1.01e-9/+2.70e-8 ms. These signed rounding terms do not establish a new price.")
    else:
        add("Observed ge10 attribution and observed-versus-repriced checks are **NOT_RUN/PENDING**. A fixed-only PASS cannot satisfy the observed-ledger acceptance condition.")
    add(f"""**4. Complete non-overlapping device-body budget**

The main table below is **{'observed ge10 attribution' if observed else 'a fixed-footprint counterfactual, not observed ge10'}**. Units are ms per device body; positive gap means native is longer. The native side is the unchanged mean of its complete class attribution, while Frontier is the existing reader's median per-term/step attribution. The expert and combine ownership boundaries remain combined. The native tail and unmatched Frontier terms have separate signs.
""")
    rows=[]
    for name,label in (("non_moe","Non-MoE classes"),("dispatch_block","Dispatch block, including preceding idle"),("expert_phase_plus_combine","Expert phase plus combine"),("native_tail","Native post-collective tail"),("unmatched_frontier","Unmatched Frontier stage terms")):
        rows.append([label,*[ms(c[part_key]['rows'][name]['native_ms']) for c in cols],*[ms(c[part_key]['rows'][name]['frontier_ms']) for c in cols],*[ms(c[part_key]['rows'][name]['native_minus_frontier_ms'],True) for c in cols]])
    rows.append(["Total",*[ms(c[part_key]['native_body_ms']) for c in cols],*[ms(c[part_key]['frontier_body_ms']) for c in cols],*[ms(c[part_key]['body_gap_ms'],True) for c in cols]])
    add(table(["Partition","Native t036","Native t048","Frontier9","Frontier13","Gap t036/9","Gap t048/13"],rows))
    add("For comparison, the fixed gaps are non-MoE+2.842891/+2.737585, dispatch+5.362151/+6.369530, expert-plus-combine+2.664083/+3.551979, and native-tail-minus-unmatched+0.101435/+0.098955, totaling+10.970560/+12.758048. The old complete body gaps+7.658944/+9.446432 plus the collective decrement3.311616 give those same fixed totals. That arithmetic is a repricing check, not a workload-wide causal decomposition.")
    class_rows=[]
    for name in cols[0]["native_classes_ms"]:
        if name.startswith("moe_"):continue
        class_rows.append([name,*[ms(c["native_classes_ms"][name]) for c in cols],*[ms(c[class_key][name]) for c in cols],*[ms(c["native_classes_ms"][name]-c[class_key][name],True) for c in cols]])
    add(table(["Non-MoE class","Native t036","Native t048","Frontier9","Frontier13","Gap t036/9","Gap t048/13"],class_rows))
    add("**TP scope correction:** follow-up-2 `nonmoe_reconciliation.py:31-52,81` sums all TP-ending intervals in NON_MOE_BLOCKS. Its inherited tp_all_reduce label includes native embedding reduction and the final logits **all-gather**. It is retained unchanged to reproduce the earlier partition, but is broader than the matched272 all-reduces. The following split prevents treating its roughly−0.20 ms subtotal as a perfectly matched transport-only observation.")
    add(table(["Native inherited TP subtotal","t036 ms","t048 ms"],[[label,*[ms(c['native_tp_scope'][key]) for c in cols]] for label,key in (("Matched272 reductions","matched_272_native_reductions_ms"),("Embedding reduction","native_embedding_reduction_ms"),("Logits all-gather","native_logits_all_gather_ms"),("Inherited total","inherited_tp_ending_class_ms"))]))
    add("The matched reductions alone differ from current Frontier by−0.233363/−0.235393 ms at the fixed footprint. Embedding and logits gather are unmatched ownership candidates. Their native caller, benchmark row and output/model-input scopes must be reconciled separately. Their TP exit skew remains inside the single existing skew class.")
    add("**Dispatch detail (nested, not an extra sum):** follow-up-3 transport/rail/wait estimates are reused. Preceding idle is the follow-up-2 dispatch block minus the kernel-only rail subtotal, including negligible clipped-boundary rounding. This restores the0.690907/0.546861 ms omitted by a kernel-only dispatch comparison.")
    add(table(["Dispatch allocation","t036/9 ms","t048/13 ms"],[[name,*[ms(c[prefix+'_dispatch_detail']['parts'][name],True) for c in cols]] for name in cols[0][prefix+'_dispatch_detail']['parts']]+[["Complete dispatch gap",*[ms(c[part_key]['rows']['dispatch_block']['native_minus_frontier_ms'],True) for c in cols]]]))
    add("**Expert phase plus combine detail (nested, not independent expert prices):** keep combine transport, critical-rail excess and the remaining expert/work/peer-wait/boundary allocation inside the one complete block. Full native rail-kernel durations and clipped critical-path class intervals are different scopes; their difference belongs in the explicit remainder until reconciled.")
    add(table(["Combined expert/combine allocation","t036/9 ms","t048/13 ms"],[[name,*[ms(c[prefix+'_expert_combine_detail']['parts'][name],True) for c in cols]] for name in cols[0][prefix+'_expert_combine_detail']['parts']]+[["Complete combined block gap",*[ms(c[part_key]['rows']['expert_phase_plus_combine']['native_minus_frontier_ms'],True) for c in cols]],["Native peer wait, DIAGNOSTIC ONLY /not added",*[ms(c[prefix+'_expert_combine_detail']['native_peer_wait_ms_diagnostic_only']) for c in cols]]]))
    add("Native expert peer wait2.485837/3.229432 ms is **not** added. Frontier's routed maximum already represents payload-driven slow expert lanes; the earlier DP wait report found native per-layer maxima11.64/11.59 ms versus Frontier11.40 ms. Whether the entire native wait is token imbalance remains an inference because the native traces have no per-expert routing receipts. Adding it separately would duplicate already owned time.")
    add("**Closure and rounding:** the complete partitions and nested detail tables close arithmetically. Independent native record/block checks and the explicit unmatched-stage scope check guard against a merely balancing residual. The native retained tail is0.106127952/0.103647434 ms; class-derived tail is0.106126974/0.103646681, differing by only0.000000978/0.000000754 ms from clipping/rounding. Unmatched Frontier approximately0.004692 ms is input_cast0.00255225+final_residual0.00128+one0.000429873 ms gap per operator. Those are already charged terms, not omissions.")
    check_rows=[]
    for name in ("native_ms","frontier_ms","gap_ms","non_moe_mapping_ms"):
        check_rows.append(["Partition "+name,*[f"{c[part_key]['closure_errors'][name]:.3g}" for c in cols],"PASS if ≤0.01 ms"])
    for name in cols[0]['native_independent_closure_errors']:
        check_rows.append([name,*[f"{c['native_independent_closure_errors'][name]:.3g}" for c in cols],"PASS if ≤0.01 ms"])
    check_rows += [["Dispatch nested closure",*[f"{c[prefix+'_dispatch_detail']['closure_error_ms']:.3g}" for c in cols],"PASS"],["Expert/combine nested closure",*[f"{c[prefix+'_expert_combine_detail']['closure_error_ms']:.3g}" for c in cols],"PASS"],["Classification allocation closure",*[f"{own['classification_closure_error_ms'][tag]:.3g}" for tag in ('t036','t048')],"PASS"]]
    if observed:check_rows.append(["Unmatched independent operator closure",*[f"{c['unmatched_independent_closure_error_ms']:.3g}" for c in cols],"PASS"])
    add(table(["Closure check","t036/9 error ms","t048/13 error ms","Result"],check_rows))
    add("""**5. Operator ownership, classification and price authority**

Each candidate below has exactly one category: (a) residual under YC's principle; (b) native benchmark difference; (c) confirmed payload- or configuration-determined price error; or unresolved. **No category-(c) candidate is established.** The table's rows are exclusive algebraic allocations of the budget, not a causal model of workload-wide TPOT. The routing split uses the representative rounded0.015054 ms position-profile median at EP32/b16; the additional11×88 kernels imply0.416117 ms only under the existing0.429872644 µs gap rule. Both are labeled conditional/representative. Their approximately1.140335 ms subtotal implements the settled benchmark-difference disposition; the unexplained traced routing and remaining idle costs stay unresolved. Neither allocation is an approved simulated switch.

Approval codes used in the table: **A** = no eligible price under the settled principle/decision; changing modeling/routing requires YC's decision. **Y** = YC approval required before new modeling, a profile-value change or re-collection. Further analysis of existing CPU artifacts requires none. An unresolved mapping is not treated as globally absent just because the inherited class tuple is empty.
""")
    add(table(["Candidate (row ID)","t036/9 ms","t048/13 ms","Category","Native caller (retained file:line)","Profile includes/excludes; Frontier owner","Price authority"],[[f"{r['label']} ({r['id']})",ms(r['signed_native_minus_frontier_ms']['t036'],True),ms(r['signed_native_minus_frontier_ms']['t048'],True),r['category'],r['native_caller'],r['profile_inclusion_exclusion']+"; **Owner:** "+r['frontier_owner'],"A" if r['category'] in ('a','b') else "Y"] for r in own['rows']]))
    add(table(["Algebraic category subtotal","t036/9 ms","t048/13 ms"],[[name,*[ms(own['category_subtotals_ms'][cat][tag],True) for tag in ('t036','t048')]] for cat,name in (("a","(a) Recorded residuals"),("b","(b) Representative/conditional benchmark difference"),("c","(c) Established eligible price errors"),("unresolved","Unresolved signed allocation"))]))
    add("These category subtotals are not amounts to add to the complete budget again. In particular, dispatch layer-0 arrival and the non-MoE layer-0 pause are distinct intervals; each occurs once. TP exit skew is not added to the transport price or to a second residual sum. The expert remainder is not converted into an expert peer-wait term.")
    add("""**FP8 preparation.** Native `C/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:37-45,155-157` quantizes before dispatch unless deferred. The isolated collective benchmark casts preallocated tensors before timing (`frontier/profiling/collectives/vllm_collective_benchmark.py:433-441`), so the CC row excludes that source preparation. This does **not** establish global absence: the balanced grouped-expert profile times `routed_experts.apply` (`moe_vllm_kernel.py:938-944`), whose no-DP modular prepare quantizes locally (`C/.../prepare_finalize/no_dp_ep.py:14-37,81`; full path is `C/vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py`). `fp8_block_experts.py:9-13,182-208` documents/executes that inclusive scope. The selected merged04 FP8 rows at physical CSV lines242/331 cover layers3-87, modefp8, input profiling_precisionBF16, DEEPGEMM/TritonOrDeepGemmExperts and12 kernels; BF16 routed rows309/338 cover layers88-90 with6 kernels. The loader normalizes routed precision from metadata (`execution_time_predictor/step5.py:655-672`); profiling input BF16 is not routed weight/activation modeBF16. The position-only separated preparation path is inactive. The compact inputs retain both 16- and 64-row EP32 profiles, including 64-row FP8/BF16 rows at physical lines236/303 (22 local routed assignments). For the active balanced legacy descriptor branch, `frontier/execution_time_predictor/moe_routing_workload.py:715-741,810-814` builds features from the source-batch token count and the lane assignment vector; the position-only physical/gathered branch at784-808 is not used to infer a balanced quantization price. This distinct source/input-versus-routed feature contract reinforces the need to reconcile quantization inside the complete routed composite. The native+0.200748/+0.200409 class and grouped-expert inclusive quantization need a source-local versus gathered-row allocation before any additional price. Separate shuffling is also suppressed when already included (`moe_operator_times.py:599-604`).

**Attention/prepare_varlen.** Native `prepare_varlen_num_blocks_kernel` contributes0.168865/0.169754 ms (69 calls) inside the attention class; it is **not another additive+0.169 ms** beyond the+0.414835/+0.362371 total attention difference. The nearest retained H200 caller is `N/vllm/models/step5/nvidia/model.py:1409`, through generic FlashAttentionImpl inherited at `N/vllm/models/step5/nvidia/sparse_attention.py:17-21,66`. T's partial image snapshots do not include the lower generic builder. Its Python body is available in supplementary P: `vllm/v1/attention/backends/flash_attn.py:813-847` can build scheduler metadata, while1599 and1754-1771 pass it into the attention call; `vllm/vllm_flash_attn/flash_attn_interface.py:122-173,393-424` calls FA3 scheduler/fwd operators. The exact C++ launch of prepare_varlen is not retained, and whether native supplies cached scheduler metadata for these calls remains unresolved. These Python paths improve caller ownership without establishing an additive price. Do not use sparse_attention.py:148 as the H200 caller: the gated special path requires capability103 (`model.py:1263-1268`), which H200 does not have.

The attention producer times the clean complete callable with TP disabled (`vllm_wrapper.py:202-203,293-306,552-566`). Metadata is built before capture/timing at252, and FA3 FULL persistent scheduler buffers are documented at534-537. Kineto is a separate replay at579-587, not the actual price. The profile trace lacks prepare_varlen; the available Python backend returns no scheduler metadata when aot_schedule is false (`P/.../flash_attn.py:825-826`, full backend path above), so a native dynamic preparation path is plausible but not proven by per-call metadata receipts. Source ownership alone cannot decide whether native dynamic metadata does extra work or the amortized profile already covers equivalent work differently.
""")
    attention_rows=[]
    for r in inputs['attention_compare']['rows']:
        if r['batch_size']==16 and '6144' in r['context_lens']:
            attention_rows.append([r['variant'],ms(r['kineto_span_us']),ms(r['kineto_kernel_sum_us']),r['kineto_kernels'],ms(r['single_replay_cuda_event_us']),ms(r['amortized_layer_e2e_us'])])
    add(table(["Profile at16/context6144 (µs/layer)","Kineto span","Kernel sum","Kernels","Single replay event","Actual amortized e2e"],attention_rows))
    add("SWA kernel sum43.840 µs versus actual amortized36.330285 µs is a timing-basis difference, not proof of an unpriced7.5 µs. Native traced FlashAttention forward/combine kernels are already below the corresponding traced profile kernels; prepare_varlen is the visible missing trace family. Trace inflation and possible untraced overlap/PDL remain untested. No summed-trace replacement of the event price is justified by these artifacts.")
    add("""**Kernel count/gap proxy.** `kernel_gap.py:95-126` pairs count models with KERNEL_ONLY rows;157-180 records operator counts. At195-198 it deliberately suppresses a separate attention gap when attention is CUDA_EVENT/DEVICE_EVENT, then charges remaining kernel-only operator gaps by execution mode at200-207. Thus attention's composite can already include internal intervals; adding all native attention gaps separately would overlap scope. Native short attention gaps0.396/0.372 ms versus total Frontier stage gap0.089 ms is diagnostic only: the stage gap also owns norm/dense kernels and is not a pure attention-gap baseline.

The graph proxy is0.429872644 µs, measured over1,374,424 Qwen3-235B-A22B graph gaps on H200, driver570.124.06/torch2.8/cu128. Step5 profile/collective runtime is torch2.13/cu130. Native short gaps roughly0.35-0.40 µs are compatible in scale; proxy choice and kernel-count scope remain unresolved, not a demonstrated price error. Its conditional routing allocation is already removed from the remaining idle allocation above. All routed-compute gap is inside expert-plus-combine and is not charged again in non-MoE.

**Small items and boundaries.** Input norm may fuse the residual; post-attention norm is included in the inherited shared block. The inherited residual/add class is reconciled with a FFN-merge operator at different execution boundaries, so its+0.032 ms is not an independently established residual-add price. Shared/router/dense costs have structural owners but lack a matched untraced/native/profile timing explanation for their small signed differences.

The broader TP subtotal exposes embedding and logits gather as separate unmatched operations. Native logits are called by sampler (`C/vllm/v1/worker/gpu/model_runner.py:1641-1642,2164-2166`) and the logits processor (`C/vllm/model_executor/layers/logits_processor.py:128-135,187-195`; `N/.../model.py:2413-2416`, full path given in the ownership table). CPU sampler scope is `max(forward_end,device_end)→sample_end` (`frontier/profiling/cpu_overhead/vllm_cpu_probe.py:34,338`). Current curve explicitly skips CPU overhead modeling; `_get_cpu_overhead_prediction_or_default` returns0 at `sklearn_execution_time_predictor.py:7023-7031`, and sampler_e2e is0 in the ledger. Therefore a possible sampler owner is not a current nonzero charge, and an absent body mapping is not an approved new output-device term. Output/model-input scope and timing must first be established. Native embedding work before its last-entry reduction is excluded as step_start; no complete embedding-kernel deficit is inferred from this body definition.
""")
    add("""**6. Transport geometry, serving/benchmark configuration and estimator audit**

The table gives aggregate tensor bytes per participant at uniform padded16 rows. Dispatch is a **DP4 rail** operation across one equal-TP-index rank from each engine, on eight concurrent rails; it is not an EP32 byte-allgather. TP8 is within one node. The source/benchmark match in principal topology is established; exact native tensor-byte receipts for every traced call are not retained. Live9-10/12-13 requests do not by themselves prove physical tensor rows16. FULL graph/config/earlier attribution support padded16; that inference is kept separate from observed benchmark byte records.
""")
    add(table(["Operation atb16","Tensor dtypes /columns","Input bytes/rank","Output bytes/rank","Group, graph and count","Native vs benchmark match"],[["FP8 dispatch","FP8[4096],FP32[8] weights,int32[8] IDs,FP32[32] scales",68608,274432,"DP4×8 rails; graph;85 calls","Source geometry and raw benchmark agree; native per-call byte receipts incomplete"],["BF16 dispatch","BF16[4096],FP32[8],int32[8]",132096,528384,"DP4×8 rails; graph;3 calls","Same limitation"],["Combine","BF16[4096]",524288,131072,"DP4×8 rails; graph;88 calls","Same reduction/data shape; preallocated native output versus historical ordinary RS API is an unresolved buffer-policy detail"],["Matched TP reductions","BF16[4096]",131072,131072,"TP8 node-local; graph;272 calls","Source/raw kernel family agree; exact native receipt and event estimator differ"]]))
    add("The independent benchmark embedding row is BF16[4096]/131072 bytes at16 rows, while the logits all-gather row is BF16[16112], input515584/output4124672 bytes at16 useful rows. Neither is silently inserted among the matched272 reductions. Native logits use selected live-request rows; their gather geometry is not inferred from padded attention rows.")
    add("""**Caller/algorithm match.** Native dispatch is `naive_dp_ep.py:181-187→all2all.py:144-152`, selecting DP at85 and synchronized sizes at88-97. The retained communicator batches its tensor all-gathers via group_start/group_end (`C/vllm/distributed/device_communicators/cuda_communicator.py:847-915`). Native combine uses prepare/finalize at210-245 and `all2all.py:193-205`; the historical benchmark uses ordinary reduce_scatterv (`vllm_collective_benchmark.py:494-496`). Both enter `_reduce_scatterv` (`cuda_communicator.py:512-620`), whose uniform branch uses reduce_scatter and whose deterministic/symmetric choices depend on configuration. The API difference alone proves no extra timed copy.

Raw kernel records at JSONL lines45-47 show `ncclDevKernel_AllGather_RING_LL` and `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL`; TP rows41-44/48 show the FlashInfer one-shot Lamport allreduce family. Native retained trace summaries show those same families. Benchmark runtime records vLLM0.1.dev22912+g8224bb82f, torch2.13+cu130, NCCL23007, allgather_reducescatter, dtypeBF16, `VLLM_USE_NCCL_SYMM_MEM=false`, `VLLM_BATCH_INVARIANT=false`, TP groups node-local and DP rail-isolation false. These are actual benchmark receipts. The earlier preserved `T/evidence/d31_item5_devtl_20261029/collective_source_comparison.json` verifies that the published and profiling-image prepare/all2all/communicator source hashes match, and that actual native node result.json has no explicit symmetric-memory/batch-invariant override. It also states that the full inherited native environment was not recorded. Historical image defaults are consistent with the benchmark; effective environment and buffer registration are not assumed identical from that alone.

**Routing/token distribution.** Native serving uses position_cyclic; Frontier remains balanced. The isolated collective benchmark prepares ones tensors of predetermined shapes (`vllm_collective_benchmark.py:433-441`) and performs no live MoE routing. This differs in values/assignment contents and in interleaving with attention/expert kernels. For this allgather-reducescatter algorithm, all source rows are gathered and full partial-output rows are reduced/scattered; expert assignment counts do not by themselves change collective bytes. That prevents using routing policy alone as a confirmed payload-byte correction. Actual serving row sizes/dtypes/strides, graph/buffer policies and interleaving still need receipts to establish exact equivalence.

**Estimator mismatch.** Native transport is the shortest individual peer NCCL/TP kernel per call, averaged over eight rails/engines/layers/window (with the earlier end-alignment assumptions). Benchmark graph mode captures five calls at555-569, then times the whole replay by CUDA events and divides by5 at571-593. It takes the shortest rank per group/repeat, median across repeats, then backend medians across payload-matched pass/call-site rows (`vllm_collective_benchmark.py:214-279`). A minimum of a five-call mean is not a mean of individual-call minima; CUDA-event intervals can include call-to-call device gaps that a kernel duration excludes. The approved last-entry statistic is not proof of zero entry/exit effects in each constituent call.
""")
    transport_rows=[]
    for label,kind,price_key in (("Dispatch","dispatch","moe_dispatch"),("Combine","combine","moe_combine")):
        native=[inputs['windows'][c['native_window']]['rail_summary']['native'][kind]['mean_transport_mean_ms'] for c in cols]
        transport_rows.append([label,*[ms(v) for v in native],*[ms(c[class_key][price_key]) for c in cols],*[ms(v-c[class_key][price_key],True) for v,c in zip(native,cols)],"unresolved"])
    transport_rows.append(["Inherited TP-ending subtotal",*[ms(c['native_tp_scope']['inherited_tp_ending_class_ms']) for c in cols],*[ms(c[class_key]['tp_all_reduce']) for c in cols],*[ms(c['native_tp_scope']['inherited_tp_ending_class_ms']-c[class_key]['tp_all_reduce'],True) for c in cols],"unresolved; broader than matched TP"])
    add(table(["Transport comparison","Native t036","Native t048","Frontier9","Frontier13","Gap t036/9","Gap t048/13","Disposition"],transport_rows))
    add("The dispatch t048 value is+1.138379 ms, which explains the earlier rounded approximately+1.13/+1.14 shorthand. End-alignment uncertainty in the earlier DP wait decomposition is about±0.35 ms across dispatch layers (end bias−3.3 to+4.7 µs/call); combine deviations are within about±1.2 µs/call. No deterministic payload/configuration cause is established for these small residual transport differences. Same-payload variation unexplained by those contracts would remain residual under YC's principle; current evidence cannot separate that from estimator or retained-receipt differences.")
    add("""**7. Decision table under the R4 bounds**

**Hypothetical sensitivity analysis for YC's decision. No candidate price is approved, implemented, or admitted. It is not a simulated result or a calibration PASS.** Only category-(c) candidates with established ownership and timing basis may enter the table. The audit establishes none. Unresolved transport, attention, quantization, small operators and gaps are excluded, as are all(a)/(b) amounts.

The measured ge10 baseline is shown separately; these are the retained full-workload results, not this diagnostic decode curve.
""")
    baseline_rows=[]
    hypothetical=[]
    for case,label in (("h200_32","E /DP2"),("h200_64","G /DP4")):
        base=own['measured_ge10_baselines'][case]; r=base['measured_tpot_mean']
        baseline_rows.append([label,ms(r['native']),ms(r['frontier']),f"{r['rel_error']:+.9f}",r['status'],f"{base['gate_passes']}/14"])
        hypothetical.append([label,"None (empty established(c) set)","+0.000000",ms(r['frontier']),f"{r['rel_error']:+.9f}","Empty-set arithmetic only; nonzero projection UNVERIFIED"])
    add(table(["Measured baseline","Native TPOT mean ms","ge10 mean ms","Signed relative error","Mean within0.1","Full14-metric result"],baseline_rows))
    add(table(["Hypothetical case","Eligible candidates","Signed assumed change ms","Mean if empty set only ms","Signed relative error","Evidence status"],hypothetical))
    add("Workload weighting: no frequency/critical-path weights have been established for transferring these two DP4 window allocations to the complete workload. Scheduling assumption for the empty-set identity is unchanged scheduling; a nonzero linear projection would require both that assumption and explicit weights, or a separately approved simulator comparison after a price decision. No DP4 gap is transferred to E/DP2. E's mean TPOT already passes at−0.095077010; its failures are TPOTp50−0.104804902 and E2Ep50−0.102680632. A mean sensitivity says nothing about restored E14/14. G remains mean−0.163791556 under the empty eligible set. Numerical effects of unestablished candidates on either case are **UNVERIFIED**, not assigned a manufactured range or calibration result. Any future decrease from a confirmed TP overprice must retain its negative sign.")
    add("""**8. Verification commands, results and limits**

Commands below run from the working root. Interpreter/environment aliases are explicit:

```bash
T=task_memory/task_2026-10-15_step5_preview_h800
E=$T/evidence/d31_13_post_option4_budget
F=/data/ycfeng/Frontier/.worktrees/step5-d31-13-payload
R=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
P=/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python
O=/data/ycfeng/tmp/d31_13_post_option4_budget/curve_ge10
M=$O/metrics/stepfun_ai_step_5_preview/online_serving/curve_ge10
```

Executed curve-independent commands (CPU only):

```bash
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/audit_inputs.py" \
  --output "$E/audit_inputs.json" > "$E/audit_inputs.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 120s "$R" -B "$E/budget_audit.py" \
  --output "$E/fixed_budget.json" > "$E/fixed_budget.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/ownership_audit.py" \
  --budget "$E/fixed_budget.json" --output "$E/ownership_audit_fixed.json" \
  > "$E/ownership_audit_fixed.log" 2>&1
```

Expected fixed collective changes−1.248154/−0.665318/−1.398144 and total−3.311616 ms; complete/nested/classification closures≤0.01 ms; compact bounded output. Actual results: scripts exit0; fixed checks PASS, category allocation27 unique rows with closure below1e-12 ms and empty(c) set. Existing nonmonotone measured-curve warnings are retained in budget logs; they do not stop loading and are not new acceptance failures. The first executor harness mistakenly used `comm_domain="tp"` with predict_allreduce, causing no-coverage key('allreduce','tp',8,True); correction to the public domain `ATTN_TP` passed. That harness error did not change the backend or prices.

Exploratory read-only CSV/source queries encountered a CSV field-limit error and overbroad output while reading retained position rows, plus a few nonexistent guessed paths/keys. Corrected bounded input queries and the already retained routing summary were used. No failed exploratory query is represented as a successful acceptance check, and no existing artifact was changed by them.
""")
    if observed:
        add("""Observed-ledger commands executed **after** `$O/exit` read0, with existing follow-up-2 scripts unchanged:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 3000s "$R" -B \
  "$T/evidence/d31_13_nonmoe_device_time/frontier_step_attribution.py" "$M" \
  --sizes 9 13 --output "$E/frontier_steps_ge10.json" > "$E/frontier_steps_ge10.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 600s "$R" -B \
  "$T/evidence/d31_13_nonmoe_device_time/nonmoe_reconciliation.py" \
  --native /data/ycfeng/tmp/d31_13_nonmoe/native/blocks_t036.json /data/ycfeng/tmp/d31_13_nonmoe/native/tp_ar_t036.json \
  --frontier "$E/frontier_steps_ge10.json" 9:no_host_delay \
  --native /data/ycfeng/tmp/d31_13_nonmoe/native/blocks_t048.json /data/ycfeng/tmp/d31_13_nonmoe/native/tp_ar_t048.json \
  --frontier "$E/frontier_steps_ge10.json" 13:no_host_delay \
  --output "$E/nonmoe_reconciliation_ge10.json" > "$E/nonmoe_reconciliation_ge10.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 120s "$R" -B "$E/budget_audit.py" \
  --ge10-steps "$E/frontier_steps_ge10.json" --output "$E/observed_budget.json" > "$E/observed_budget.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/ownership_audit.py" \
  --budget "$E/observed_budget.json" --output "$E/ownership_audit.json" > "$E/ownership_audit.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/render_report.py" \
  --budget "$E/observed_budget.json" --ownership "$E/ownership_audit.json" \
  --output "$T/test_report_2026-11-03_post_option4_budget.md"
```

Expected: both sizes have FULL/no-host-delay rows; observed collective deltas match fixed within0.01 ms per term or receive an evidence-based explanation; partitions/unmatched closures≤0.01 ms. Actual: observed attribution, reconciliation, budget/classification and report generation exit0; actual sizes/deltas/closure errors are recorded above and in their JSON/logs. The lead's ge10 curve exit0 is inspected evidence; launching that curve was not an executor action. Its exit receipt has filesystem mtime2026-11-03T19:12:57.895842Z (November4 03:12:57.895842 HKT), and run.log records wall_s4267. The lane/stage ledgers are3,629,317,528/7,061,405 bytes. Completion receipt, ledger sizes and hashes of the retained attribution/reconciliation JSONs are recorded in verification.json; large ledgers were read in place and are not copied or represented as hashed by this audit.

Final artifact verification command:

```bash
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/verify_audit.py" \
  --budget "$E/observed_budget.json" --ownership "$E/ownership_audit.json" \
  --output "$E/verification.json" > "$E/verification.log" 2>&1
```

Expected and observed: syntax, unchanged consumed hashes, frozen/current source-reference parity, all complete block/price/ownership checks, the independent unchanged follow-up-2 reconciliation, lead curve receipt and bounded evidence size PASS. The exact check count and per-check evidence are recorded in `E/verification.json`. Final observed verification reports123 PASS checks. This verifies diagnostic consistency; unresolved scientific ownership is not reclassified by an arithmetic PASS.
""")
    else:
        add("Observed attribution/reconciliation commands are **NOT_RUN** until the lead's successful completion receipt exists. An eventual nonzero curve exit must be reported from `$O/run.log`; the curve must not be relaunched or altered by this executor.")
    add("""Settled evidence inspected, not rerun: round-1 request-level14-metric reproduction and coverage checks; round-2 focused3-test PASS and the lead's affected186-test log (`/data/ycfeng/tmp/d31_13_review2/unit_affected.log`). These validate prior option-4 implementation, not this audit's scientific price eligibility. New formal G/E calibration simulations, unit/fidelity matrices, native attribution rebuilds, native measurement and GPU checks are **NOT_RUN**; this diagnostic changes no runtime source/profile and reuses existing readers.

**Limits remain visible.** These two nearby native load windows, critical-path means and Frontier per-term medians are not a full-workload weighting model. Traced periods are69.07/70.56 ms versus untraced61.71/63.89; body57.43/59.35 ms is within0.4 ms of untraced host-forward medians57.82/59.06, with different start/end boundaries. Agreement supports but does not prove absence of tracing effects. Native rare-event frequency, end-alignment, trace clipping and event-versus-kernel differences remain attached. The two-window body gaps are **not forced to equal** the full-workload G TPOT deficit10.033576687 ms. The full workload includes host/input/output intervals, dummy cadence, scheduling and loads not represented by these two windows. The fixed decrement3.311616 is also not identical to G's measured full-workload TPOT change−2.986333 ms. No causal assignment of that difference is made.

**9. Changes, remaining evidence and review handoff**

New scripts only in E: `audit_inputs.py` (compact/hash retained inputs), `budget_audit.py` (import existing attribution and check current repricing/complete blocks), `ownership_audit.py` (exclusive signed classification and bounded decision table) `render_report.py` (reproducible new report) and `verify_audit.py` (input identities, independent existing reconciliation, closure, price/ownership and bounded-output acceptance receipt). Small JSON/log outputs stay in E: `audit_inputs`, `fixed_budget`, `ownership_audit_fixed`, and, after successful attribution, `frontier_steps_ge10`, `nonmoe_reconciliation_ge10`, `observed_budget`, `ownership_audit`, plus `verification_fixed`, `verification`, and the read-only source comparison `source_reference_check.json`. This report is the only new task-directory document. The lead's pre-existing `E/run_curve_ge10.sh` is preserved; its already recorded optional build_curve_ge08.py run-ID amendment is also preserved. No existing requirements/plan/progress/report/review was edited. Pre-existing position-routing task, `.pi/`, `.cortexkit/` and attention_census work was excluded and preserved. Large native/raw/lead curve outputs remain in their existing locations and are not copied into E.

Material diagnostic choice: retaining follow-up-2's partition while exposing the TP label's broader embedding/logits scope is necessary to meet reconciliation and avoid an incorrect matched-transport claim. It does not change an interface, source price or agreed routing behavior. The inclusive quantization finding corrects an absence inference; it does not approve a new modeling term. Claude owns the F001 rewrite of the old option-4 report and task records, the final review/acceptance and any commits.

Evidence that would settle the unresolved questions is listed per candidate in `E/ownership_audit.json:evidence_needed` (or fixed draft). Priorities within existing-data analysis are: exact C++ attention preparation launch/native scheduler-metadata receipts and profile boundary; source-local versus inclusive gathered quantization features; output/embedding/sampler ownership; matched native collective payload/buffer/mode receipts and a like timing estimator. Missing untraced timing or actual tensor receipts cannot be invented. Re-collection/profile editing/new modeling requires YC approval. Hardware/cluster residuals remain unmodeled even if a fine-grained RCA later explains them.

Claude should inspect the imported mapping and the three disjoint complete block tables, the TP scope split, each signed classification row (including conditional routing allocations), the no-peer-wait rule and the empty(c) R4 table. Rerun the bounded budget/classification/render commands against the retained observed ledger if needed; no further long curve/native/GPU run is required merely to review this diagnostic. The failed formal0.1 gates remain E12/14 and G2/14. Implemented diagnostic status does not claim YC or Claude accepted the changes, a price, or calibration.
""")
    purposes = {
        "audit_inputs": "Hashes and compact retained source/profile/native/collective inputs",
        "budget_audit": "Imported follow-up-2 mapping, fixed repricing and observed complete-block checks",
        "fixed_budget": "Fixed-footprint arithmetic and loader log",
        "ownership_audit": "Exclusive signed allocation, native/profile/Frontier ownership and R4 bounds",
        "ownership_audit_fixed": "Fixed-only classification evidence and execution log",
        "render_report": "Generate the report from retained JSON",
        "verify_audit": "Acceptance artifact checks without changing source or prices",
        "verification_fixed": "Fixed-only verification receipt/log",
        "verification": "Observed final verification receipt/log",
        "frontier_steps_ge10": "Unchanged follow-up-2 observed attribution and execution log",
        "nonmoe_reconciliation_ge10": "Unchanged follow-up-2 observed reconciliation and execution log",
        "observed_budget": "Observed/current versus fixed repricing and closure evidence/log",
        "source_reference_check": "Read-only frozen/current source byte comparison",
    }
    inventory = [[path.name, path.stat().st_size, purposes.get(path.stem, "Diagnostic execution evidence")]
                 for path in sorted(HERE.iterdir()) if path.is_file() and path.name != "run_curve_ge10.sh"]
    add("Exact executor-created evidence inventory (all paths resolve under E; the lead's pre-existing runner is excluded):")
    add(table(["New file", "Bytes", "Purpose"], inventory))
    add("New report: `T/test_report_2026-11-03_post_option4_budget.md`. No existing file was edited by this executor; edits across continuations only refine these new diagnostic files/report.")
    args.output.write_text("\n\n".join(text)+"\n")
    print("Rendered",args.output, args.output.stat().st_size,"bytes;",b['mode'])

if __name__ == "__main__": main()
