**Modification History**

| Date | Change |
| --- | --- |
| 2026-11-04 HKT (2026-11-03 UTC) | Created the CPU-only post-option-4 device-body budget, fixed-footprint repricing check, retained-source operator/transport ownership audit and bounded hypothetical decision table. Native attribution inputs and current prices were reused unchanged. |

**1. Assignment, controlling decisions and outcome**

Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`, caller-identified `feat/step5-preview` HEAD `afbe6d13`. `T` denotes `task_memory/task_2026-10-15_step5_preview_h800/`; `E=T/evidence/d31_13_post_option4_budget/`. The allowed writes are new diagnostic scripts/small outputs in E and this new report, `T/test_report_2026-11-03_post_option4_budget.md`. Private runtime scratch is allowed. Existing task records/reports, source, profiles, frozen worktrees and the lead's running curve are preserved.

Both review reports were read completely: round 1 `T/codex-review-5e55d340-ea84-46b7-b835-7cfcd3b1abfd/review.md` (F001-F003 and section 5), and round 2 `T/codex-review-8e619d45-d008-4b90-af25-c580d2128375/review.md` (F004, R4 section-2 bounds), together with `T/codex_review_request_ge10_round2.md`, applicable `AGENTS.md` and current requirements/plan/progress. No additional applicable CLAUDE/nested instructions were found. R3 supersedes round 1's repeated settled checks: the 14-metric comparison, eager coverage and payload-row tests are cited, not rerun.

The objective is to replace F001's mixed-boundary explanation with one consistent current-price budget for native G windows t036/t048 versus Frontier 9/13 requests, then identify ownership and evidence needed for any price decision. It is not a timing change or calibration acceptance. YC's principle (`T/requirements.md:1584-1588,1596-1607`) keeps equal-payload collective costs uniform and leaves hardware/cluster instability, entry/exit skew, slowest equal ranks, stalls and layer-0 arrival as recorded residuals. Frontier stays balanced; the native position_cyclic routing difference remains benchmark-specific (`requirements.md:1571-1576`). New modeling, profile-value changes, re-collection and GPU work need YC approval.

The complete follow-up-2 class partition is authoritative for this audit. Follow-up-3's rail split is nested inside dispatch; it is not an extra additive body budget. Expert phase plus combine remains one block until ownership is reconciled. No native expert peer wait is appended to Frontier's per-layer routed maximum. The layer-0 pause and TP exit skew occur once, within non-MoE. No offset is fitted to workload-wide TPOT.

**Outcome: implemented diagnostic; final acceptance belongs to Claude.** The observed ge10 attribution and fixed-footprint comparison are complete. Budget status `PASS`; ownership/classification arithmetic status `PASS`. Scientific ownership limits remain unresolved where the retained evidence cannot establish a general price correction. No category-(c) candidate was established, approved, implemented or admitted.

**2. Inputs, identity and evidence basis**

Native source aliases resolve exactly as follows: `N=T/native_pd_20261020/image_source/`, `C=T/step5_comm_20261020/image_source/`, and supplementary retained published native source `P=/data/ycfeng/tmp/d29_published_sources01/source/`. Frontier source references resolve in read-only frozen ge10 `/data/ycfeng/Frontier/.worktrees/step5-d31-13-payload` at `e7544abe1d099574620a6ad5ed74f76bb524f435`; the retained current-source versions of inspected predictor/profiler files agree with this source. The retained vLLM image source reports `0.1.dev22912+g8224bb82f`. Source references establish structural ownership; missing C++ launch bodies/actual tensor receipts are explicitly unresolved. The retained native stage config and DECODE startup `/data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage/evidence/nodes/gpu-h200-0504.lgcm.sh.istep.fun/server.log:7,31` confirm TP8/DP4, model BF16, FP8 quantization and FULL_AND_PIECEWISE with a16-token capture. `runtime_source_bindings.json` points to P. P's model hash equals the native expected hash `693e24e3cd9e86708a1363d42101eebcbb47c7ea84185bcc88aaf0ad6c189269`; N's base model differs in only two hunks: import `set_routing_positions` and the position_cyclic wrapper around `self.model`. Operator callers are unchanged; P line numbers are N+4 through the main model and N+9 for compute_logits. The diff and every inspected native file's published-counterpart byte comparison are retained in `audit_inputs.json:native_serving`. This bounds the source identity claim rather than assuming N is byte-identical to the executed published model.

Native inputs were reused, not rebuilt:

- `/data/ycfeng/tmp/d31_13_nonmoe/native/blocks_t0{36,48}.json` and `tp_ar_t0{36,48}.json` (follow-up 2), plus `attention_compare.json`.
- `/data/ycfeng/tmp/d31_13_dispatch/rails_t0{36,48}.json` (follow-up 3).
- Native traces `/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}.json.gz` were already attributed by those tools. This audit does not regenerate them.
- ge08 curve `/data/ycfeng/tmp/d31_13_nonmoe/curve_ge08/` and `/data/ycfeng/tmp/d31_13_nonmoe/frontier_steps.json`.
- Profiles `/data/ycfeng/tmp/step5_d31_profiles_20261026/merged04/`; retained attention comparison and position-routing summary `T/evidence/d31_13_nonmoe_device_time/outputs/routing_prices.txt`.
- Collective raw `measurements.jsonl`, `kernels.jsonl` and `plan.json` in `/data/ycfeng/tmp/step5_d31_comm_20261026/downloads/d31_h200_s1_20261026_01/artifacts/collectives/`. Large records are read in place, not copied.

The lead launched the ge10 decode curve at **2026-11-03T18:01:54Z / November 4, 2026 02:01:54 HKT**. `O=/data/ycfeng/tmp/d31_13_post_option4_budget/curve_ge10`. This executor did not launch, stop or modify it. F004 is addressed in the lead's recorded command: `$O/preflight.txt` binds the frozen ge10 summary, records private trace/output/cache and `curve_ge10` run ID, stage ledger enabled and `--time_limit 30`. Compared with the ge08 curve command, only summary/trace/output/cache/run-ID values change. The frozen loader reports 2 non-DP and 9 DP curves. Its summary SHA256 is `89eaf12eb443ac26ccf4f822e1d9886d2bd869bd677163864d071f0a76f7bf62`.

`E/audit_inputs.json` records 72 consumed source/input identities (paths, sizes and SHA256), scans 1,620 historical raw records and retains 27 selected graph-b16 records (9 device calls ×3 passes), plus separate kernel records and profile rows. Native means cover 27×4=108 engine-steps at t036 (9-10 live requests/engine) and 23×4=92 at t048 (12-13). Frontier uses requested sizes 9 and 13, FULL decode, no host delay, through the existing attribution reader. These are nearby load windows, not request-identical paired traces.

**3. Fixed-footprint repricing and observed ledger**

`budget_audit.py` imports follow-up-2 `FRONTIER_TERMS` and `native_classes`, loads the frozen current MeasuredCCBackend and calls its existing public lookup methods. At the ge08 padded-16 footprint, TP bytes are `16×4096×2=131072`, dispatch row widths are 4288 (FP8 plus metadata) and 8256 (BF16 plus metadata), and combine row width is 8192. No fitting, profile editing or simulator execution occurs in this script. Compute and other ge08 terms are held fixed only in the fixed-footprint table.

| Term | ge08 ms | ge10 fixed ms | Signed change ms | Acceptance reference ms | Error ms |
| --- | --- | --- | --- | --- | --- |
| TP all-reduce ×272 | 3.321446 | 2.073293 | -1.248154 | -1.248154 | 3.74e-07 |
| Dispatch: 85 FP8 +3 BF16 | 15.119677 | 14.454358 | -0.665318 | -0.665318 | -4.18e-07 |
| Combine ×88 | 12.605824 | 11.207680 | -1.398144 | -1.398144 | 4.1e-08 |
| Total | — | — | -3.311616 | −3.311616 | -3.03e-09 |

The fixed footprint is identical at both requested sizes. Each price change is applied once: TP owns attention92+dense4+shared88+routed88 reductions; dispatch owns its two dtype groups; combine owns88 calls. Per-call current costs (ms) are TP0.007622400, FP8 dispatch0.165334398, BF16 dispatch0.133644795 and combine0.127359998. The repricing references match to less than 0.000001 ms per term; tolerance is 0.01 ms.

| Observed versus fixed repricing | t036 /9 requests | t048 /13 requests |
| --- | --- | --- |
| tp_all_reduce | observed -1.248154, fixed -1.248154, error 7.09e-09 ms; PASS | observed -1.248154, fixed -1.248154, error 7.09e-09 ms; PASS |
| moe_dispatch | observed -0.665318, fixed -0.665318, error 1.78e-14 ms; PASS | observed -0.665318, fixed -0.665318, error 1.78e-14 ms; PASS |
| moe_combine | observed -1.398144, fixed -1.398144, error -1.24e-14 ms; PASS | observed -1.398144, fixed -1.398144, error -1.24e-14 ms; PASS |

| Summed collective change | 9 requests | 13 requests |
| --- | --- | --- |
| Observed versus fixed total | observed -3.311616, fixed -3.311616, error 7.09e-09 ms; PASS | observed -3.311616, fixed -3.311616, error 7.09e-09 ms; PASS |

| TP owner | Count | Observed ge10 at9 ms | Observed ge10 at13 ms |
| --- | --- | --- | --- |
| stage:attention_all_reduce_time | 92 | 0.701261; error 6.79e-09; PASS | 0.701261; error 6.79e-09; PASS |
| stage:mlp_all_reduce_time | 4 | 0.030490; error 2.95e-10; PASS | 0.030490; error 2.95e-10; PASS |
| pre_dispatch:share_expert_tensor_parallel_allreduce | 88 | 0.670771; error 1.11e-15; PASS | 0.670771; error 1.11e-15; PASS |
| post_combine:moe_tensor_parallel_allreduce | 88 | 0.670771; error 1.11e-15; PASS | 0.670771; error 1.11e-15; PASS |

| Complete Frontier body | 9 requests | 13 requests |
| --- | --- | --- |
| Fixed-footprint ge10 | 46.461679 | 46.587183 |
| Observed ge10 | 46.461679 | 46.587183 |
| Observed ge10 minus ge08 | -3.311616 | -3.311616 |
| Body change beyond fixed collective decrement | -0.000000 | -0.000000 |
| No-host-delay lane-step counts ge08 →ge10 | 46 →51 | 30 →37 |

**PASS:** no noncollective atomic cost changes exceed0.01 ms. `observed_budget.json:all_term_changes` records every median term, including cost terms and scheduling/diagnostic scalars, rather than silently assuming unchanged scheduling. Every noncollective atomic median is unchanged. The selected no-host-delay sample counts change from46 to51 at9 requests and30 to37 at13; they do not change the attention or routed medians here. The tiny price error is explained by per-layer stage-ledger rounding: `frontier/metrics/metrics_store.py:99-100,4380-4416` rounds to9 decimals before summing layers. TP0.007622399926… becomes0.007622400 per rounded layer, so96 stage reductions contribute7.09e-9 ms of TP-total error; the two88-call wave TP sums remain unrounded. Step/outside-wave median arithmetic leaves additional unmatched closure differences−1.01e-9/+2.70e-8 ms. These signed rounding terms do not establish a new price.

**4. Complete non-overlapping device-body budget**

The main table below is **observed ge10 attribution**. Units are ms per device body; positive gap means native is longer. The native side is the unchanged mean of its complete class attribution, while Frontier is the existing reader's median per-term/step attribution. The expert and combine ownership boundaries remain combined. The native tail and unmatched Frontier terms have separate signs.

| Partition | Native t036 | Native t048 | Frontier9 | Frontier13 | Gap t036/9 | Gap t048/13 |
| --- | --- | --- | --- | --- | --- | --- |
| Non-MoE classes | 12.234636 | 12.254833 | 9.391745 | 9.517248 | +2.842891 | +2.737585 |
| Dispatch block, including preceding idle | 19.816509 | 20.823888 | 14.454358 | 14.454358 | +5.362151 | +6.369530 |
| Expert phase plus combine | 25.274967 | 26.162864 | 22.610885 | 22.610885 | +2.664083 | +3.551979 |
| Native post-collective tail | 0.106127 | 0.103647 | 0.000000 | 0.000000 | +0.106127 | +0.103647 |
| Unmatched Frontier stage terms | 0.000000 | 0.000000 | 0.004692 | 0.004692 | -0.004692 | -0.004692 |
| Total | 57.432239 | 59.345231 | 46.461679 | 46.587183 | +10.970560 | +12.758048 |

For comparison, the fixed gaps are non-MoE+2.842891/+2.737585, dispatch+5.362151/+6.369530, expert-plus-combine+2.664083/+3.551979, and native-tail-minus-unmatched+0.101435/+0.098955, totaling+10.970560/+12.758048. The old complete body gaps+7.658944/+9.446432 plus the collective decrement3.311616 give those same fixed totals. That arithmetic is a repricing check, not a workload-wide causal decomposition.

| Non-MoE class | Native t036 | Native t048 | Frontier9 | Frontier13 | Gap t036/9 | Gap t048/13 |
| --- | --- | --- | --- | --- | --- | --- |
| attention_layer_kernels | 4.784412 | 4.857451 | 4.369577 | 4.495080 | +0.414835 | +0.362371 |
| input_norm | 0.199110 | 0.198960 | 0.151570 | 0.151570 | +0.047540 | +0.047390 |
| residual_add_or_ffn_merge | 0.150414 | 0.150186 | 0.118250 | 0.118250 | +0.032164 | +0.031936 |
| shared_expert_compute | 1.158246 | 1.151527 | 1.032746 | 1.032746 | +0.125500 | +0.118781 |
| router_gemm | 0.524994 | 0.525133 | 0.462165 | 0.462165 | +0.062829 | +0.062968 |
| routing_chain | 1.523193 | 1.525202 | 0.600534 | 0.600534 | +0.922659 | +0.924668 |
| dispatch_fp8_quant | 0.200748 | 0.200409 | 0.000000 | 0.000000 | +0.200748 | +0.200409 |
| dense_mlp_compute | 0.093091 | 0.093594 | 0.078080 | 0.078080 | +0.015011 | +0.015514 |
| logits_tail_compute | 0.042883 | 0.043008 | 0.000000 | 0.000000 | +0.042883 | +0.043008 |
| tp_all_reduce | 1.869439 | 1.873735 | 2.073293 | 2.073293 | -0.203854 | -0.199558 |
| tp_exit_skew | 0.219841 | 0.223579 | 0.000000 | 0.000000 | +0.219841 | +0.223579 |
| idle_layer0_pause | 0.333717 | 0.354025 | 0.000000 | 0.000000 | +0.333717 | +0.354025 |
| idle_between_kernels | 1.134549 | 1.058025 | 0.505530 | 0.505530 | +0.629019 | +0.552495 |

**TP scope correction:** follow-up-2 `nonmoe_reconciliation.py:31-52,81` sums all TP-ending intervals in NON_MOE_BLOCKS. Its inherited tp_all_reduce label includes native embedding reduction and the final logits **all-gather**. It is retained unchanged to reproduce the earlier partition, but is broader than the matched272 all-reduces. The following split prevents treating its roughly−0.20 ms subtotal as a perfectly matched transport-only observation.

| Native inherited TP subtotal | t036 ms | t048 ms |
| --- | --- | --- |
| Matched272 reductions | 1.839930 | 1.837900 |
| Embedding reduction | 0.004912 | 0.005697 |
| Logits all-gather | 0.024597 | 0.030138 |
| Inherited total | 1.869439 | 1.873735 |

The matched reductions alone differ from current Frontier by−0.233363/−0.235393 ms at the fixed footprint. Embedding and logits gather are unmatched ownership candidates. Their native caller, benchmark row and output/model-input scopes must be reconciled separately. Their TP exit skew remains inside the single existing skew class.

**Dispatch detail (nested, not an extra sum):** follow-up-3 transport/rail/wait estimates are reused. Preceding idle is the follow-up-2 dispatch block minus the kernel-only rail subtotal, including negligible clipped-boundary rounding. This restores the0.690907/0.546861 ms omitted by a kernel-only dispatch comparison.

| Dispatch allocation | t036/9 ms | t048/13 ms |
| --- | --- | --- |
| transport_minus_price_ms | +0.957058 | +1.138379 |
| rare_events_ms | +1.845258 | +1.814667 |
| ordinary_rail_peer_wait_ms | +1.245083 | +2.206385 |
| engine_arrival_layer0_ms | +0.623847 | +0.663238 |
| preceding_idle_ms | +0.690907 | +0.546861 |
| Complete dispatch gap | +5.362151 | +6.369530 |

**Expert phase plus combine detail (nested, not independent expert prices):** keep combine transport, critical-rail excess and the remaining expert/work/peer-wait/boundary allocation inside the one complete block. Full native rail-kernel durations and clipped critical-path class intervals are different scopes; their difference belongs in the explicit remainder until reconciled.

| Combined expert/combine allocation | t036/9 ms | t048/13 ms |
| --- | --- | --- |
| combine_transport_minus_price_ms | +0.733936 | +0.664905 |
| combine_critical_rail_excess_ms | +1.233455 | +1.688958 |
| expert_work_peer_wait_and_boundary_remainder_ms | +0.696692 | +1.198116 |
| Complete combined block gap | +2.664083 | +3.551979 |
| Native peer wait, DIAGNOSTIC ONLY /not added | 2.485837 | 3.229432 |

Native expert peer wait2.485837/3.229432 ms is **not** added. Frontier's routed maximum already represents payload-driven slow expert lanes; the earlier DP wait report found native per-layer maxima11.64/11.59 ms versus Frontier11.40 ms. Whether the entire native wait is token imbalance remains an inference because the native traces have no per-expert routing receipts. Adding it separately would duplicate already owned time.

**Closure and rounding:** the complete partitions and nested detail tables close arithmetically. Independent native record/block checks and the explicit unmatched-stage scope check guard against a merely balancing residual. The native retained tail is0.106127952/0.103647434 ms; class-derived tail is0.106126974/0.103646681, differing by only0.000000978/0.000000754 ms from clipping/rounding. Unmatched Frontier approximately0.004692 ms is input_cast0.00255225+final_residual0.00128+one0.000429873 ms gap per operator. Those are already charged terms, not omissions.

| Closure check | t036/9 error ms | t048/13 error ms | Result |
| --- | --- | --- | --- |
| Partition native_ms | 0 | 0 | PASS if ≤0.01 ms |
| Partition frontier_ms | 0 | -7.11e-15 | PASS if ≤0.01 ms |
| Partition gap_ms | 0 | 3.55e-15 | PASS if ≤0.01 ms |
| Partition non_moe_mapping_ms | -4.44e-16 | -1.78e-15 | PASS if ≤0.01 ms |
| max_record_closure_error_ms | 6.87e-06 | 5.79e-06 | PASS if ≤0.01 ms |
| class_sum_plus_retained_tail_minus_body_ms | 9.78e-07 | 7.54e-07 | PASS if ≤0.01 ms |
| block_sum_plus_retained_tail_minus_body_ms | 9.78e-07 | 7.54e-07 | PASS if ≤0.01 ms |
| Dispatch nested closure | 0 | 0 | PASS |
| Expert/combine nested closure | 0 | 0 | PASS |
| Classification allocation closure | -1.78e-15 | 3.55e-15 | PASS |
| Unmatched independent operator closure | -1.01e-09 | 2.7e-08 | PASS |

**5. Operator ownership, classification and price authority**

Each candidate below has exactly one category: (a) residual under YC's principle; (b) native benchmark difference; (c) confirmed payload- or configuration-determined price error; or unresolved. **No category-(c) candidate is established.** The table's rows are exclusive algebraic allocations of the budget, not a causal model of workload-wide TPOT. The routing split uses the representative rounded0.015054 ms position-profile median at EP32/b16; the additional11×88 kernels imply0.416117 ms only under the existing0.429872644 µs gap rule. Both are labeled conditional/representative. Their approximately1.140335 ms subtotal implements the settled benchmark-difference disposition; the unexplained traced routing and remaining idle costs stay unresolved. Neither allocation is an approved simulated switch.

Approval codes used in the table: **A** = no eligible price under the settled principle/decision; changing modeling/routing requires YC's decision. **Y** = YC approval required before new modeling, a profile-value change or re-collection. Further analysis of existing CPU artifacts requires none. An unresolved mapping is not treated as globally absent just because the inherited class tuple is empty.

| Candidate (row ID) | t036/9 ms | t048/13 ms | Category | Native caller (retained file:line) | Profile includes/excludes; Frontier owner | Price authority |
| --- | --- | --- | --- | --- | --- | --- |
| Attention callable / timing basis (attention) | +0.414835 | +0.362371 | unresolved | N/vllm/models/step5/nvidia/model.py:1409,1423; N/vllm/models/step5/nvidia/sparse_attention.py:17-21,66 ; P/vllm/v1/attention/backends/flash_attn.py:813-847,1599,1754-1771 -> P/vllm/vllm_flash_attn/flash_attn_interface.py:122-173,393-424 (Python interface retained; exact C++ prepare_varlen launch unresolved) | frontier/profiling/step5/vllm_wrapper.py:202-203,252,293-306,552-566: full clean attention callable, TP excluded; metadata prepared before timing; separate trace at579-587; **Owner:** stage:step5_layer_e2e; separate stage norms; attention gaps suppressed at frontier/execution_time_predictor/kernel_gap.py:195-198 | Y |
| Input norm (norm) | +0.047540 | +0.047390 | unresolved | N/vllm/models/step5/nvidia/model.py:2025,2029,2036 | frontier/profiling/linear_op/linear_op_impl.py:981-989: input norm, residual fused where native norm fuses it; **Owner:** stage:attn_norm_time / input_layernorm | Y |
| Residual/add versus FFN merge (merge) | +0.032164 | +0.031936 | unresolved | N/vllm/models/step5/nvidia/model.py:1976-1979,2001 | frontier/profiling/linear_op/linear_op_impl.py:99-103,964-970: native add_fp32 merge timer; **Owner:** post_combine:step5_ffn_merge | Y |
| Shared expert plus post-attention norm (shared) | +0.125500 | +0.118781 | unresolved | N/vllm/models/step5/nvidia/model.py:1817,2050,2057 | frontier/profiling/linear_op/linear_op_impl.py:958-970,1004-1009: shared up/act/down and post-attention norm; collectives separate; **Owner:** pre_dispatch:post_attention_layernorm,share_expert_up_proj,share_expert_act,share_expert_down_proj | Y |
| Router GEMM (router) | +0.062829 | +0.062968 | unresolved | N/vllm/models/step5/nvidia/model.py:1819 | frontier/profiling/moe/moe_wrapper.py:222-235: gating-linear and routing producers are distinct; **Owner:** pre_dispatch:moe_gating_linear | Y |
| Position routing policy allocation (routing) | +0.724218 | +0.724218 | b | N/vllm/models/step5/nvidia/model.py:1821-1823; C/vllm/model_executor/layers/fused_moe/layer.py:295 selects router ; P/vllm/model_executor/layers/fused_moe/router/routing_simulator_router.py:236-260,382-405 (published position-scoped native router) | frontier/profiling/moe/moe_impl.py:294-312,348-360: balanced fused top-k versus native Simulated position route; **Owner:** pre_dispatch:moe_gating_routing_topk; current balanced routing remains | A |
| Routing class beyond representative policy allocation (routing_remainder) | +0.198441 | +0.200450 | unresolved | N/vllm/models/step5/nvidia/model.py:1821-1823; C/vllm/model_executor/layers/fused_moe/layer.py:295 selects router ; P/vllm/model_executor/layers/fused_moe/router/routing_simulator_router.py:236-260,382-405 (published position-scoped native router) | frontier/profiling/moe/moe_impl.py:294-312,348-360: balanced fused top-k versus native Simulated position route; **Owner:** pre_dispatch:moe_gating_routing_topk; current balanced routing remains | Y |
| FP8 source dispatch quantization (quant) | +0.200748 | +0.200409 | unresolved | C/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:37-45,155-157 (before dispatch) | frontier/profiling/moe/moe_vllm_kernel.py:938-944 -> fp8_block_experts.py:9-13,182-208: grouped composite includes local no-DP quantization; CC _tensors casts outside timer at vllm_collective_benchmark.py:433-441; **Owner:** No separate follow-up-2 class owner; candidate owner moe_grouped_gemm/routed_compute and its kernel count (inclusive); source-local versus gathered allocation unresolved | Y |
| Dense MLP (dense) | +0.015011 | +0.015514 | unresolved | N/vllm/models/step5/nvidia/model.py:2011 | frontier/profiling/linear_op/linear_op_impl.py:958-963,1004-1009: dense MLP and its norm; down-proj TP separate; **Owner:** stage:mlp_norm_time,mlp_layer_up_proj_execution_time,mlp_layer_act_execution_time,mlp_layer_down_proj_execution_time | Y |
| Logits-tail compute (logits) | +0.042883 | +0.043008 | unresolved | N/vllm/models/step5/nvidia/model.py:2413-2416; C/vllm/v1/worker/gpu/model_runner.py:1641-1642,2164-2166 | Absent from merged04 linear/attention compute tables; a sampler host scope can include output work when enabled (cpu_overhead/vllm_cpu_probe.py:34,338); **Owner:** No matched body operator; stage:sampler_e2e_time is zero with skip_cpu_overhead_modeling (sklearn_execution_time_predictor.py:7023-7031). Tail/global ownership unresolved | Y |
| Matched 272 TP reductions (tp) | -0.233363 | -0.235393 | unresolved | C/vllm/model_executor/layers/linear.py:1781 (attention/dense/shared); C/vllm/model_executor/layers/fused_moe/runner/moe_runner.py:483-515 (routed) | frontier/profiling/collectives/vllm_collective_benchmark.py:467-470,555-593: BF16 TP8 graph collective only, shortest-rank five-call event batch, payload-specific last-entry medians at214-279; **Owner:** 272 CC all_reduce costs: attention92,dense4,shared88,routed88; current price 0.007622400 ms/call | Y |
| Native embedding reduction within inherited TP class (embedding) | +0.004912 | +0.005697 | unresolved | C/vllm/model_executor/layers/vocab_parallel_embedding.py:529-563 | Separate collective benchmark embedding row; measured stage input_cast profile excludes embedding reduction; **Owner:** No matched measured embedding CC owner; dummy stage has embedding_tensor_parallel_allreduce at sklearn_moe_execution_time_predictor.py:1634, inactive here | Y |
| Native logits all-gather within inherited TP class (logits_gather) | +0.024597 | +0.030138 | unresolved | C/vllm/model_executor/layers/logits_processor.py:128-135,187-195; N/vllm/models/step5/nvidia/model.py:2415-2416 | Separate all_gather benchmark row, BF16[16112], not a TP all_reduce; no logits compute-table operator; **Owner:** No matched body CC owner; sampler/output scope unresolved and CPU modeling skipped | Y |
| TP exit skew, counted once (tp_skew) | +0.219841 | +0.223579 | a | C/vllm/model_executor/layers/linear.py:1781; C/vllm/model_executor/layers/fused_moe/runner/moe_runner.py:515 (collective exits) | Last-entry price removes the approved benchmark entry-skew component; no rank/exit-skew profile term; **Owner:** Recorded native residual only; no rank-specific Frontier owner | A |
| Layer-0 pause, counted once (pause) | +0.333717 | +0.354025 | a | N/vllm/models/step5/nvidia/model.py:2041 (layer-0 self_attn), after C/vllm/model_executor/layers/vocab_parallel_embedding.py:562-563 | Native idle interval, not operator work; no separately priced profile; **Owner:** Recorded residual, once in idle_layer0_pause | A |
| Extra position routing kernels under existing gap rule (routing_gaps) | +0.416117 | +0.416117 | b | N/vllm/models/step5/nvidia/model.py:1817-1823,2041,2050 (intervals between the named native kernels) | frontier/execution_time_predictor/kernel_gap.py:95-126,157-180,195-207; Qwen3-235B gap proxy 0.429872644 us/graph gap; **Owner:** stage:kernel_gap_time,gap:pre_dispatch,gap:post_combine; gap:routed_compute already in expert composite | A |
| Remaining non-MoE idle/count/proxy allocation (gaps) | +0.212902 | +0.136378 | unresolved | N/vllm/models/step5/nvidia/model.py:1817-1823,2041,2050 (intervals between the named native kernels) | frontier/execution_time_predictor/kernel_gap.py:95-126,157-180,195-207; Qwen3-235B gap proxy 0.429872644 us/graph gap; **Owner:** stage:kernel_gap_time,gap:pre_dispatch,gap:post_combine; gap:routed_compute already in expert composite | Y |
| Dispatch transport minus price (dispatch) | +0.957058 | +1.138379 | unresolved | C/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:181-187 -> distributed/device_communicators/all2all.py:85-97,144-152 | frontier/profiling/collectives/vllm_collective_benchmark.py:481-493,555-593: all_gatherv only; preparation casts outside timer; **Owner:** phase:dispatch, CC predict_dp_rows(all_gatherv), 85 FP8+3 BF16 calls over eight concurrent DP4 rails | Y |
| Dispatch rare stalls/late launches (dispatch_rare) | +1.845258 | +1.814667 | a | C/vllm/distributed/device_communicators/all2all.py:148-152 (arrivals/rail exits) | No separately admitted skew/stall profile term; isolated benchmark estimator is not native residual re-collection; **Owner:** Residual inside dispatch block; no rank/rail correction | A |
| Dispatch ordinary rail/peer wait (dispatch_ordinary) | +1.245083 | +2.206385 | a | C/vllm/distributed/device_communicators/all2all.py:148-152 (arrivals/rail exits) | No separately admitted skew/stall profile term; isolated benchmark estimator is not native residual re-collection; **Owner:** Residual inside dispatch block; no rank/rail correction | A |
| Layer-0 engine arrival inside dispatch (dispatch_arrival) | +0.623847 | +0.663238 | a | C/vllm/distributed/device_communicators/all2all.py:148-152 (arrivals/rail exits) | No separately admitted skew/stall profile term; isolated benchmark estimator is not native residual re-collection; **Owner:** Residual inside dispatch block; no rank/rail correction | A |
| Dispatch preceding idle / boundary rounding (dispatch_idle) | +0.690907 | +0.546861 | a | C/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:155-187 (interval before dispatch kernel) | Standalone benchmark event batch can cover internal call gaps; native preceding idle has no separately matched operator profile; **Owner:** Native residual within dispatch block, not an extra non-MoE row or a new CC gap term | A |
| Combine transport minus price (combine) | +0.733936 | +0.664905 | unresolved | C/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:210-245 -> distributed/device_communicators/all2all.py:163-173,193-205 | frontier/profiling/collectives/vllm_collective_benchmark.py:494-496: historical reduce_scatterv; retained native combine_into_output shares communicator _reduce_scatterv at cuda_communicator.py:512-620; **Owner:** phase:combine, CC predict_dp_rows(reduce_scatterv), 88 BF16 calls over DP4 rails | Y |
| Combine critical-rail excess (combine_residual) | +1.233455 | +1.688958 | a | C/vllm/distributed/device_communicators/all2all.py:172,204-205 | No separately admitted slowest-rail or stall term; **Owner:** Residual inside combined expert-plus-combine block | A |
| Expert/combine work and boundary remainder (expert_remainder) | +0.696692 | +1.198116 | unresolved | N/vllm/models/step5/nvidia/model.py:1821-1823; C/vllm/model_executor/layers/fused_moe/modular_kernel.py:1200,1382,1424-1501 (prepare/experts/finalize) | frontier/profiling/moe/moe_vllm_kernel.py:938-944 and fp8_block_experts.py:182-208: inclusive local routed composite; separate shuffling suppressed at moe_operator_times.py:599-604; **Owner:** phase:routed_compute uses per-layer max EP lane, plus phase:combine; quant/gaps/work and clipped/full-kernel boundaries not independently reconciled | Y |
| Native post-collective tail (tail) | +0.106127 | +0.103647 | unresolved | C/vllm/model_executor/layers/logits_processor.py:128-135; C/vllm/v1/worker/gpu/model_runner.py:1642,2164-2166 (nearest output caller; tail not operator-attributed) | Native tail after the final logits collective to last per-step kernel; no matched standalone tail profile; **Owner:** Unresolved output/sampler scope; no new tail term | Y |
| Already priced unmatched Frontier stage terms (unmatched) | -0.004692 | -0.004692 | unresolved | N/vllm/models/step5/nvidia/model.py:2131 (input cast),2142-2143 (final residual) | frontier/profiling/linear_op/linear_op_impl.py:1162-1196: input_cast/final_residual; one gap each; **Owner:** stage:input_cast,stage:final_residual and corresponding gap terms; explicit stage scopes in sklearn_moe_execution_time_predictor.py:1564-1616 | Y |

| Algebraic category subtotal | t036/9 ms | t048/13 ms |
| --- | --- | --- |
| (a) Recorded residuals | +6.192106 | +7.497712 |
| (b) Representative/conditional benchmark difference | +1.140335 | +1.140335 |
| (c) Established eligible price errors | +0.000000 | +0.000000 |
| Unresolved signed allocation | +3.638119 | +4.120001 |

These category subtotals are not amounts to add to the complete budget again. In particular, dispatch layer-0 arrival and the non-MoE layer-0 pause are distinct intervals; each occurs once. TP exit skew is not added to the transport price or to a second residual sum. The expert remainder is not converted into an expert peer-wait term.

**FP8 preparation.** Native `C/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:37-45,155-157` quantizes before dispatch unless deferred. The isolated collective benchmark casts preallocated tensors before timing (`frontier/profiling/collectives/vllm_collective_benchmark.py:433-441`), so the CC row excludes that source preparation. This does **not** establish global absence: the balanced grouped-expert profile times `routed_experts.apply` (`moe_vllm_kernel.py:938-944`), whose no-DP modular prepare quantizes locally (`C/.../prepare_finalize/no_dp_ep.py:14-37,81`; full path is `C/vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py`). `fp8_block_experts.py:9-13,182-208` documents/executes that inclusive scope. The selected merged04 FP8 rows at physical CSV lines242/331 cover layers3-87, modefp8, input profiling_precisionBF16, DEEPGEMM/TritonOrDeepGemmExperts and12 kernels; BF16 routed rows309/338 cover layers88-90 with6 kernels. The loader normalizes routed precision from metadata (`execution_time_predictor/step5.py:655-672`); profiling input BF16 is not routed weight/activation modeBF16. The position-only separated preparation path is inactive. The compact inputs retain both 16- and 64-row EP32 profiles, including 64-row FP8/BF16 rows at physical lines236/303 (22 local routed assignments). For the active balanced legacy descriptor branch, `frontier/execution_time_predictor/moe_routing_workload.py:715-741,810-814` builds features from the source-batch token count and the lane assignment vector; the position-only physical/gathered branch at784-808 is not used to infer a balanced quantization price. This distinct source/input-versus-routed feature contract reinforces the need to reconcile quantization inside the complete routed composite. The native+0.200748/+0.200409 class and grouped-expert inclusive quantization need a source-local versus gathered-row allocation before any additional price. Separate shuffling is also suppressed when already included (`moe_operator_times.py:599-604`).

**Attention/prepare_varlen.** Native `prepare_varlen_num_blocks_kernel` contributes0.168865/0.169754 ms (69 calls) inside the attention class; it is **not another additive+0.169 ms** beyond the+0.414835/+0.362371 total attention difference. The nearest retained H200 caller is `N/vllm/models/step5/nvidia/model.py:1409`, through generic FlashAttentionImpl inherited at `N/vllm/models/step5/nvidia/sparse_attention.py:17-21,66`. T's partial image snapshots do not include the lower generic builder. Its Python body is available in supplementary P: `vllm/v1/attention/backends/flash_attn.py:813-847` can build scheduler metadata, while1599 and1754-1771 pass it into the attention call; `vllm/vllm_flash_attn/flash_attn_interface.py:122-173,393-424` calls FA3 scheduler/fwd operators. The exact C++ launch of prepare_varlen is not retained, and whether native supplies cached scheduler metadata for these calls remains unresolved. These Python paths improve caller ownership without establishing an additive price. Do not use sparse_attention.py:148 as the H200 caller: the gated special path requires capability103 (`model.py:1263-1268`), which H200 does not have.

The attention producer times the clean complete callable with TP disabled (`vllm_wrapper.py:202-203,293-306,552-566`). Metadata is built before capture/timing at252, and FA3 FULL persistent scheduler buffers are documented at534-537. Kineto is a separate replay at579-587, not the actual price. The profile trace lacks prepare_varlen; the available Python backend returns no scheduler metadata when aot_schedule is false (`P/.../flash_attn.py:825-826`, full backend path above), so a native dynamic preparation path is plausible but not proven by per-call metadata receipts. Source ownership alone cannot decide whether native dynamic metadata does extra work or the amortized profile already covers equivalent work differently.

| Profile at16/context6144 (µs/layer) | Kineto span | Kernel sum | Kernels | Single replay event | Actual amortized e2e |
| --- | --- | --- | --- | --- | --- |
| swa | 44.000977 | 43.840000 | 9 | 38.463999 | 36.330285 |
| sparse_gqa | 81.184814 | 79.904000 | 11 | 79.296000 | 77.547427 |

SWA kernel sum43.840 µs versus actual amortized36.330285 µs is a timing-basis difference, not proof of an unpriced7.5 µs. Native traced FlashAttention forward/combine kernels are already below the corresponding traced profile kernels; prepare_varlen is the visible missing trace family. Trace inflation and possible untraced overlap/PDL remain untested. No summed-trace replacement of the event price is justified by these artifacts.

**Kernel count/gap proxy.** `kernel_gap.py:95-126` pairs count models with KERNEL_ONLY rows;157-180 records operator counts. At195-198 it deliberately suppresses a separate attention gap when attention is CUDA_EVENT/DEVICE_EVENT, then charges remaining kernel-only operator gaps by execution mode at200-207. Thus attention's composite can already include internal intervals; adding all native attention gaps separately would overlap scope. Native short attention gaps0.396/0.372 ms versus total Frontier stage gap0.089 ms is diagnostic only: the stage gap also owns norm/dense kernels and is not a pure attention-gap baseline.

The graph proxy is0.429872644 µs, measured over1,374,424 Qwen3-235B-A22B graph gaps on H200, driver570.124.06/torch2.8/cu128. Step5 profile/collective runtime is torch2.13/cu130. Native short gaps roughly0.35-0.40 µs are compatible in scale; proxy choice and kernel-count scope remain unresolved, not a demonstrated price error. Its conditional routing allocation is already removed from the remaining idle allocation above. All routed-compute gap is inside expert-plus-combine and is not charged again in non-MoE.

**Small items and boundaries.** Input norm may fuse the residual; post-attention norm is included in the inherited shared block. The inherited residual/add class is reconciled with a FFN-merge operator at different execution boundaries, so its+0.032 ms is not an independently established residual-add price. Shared/router/dense costs have structural owners but lack a matched untraced/native/profile timing explanation for their small signed differences.

The broader TP subtotal exposes embedding and logits gather as separate unmatched operations. Native logits are called by sampler (`C/vllm/v1/worker/gpu/model_runner.py:1641-1642,2164-2166`) and the logits processor (`C/vllm/model_executor/layers/logits_processor.py:128-135,187-195`; `N/.../model.py:2413-2416`, full path given in the ownership table). CPU sampler scope is `max(forward_end,device_end)→sample_end` (`frontier/profiling/cpu_overhead/vllm_cpu_probe.py:34,338`). Current curve explicitly skips CPU overhead modeling; `_get_cpu_overhead_prediction_or_default` returns0 at `sklearn_execution_time_predictor.py:7023-7031`, and sampler_e2e is0 in the ledger. Therefore a possible sampler owner is not a current nonzero charge, and an absent body mapping is not an approved new output-device term. Output/model-input scope and timing must first be established. Native embedding work before its last-entry reduction is excluded as step_start; no complete embedding-kernel deficit is inferred from this body definition.

**6. Transport geometry, serving/benchmark configuration and estimator audit**

The table gives aggregate tensor bytes per participant at uniform padded16 rows. Dispatch is a **DP4 rail** operation across one equal-TP-index rank from each engine, on eight concurrent rails; it is not an EP32 byte-allgather. TP8 is within one node. The source/benchmark match in principal topology is established; exact native tensor-byte receipts for every traced call are not retained. Live9-10/12-13 requests do not by themselves prove physical tensor rows16. FULL graph/config/earlier attribution support padded16; that inference is kept separate from observed benchmark byte records.

| Operation atb16 | Tensor dtypes /columns | Input bytes/rank | Output bytes/rank | Group, graph and count | Native vs benchmark match |
| --- | --- | --- | --- | --- | --- |
| FP8 dispatch | FP8[4096],FP32[8] weights,int32[8] IDs,FP32[32] scales | 68608 | 274432 | DP4×8 rails; graph;85 calls | Source geometry and raw benchmark agree; native per-call byte receipts incomplete |
| BF16 dispatch | BF16[4096],FP32[8],int32[8] | 132096 | 528384 | DP4×8 rails; graph;3 calls | Same limitation |
| Combine | BF16[4096] | 524288 | 131072 | DP4×8 rails; graph;88 calls | Same reduction/data shape; preallocated native output versus historical ordinary RS API is an unresolved buffer-policy detail |
| Matched TP reductions | BF16[4096] | 131072 | 131072 | TP8 node-local; graph;272 calls | Source/raw kernel family agree; exact native receipt and event estimator differ |

The independent benchmark embedding row is BF16[4096]/131072 bytes at16 rows, while the logits all-gather row is BF16[16112], input515584/output4124672 bytes at16 useful rows. Neither is silently inserted among the matched272 reductions. Native logits use selected live-request rows; their gather geometry is not inferred from padded attention rows.

**Caller/algorithm match.** Native dispatch is `naive_dp_ep.py:181-187→all2all.py:144-152`, selecting DP at85 and synchronized sizes at88-97. The retained communicator batches its tensor all-gathers via group_start/group_end (`C/vllm/distributed/device_communicators/cuda_communicator.py:847-915`). Native combine uses prepare/finalize at210-245 and `all2all.py:193-205`; the historical benchmark uses ordinary reduce_scatterv (`vllm_collective_benchmark.py:494-496`). Both enter `_reduce_scatterv` (`cuda_communicator.py:512-620`), whose uniform branch uses reduce_scatter and whose deterministic/symmetric choices depend on configuration. The API difference alone proves no extra timed copy.

Raw kernel records at JSONL lines45-47 show `ncclDevKernel_AllGather_RING_LL` and `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL`; TP rows41-44/48 show the FlashInfer one-shot Lamport allreduce family. Native retained trace summaries show those same families. Benchmark runtime records vLLM0.1.dev22912+g8224bb82f, torch2.13+cu130, NCCL23007, allgather_reducescatter, dtypeBF16, `VLLM_USE_NCCL_SYMM_MEM=false`, `VLLM_BATCH_INVARIANT=false`, TP groups node-local and DP rail-isolation false. These are actual benchmark receipts. The earlier preserved `T/evidence/d31_item5_devtl_20261029/collective_source_comparison.json` verifies that the published and profiling-image prepare/all2all/communicator source hashes match, and that actual native node result.json has no explicit symmetric-memory/batch-invariant override. It also states that the full inherited native environment was not recorded. Historical image defaults are consistent with the benchmark; effective environment and buffer registration are not assumed identical from that alone.

**Routing/token distribution.** Native serving uses position_cyclic; Frontier remains balanced. The isolated collective benchmark prepares ones tensors of predetermined shapes (`vllm_collective_benchmark.py:433-441`) and performs no live MoE routing. This differs in values/assignment contents and in interleaving with attention/expert kernels. For this allgather-reducescatter algorithm, all source rows are gathered and full partial-output rows are reduced/scattered; expert assignment counts do not by themselves change collective bytes. That prevents using routing policy alone as a confirmed payload-byte correction. Actual serving row sizes/dtypes/strides, graph/buffer policies and interleaving still need receipts to establish exact equivalence.

**Estimator mismatch.** Native transport is the shortest individual peer NCCL/TP kernel per call, averaged over eight rails/engines/layers/window (with the earlier end-alignment assumptions). Benchmark graph mode captures five calls at555-569, then times the whole replay by CUDA events and divides by5 at571-593. It takes the shortest rank per group/repeat, median across repeats, then backend medians across payload-matched pass/call-site rows (`vllm_collective_benchmark.py:214-279`). A minimum of a five-call mean is not a mean of individual-call minima; CUDA-event intervals can include call-to-call device gaps that a kernel duration excludes. The approved last-entry statistic is not proof of zero entry/exit effects in each constituent call.

| Transport comparison | Native t036 | Native t048 | Frontier9 | Frontier13 | Gap t036/9 | Gap t048/13 | Disposition |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dispatch | 15.411416 | 15.592737 | 14.454358 | 14.454358 | +0.957058 | +1.138379 | unresolved |
| Combine | 11.941615 | 11.872585 | 11.207680 | 11.207680 | +0.733936 | +0.664905 | unresolved |
| Inherited TP-ending subtotal | 1.869439 | 1.873735 | 2.073293 | 2.073293 | -0.203854 | -0.199558 | unresolved; broader than matched TP |

The dispatch t048 value is+1.138379 ms, which explains the earlier rounded approximately+1.13/+1.14 shorthand. End-alignment uncertainty in the earlier DP wait decomposition is about±0.35 ms across dispatch layers (end bias−3.3 to+4.7 µs/call); combine deviations are within about±1.2 µs/call. No deterministic payload/configuration cause is established for these small residual transport differences. Same-payload variation unexplained by those contracts would remain residual under YC's principle; current evidence cannot separate that from estimator or retained-receipt differences.

**7. Decision table under the R4 bounds**

**Hypothetical sensitivity analysis for YC's decision. No candidate price is approved, implemented, or admitted. It is not a simulated result or a calibration PASS.** Only category-(c) candidates with established ownership and timing basis may enter the table. The audit establishes none. Unresolved transport, attention, quantization, small operators and gaps are excluded, as are all(a)/(b) amounts.

The measured ge10 baseline is shown separately; these are the retained full-workload results, not this diagnostic decode curve.

| Measured baseline | Native TPOT mean ms | ge10 mean ms | Signed relative error | Mean within0.1 | Full14-metric result |
| --- | --- | --- | --- | --- | --- |
| E /DP2 | 53.302554 | 48.234706 | -0.095077010 | PASS | 12/14 |
| G /DP4 | 61.258205 | 51.224628 | -0.163791556 | FAIL | 2/14 |

| Hypothetical case | Eligible candidates | Signed assumed change ms | Mean if empty set only ms | Signed relative error | Evidence status |
| --- | --- | --- | --- | --- | --- |
| E /DP2 | None (empty established(c) set) | +0.000000 | 48.234706 | -0.095077010 | Empty-set arithmetic only; nonzero projection UNVERIFIED |
| G /DP4 | None (empty established(c) set) | +0.000000 | 51.224628 | -0.163791556 | Empty-set arithmetic only; nonzero projection UNVERIFIED |

Workload weighting: no frequency/critical-path weights have been established for transferring these two DP4 window allocations to the complete workload. Scheduling assumption for the empty-set identity is unchanged scheduling; a nonzero linear projection would require both that assumption and explicit weights, or a separately approved simulator comparison after a price decision. No DP4 gap is transferred to E/DP2. E's mean TPOT already passes at−0.095077010; its failures are TPOTp50−0.104804902 and E2Ep50−0.102680632. A mean sensitivity says nothing about restored E14/14. G remains mean−0.163791556 under the empty eligible set. Numerical effects of unestablished candidates on either case are **UNVERIFIED**, not assigned a manufactured range or calibration result. Any future decrease from a confirmed TP overprice must retain its negative sign.

**8. Verification commands, results and limits**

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
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/audit_inputs.py"   --output "$E/audit_inputs.json" > "$E/audit_inputs.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 120s "$R" -B "$E/budget_audit.py"   --output "$E/fixed_budget.json" > "$E/fixed_budget.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/ownership_audit.py"   --budget "$E/fixed_budget.json" --output "$E/ownership_audit_fixed.json"   > "$E/ownership_audit_fixed.log" 2>&1
```

Expected fixed collective changes−1.248154/−0.665318/−1.398144 and total−3.311616 ms; complete/nested/classification closures≤0.01 ms; compact bounded output. Actual results: scripts exit0; fixed checks PASS, category allocation27 unique rows with closure below1e-12 ms and empty(c) set. Existing nonmonotone measured-curve warnings are retained in budget logs; they do not stop loading and are not new acceptance failures. The first executor harness mistakenly used `comm_domain="tp"` with predict_allreduce, causing no-coverage key('allreduce','tp',8,True); correction to the public domain `ATTN_TP` passed. That harness error did not change the backend or prices.

Exploratory read-only CSV/source queries encountered a CSV field-limit error and overbroad output while reading retained position rows, plus a few nonexistent guessed paths/keys. Corrected bounded input queries and the already retained routing summary were used. No failed exploratory query is represented as a successful acceptance check, and no existing artifact was changed by them.

Observed-ledger commands executed **after** `$O/exit` read0, with existing follow-up-2 scripts unchanged:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 3000s "$R" -B   "$T/evidence/d31_13_nonmoe_device_time/frontier_step_attribution.py" "$M"   --sizes 9 13 --output "$E/frontier_steps_ge10.json" > "$E/frontier_steps_ge10.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 600s "$R" -B   "$T/evidence/d31_13_nonmoe_device_time/nonmoe_reconciliation.py"   --native /data/ycfeng/tmp/d31_13_nonmoe/native/blocks_t036.json /data/ycfeng/tmp/d31_13_nonmoe/native/tp_ar_t036.json   --frontier "$E/frontier_steps_ge10.json" 9:no_host_delay   --native /data/ycfeng/tmp/d31_13_nonmoe/native/blocks_t048.json /data/ycfeng/tmp/d31_13_nonmoe/native/tp_ar_t048.json   --frontier "$E/frontier_steps_ge10.json" 13:no_host_delay   --output "$E/nonmoe_reconciliation_ge10.json" > "$E/nonmoe_reconciliation_ge10.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 120s "$R" -B "$E/budget_audit.py"   --ge10-steps "$E/frontier_steps_ge10.json" --output "$E/observed_budget.json" > "$E/observed_budget.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/ownership_audit.py"   --budget "$E/observed_budget.json" --output "$E/ownership_audit.json" > "$E/ownership_audit.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/render_report.py"   --budget "$E/observed_budget.json" --ownership "$E/ownership_audit.json"   --output "$T/test_report_2026-11-03_post_option4_budget.md"
```

Expected: both sizes have FULL/no-host-delay rows; observed collective deltas match fixed within0.01 ms per term or receive an evidence-based explanation; partitions/unmatched closures≤0.01 ms. Actual: observed attribution, reconciliation, budget/classification and report generation exit0; actual sizes/deltas/closure errors are recorded above and in their JSON/logs. The lead's ge10 curve exit0 is inspected evidence; launching that curve was not an executor action. Its exit receipt has filesystem mtime2026-11-03T19:12:57.895842Z (November4 03:12:57.895842 HKT), and run.log records wall_s4267. The lane/stage ledgers are3,629,317,528/7,061,405 bytes. Completion receipt, ledger sizes and hashes of the retained attribution/reconciliation JSONs are recorded in verification.json; large ledgers were read in place and are not copied or represented as hashed by this audit.

Final artifact verification command:

```bash
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/verify_audit.py"   --budget "$E/observed_budget.json" --ownership "$E/ownership_audit.json"   --output "$E/verification.json" > "$E/verification.log" 2>&1
```

Expected and observed: syntax, unchanged consumed hashes, frozen/current source-reference parity, all complete block/price/ownership checks, the independent unchanged follow-up-2 reconciliation, lead curve receipt and bounded evidence size PASS. The exact check count and per-check evidence are recorded in `E/verification.json`. Final observed verification reports123 PASS checks. This verifies diagnostic consistency; unresolved scientific ownership is not reclassified by an arithmetic PASS.

Settled evidence inspected, not rerun: round-1 request-level14-metric reproduction and coverage checks; round-2 focused3-test PASS and the lead's affected186-test log (`/data/ycfeng/tmp/d31_13_review2/unit_affected.log`). These validate prior option-4 implementation, not this audit's scientific price eligibility. New formal G/E calibration simulations, unit/fidelity matrices, native attribution rebuilds, native measurement and GPU checks are **NOT_RUN**; this diagnostic changes no runtime source/profile and reuses existing readers.

**Limits remain visible.** These two nearby native load windows, critical-path means and Frontier per-term medians are not a full-workload weighting model. Traced periods are69.07/70.56 ms versus untraced61.71/63.89; body57.43/59.35 ms is within0.4 ms of untraced host-forward medians57.82/59.06, with different start/end boundaries. Agreement supports but does not prove absence of tracing effects. Native rare-event frequency, end-alignment, trace clipping and event-versus-kernel differences remain attached. The two-window body gaps are **not forced to equal** the full-workload G TPOT deficit10.033576687 ms. The full workload includes host/input/output intervals, dummy cadence, scheduling and loads not represented by these two windows. The fixed decrement3.311616 is also not identical to G's measured full-workload TPOT change−2.986333 ms. No causal assignment of that difference is made.

**9. Changes, remaining evidence and review handoff**

New scripts only in E: `audit_inputs.py` (compact/hash retained inputs), `budget_audit.py` (import existing attribution and check current repricing/complete blocks), `ownership_audit.py` (exclusive signed classification and bounded decision table) `render_report.py` (reproducible new report) and `verify_audit.py` (input identities, independent existing reconciliation, closure, price/ownership and bounded-output acceptance receipt). Small JSON/log outputs stay in E: `audit_inputs`, `fixed_budget`, `ownership_audit_fixed`, and, after successful attribution, `frontier_steps_ge10`, `nonmoe_reconciliation_ge10`, `observed_budget`, `ownership_audit`, plus `verification_fixed`, `verification`, and the read-only source comparison `source_reference_check.json`. This report is the only new task-directory document. The lead's pre-existing `E/run_curve_ge10.sh` is preserved; its already recorded optional build_curve_ge08.py run-ID amendment is also preserved. No existing requirements/plan/progress/report/review was edited. Pre-existing position-routing task, `.pi/`, `.cortexkit/` and attention_census work was excluded and preserved. Large native/raw/lead curve outputs remain in their existing locations and are not copied into E.

Material diagnostic choice: retaining follow-up-2's partition while exposing the TP label's broader embedding/logits scope is necessary to meet reconciliation and avoid an incorrect matched-transport claim. It does not change an interface, source price or agreed routing behavior. The inclusive quantization finding corrects an absence inference; it does not approve a new modeling term. Claude owns the F001 rewrite of the old option-4 report and task records, the final review/acceptance and any commits.

Evidence that would settle the unresolved questions is listed per candidate in `E/ownership_audit.json:evidence_needed` (or fixed draft). Priorities within existing-data analysis are: exact C++ attention preparation launch/native scheduler-metadata receipts and profile boundary; source-local versus inclusive gathered quantization features; output/embedding/sampler ownership; matched native collective payload/buffer/mode receipts and a like timing estimator. Missing untraced timing or actual tensor receipts cannot be invented. Re-collection/profile editing/new modeling requires YC approval. Hardware/cluster residuals remain unmodeled even if a fine-grained RCA later explains them.

Claude should inspect the imported mapping and the three disjoint complete block tables, the TP scope split, each signed classification row (including conditional routing allocations), the no-peer-wait rule and the empty(c) R4 table. Rerun the bounded budget/classification/render commands against the retained observed ledger if needed; no further long curve/native/GPU run is required merely to review this diagnostic. The failed formal0.1 gates remain E12/14 and G2/14. Implemented diagnostic status does not claim YC or Claude accepted the changes, a price, or calibration.

Exact executor-created evidence inventory (all paths resolve under E; the lead's pre-existing runner is excluded):

| New file | Bytes | Purpose |
| --- | --- | --- |
| audit_inputs.json | 1630980 | Hashes and compact retained source/profile/native/collective inputs |
| audit_inputs.log | 91 | Hashes and compact retained source/profile/native/collective inputs |
| audit_inputs.py | 13700 | Hashes and compact retained source/profile/native/collective inputs |
| budget_audit.py | 14978 | Imported follow-up-2 mapping, fixed repricing and observed complete-block checks |
| fixed_budget.json | 11835 | Fixed-footprint arithmetic and loader log |
| fixed_budget.log | 5974 | Fixed-footprint arithmetic and loader log |
| frontier_steps_ge10.json | 17120 | Unchanged follow-up-2 observed attribution and execution log |
| frontier_steps_ge10.log | 11244 | Unchanged follow-up-2 observed attribution and execution log |
| nonmoe_reconciliation_ge10.json | 7341 | Unchanged follow-up-2 observed reconciliation and execution log |
| nonmoe_reconciliation_ge10.log | 1909 | Unchanged follow-up-2 observed reconciliation and execution log |
| observed_budget.json | 54930 | Observed/current versus fixed repricing and closure evidence/log |
| observed_budget.log | 6010 | Observed/current versus fixed repricing and closure evidence/log |
| ownership_audit.json | 31827 | Exclusive signed allocation, native/profile/Frontier ownership and R4 bounds |
| ownership_audit.log | 132 | Exclusive signed allocation, native/profile/Frontier ownership and R4 bounds |
| ownership_audit.py | 20413 | Exclusive signed allocation, native/profile/Frontier ownership and R4 bounds |
| ownership_audit_fixed.json | 31798 | Fixed-only classification evidence and execution log |
| ownership_audit_fixed.log | 113 | Fixed-only classification evidence and execution log |
| render_report.py | 52210 | Generate the report from retained JSON |
| source_reference_check.json | 4678 | Read-only frozen/current source byte comparison |
| verification.json | 34239 | Observed final verification receipt/log |
| verification.log | 36 | Observed final verification receipt/log |
| verification_fixed.json | 26956 | Fixed-only verification receipt/log |
| verification_fixed.log | 28 | Fixed-only verification receipt/log |
| verify_audit.py | 7295 | Acceptance artifact checks without changing source or prices |

New report: `T/test_report_2026-11-03_post_option4_budget.md`. No existing file was edited by this executor; edits across continuations only refine these new diagnostic files/report.
