# D31 Item 5 kernel-count evidence review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Archive Banach's completed source/count review. |

Reviewed 2026-10-29; repository HEAD `6aa944cbef7fa9ad19c10cb34b9b1772814f311e`. Read-only review, with this report as the only written artifact. No remaining review blocker. No repository, predictor input, price, Git, platform, GPU or cloud changes. The new collective experiment is not evidence for these findings; its failure/RCA remains with the main thread and Pi.

Path prefixes used below:

- `R` = `/data/ycfeng/Frontier/.worktrees/step5-preview`
- `T` = `R/task_memory/task_2026-10-15_step5_preview_h800`
- `P` = `/data/ycfeng/tmp/step5_d31_profiles_20261026/merged04`
- `N` = `/data/ycfeng/tmp/d29_published_sources01/source`
- `O` = `/data/ycfeng/tmp/d31_diag/step_curve`

## Findings

### 1. The old approximately 1,400 count is an invalid complete-step diagnostic

The current nine-request DP4 sample, batch `910616`, contains 88 MoE waves. `T/evidence/d31_item5_devtl_20261029/frontier_components_sample.json` gives the following explicit gap charges. Divide by `0.0004298726440535556 ms/kernel`, from `T/evidence/d31_h200_step5_kernel_gap_proxy.csv:3`:

| Gap owner | Explicit gap, ms | Count | Operator reconciliation |
| --- | ---: | ---: | --- |
| Stage | 0.089413484 | 208 | 92 attention TP + 92 input norms + 4 dense layers × (up 2 + activation 1 + down 1 + post-norm 1 + TP 1) |
| pre_dispatch | 0.491774304797264 | 1,144 | 88 × (router 1 + top-k 1 + shuffle 4 + post-norm 1 + shared up/act/down 4 + shared TP 1 + dispatch 1) |
| routed_compute | 0.484036597204300 | 1,126 | 85 FP8 layers × 12 + 3 BF16 layers × 6 + 88 combine calls |
| post_combine | 0.075657585353424 | 176 | 88 × (merge 1 + routed TP 1) |
| **Total** | **1.140881971354988** | **2,654** | Stage serialization explains the approximately 0.00006 count rounding error. |

The current 12/15/16-request samples have the same explicit gap counts. This is not a new gain from changing the predictor since the old report:

- The old run is recorded as `1ef82e4d` in `T/test_report_2026-10-26_decode_step_slope.md:38`.
- `O/phase_gap.py:20-29` attaches waves using `source_batch_ids`. It does not require 88 waves for each step. Its saved nine-request output, `O/phase_gap.txt:70`, reports phase gaps 0.246/0.242/0.038 ms plus stage 0.089413484 ms: approximately half the complete MoE gap. `208 + (1144 + 1126 + 176)/2 = 1431`, or 0.615147754 ms, explains the rounded 0.62 ms / approximately 1,400 claim.
- A scoped read of that SAME OLD run found nine-request batch `269780`, replica 1, interval `[7.367394615335426, 7.410527064112909)`. Joining by replica and actual step interval gives **88 waves and 1.140881971354998 ms**. The old source-batch-ID join gives **zero waves for that step**. These source IDs are not a valid general step association.
- `O/analyze_window.py:1-6,23-46` already documents the correct time-window association. The old gap script did not use it. I did not regenerate all old medians; the saved half-gap pattern and this counterexample establish that its approximately 1,400 is not a valid current/full-step count.

Thus the plan/report claim at `T/plan.md:334-336` and slope report `:500-503` must not be used to size Item 5/C. No documentation was changed in this review.

### 2. FULL-graph attention gaps are already in step5_layer_e2e

For this actual decode configuration, `step5_layer_e2e` is the inclusive **attention block**, excluding TP all-reduce; it is not an entire transformer-layer/forward table.

- `R/frontier/execution_time_predictor/step5.py:39-47`: FULL and PIECEWISE select `CUDA_EVENT` and the `mean` statistic. Eager/none selects `KERNEL_ONLY` and `median`.
- `R/frontier/execution_time_predictor/step5_cost.py:317-381`: select that measurement family, predict the inclusive root duration and count, and retain both in `OperatorCost`.
- `R/frontier/execution_time_predictor/kernel_gap.py:195-205`: an attention `CUDA_EVENT`/`DEVICE_EVENT` count contributes zero additional proxy gap. This avoids charging its internal idle twice. KERNEL_ONLY attention would instead pay a separate gap.
- `R/frontier/execution_time_predictor/sklearn_execution_time_predictor.py:7547-7563`: the root count/measurement type propagate to the layer; outside-root normalization retains its separate owner.
- `P/step5_attention.csv`, logical CSV records 16/17 and 96/97: FULL, batch 16, no padding, CUDA_EVENT, `native_attention_layer_without_tp_allreduce`, SWA count 9 and sparse-GQA count 11. The options file `/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_h200_64_host.json` selects this file as well as the kernel-only file. The latter contains only six eager rows, not the real FULL decode rows.

The nominal matching attention profile scope contains `69 × 9 + 23 × 11 = 874` kernels whose internal event latency is already priced. Consequently, **4,398 minus 2,654 is not 1,744 missing gap charges**. The native sample has an additional SWA prepare kernel, discussed below; 874 is a profile-scope count, not a claim of exact native identity.

### 3. Layer operator counts are consumed; stage-boundary counts have a small separate defect

`kernel_gap.py:95-125` trains paired counts from the same rows as durations. `:157-180` records them by operator; repeated lookups replace the same launch, while `:143-155` supports additional launches. `sklearn_moe_execution_time_predictor.py:135-207` uses that ordinary prediction path for Step FFN rows and retains duration/count evidence. `execution_time.py:535-574` consumes phase operators and raises if any MoE operator count has no phase owner. The table above reconciles the actual consumed counts; there is no evidence of a general loss of hundreds of available per-layer counts.

Actual EP32 b16 rows in `P/moe_kernel_only.csv` have router/top-k/shuffle/grouped counts `1/1/4/12` for FP8 and `1/1/4/6` for BF16; routing is `standard_fused_topk`. Their native classes are `TritonOrDeepGemmExperts` and `TritonExperts`. These counts are fully present in the actual phase charges.

**Small exception:** `sklearn_moe_execution_time_predictor.py:1538-1559` predicts input-cast/final-residual counts in a separate stage owner. `R/frontier/entities/stage_execution_time.py:350-374` adds their durations but no stage-owner gap; layer block times supply the gap total. Both profiles have count 1. The 208-count stage breakdown contains neither boundary count. Static evidence therefore identifies **two omitted stage-boundary gap charges**, only **0.000859745 ms** at this proxy. This is separate from the alleged thousand-count deficit; no runtime correction was made.

### 4. Real routing scope mismatch and duplicate shuffling explain most of the remaining count arithmetic

Native evidence: `/data/ycfeng/tmp/d31_item5_collective_20261029/native_kernel_counts.json`, dp0/tp0, first nine-request step; the retained trace sample is `/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t036_dp0.json.gz`, rank entry dp0/tp0, step 0. Only selected sequences/counts were inspected; no critical-path attribution was rerun.

The native routing sequence after each of 88 router GEMMs is:

| Scope | Native events/layer | Existing profile events/layer |
| --- | ---: | ---: |
| Position IDs/weights: integer multiply, arange, add, remainder, gather, sigmoid, sum, divide, scale, ID cast | 10 | 1 fused top-k |
| Padding: two copy kernels and two masked fills | 4 | 0 in the current top-k row |
| Separate shuffle in addition to the complete routed-expert implementation | 0 | 4 |

Source: `N/vllm/model_executor/layers/fused_moe/router/routing_simulator_router.py:254-260` implements the ten-operation position calculation; `:403-406` applies the two out-of-place masks. The trace has ten matching kernel-name families × 88, 176 masked fills and the 176 associated copy kernels. Of 177 `memcpy32_post` events, the extra one is outside these 88 routing sequences; do not assign all copies to routing. The old “14 routing kernels” describes the broader routing-plus-padding scope, not just `PositionCyclicRouting.route_tokens`.

The scope difference is **+88 × (14−1) = +1,144 events**, including **+792** in the strict position calculation and **+352** in padding. This is a real mismatch between current `standard_fused_topk` rows and native position routing, not an unused count-column bug. The existing source already has a native position-routing profiling path (`R/frontier/profiling/moe/moe_impl.py:294-315`); use it when the ordered correction is reached.

Shuffling is charged despite complete native routed-expert rows: `sklearn_moe_execution_time_predictor.py:1312-1324` calls both; `R/frontier/profiling/moe/moe_vllm_kernel.py:918-963` times `NativeRoutedExperts.apply`, whose finalized scope is in `R/frontier/profiling/moe/fp8_block_experts.py:182-208`. `moe_impl.py:462-471` defines a separate alignment/reordering path. Retained `O/../kmap/profile_gg_job04.txt:1-14,29-42` shows FP8 quantization, expert counting/scatter, GEMMs, activation and gather already inside 12 events; `O/../kmap/profile_shuffle_dec03.txt` shows the separate four-event shuffle. Native FP8 uses its own expert scatter; BF16 includes its alignment. There is no additional four-event shuffle to add to either complete native path.

For the current sample that extra shuffle is **0.743193463 ms plus 352 proxy gaps = 0.894508634 ms**. The old approximate 0.65 ms was a different DP2 sample. Removing the duplicated duration while still recording its count would leave a further gap error; duration and count ownership must change together.

Illustrative count reconciliation, not a predictor formula:

`2654 explicit + 874 attention profile scope + 1144 routing/padding mismatch − 352 duplicate shuffle = 4320`, versus the retained native 4398: **78 events remain to reconcile**.

- **69** match native `flash::prepare_varlen_num_blocks_kernel` (once per SWA layer). It is absent from the inspected matching FULL SWA profile kernel-name list; native SWA has 10 events where that profile has 9. This is attention implementation/scope evidence, not justification to add a proxy to all attention kernels. Its actual latency impact needs an operator-scope check/profile.
- **9** are a small remaining boundary/count-scope residual, not certified missing predictor events. Two stage-boundary counts above are a known contributor. The native total also includes one `gpu_memcpy` DtoD event, so “4398 kernels” is not strictly a homogeneous kernel-only count. No new broad native census is needed to decide Item 5.

The routing/shuffling **net proxy-only** arithmetic is 792 × proxy = **0.340459134 ms**. This is neither a measured correction nor permission to insert that constant. It shows why the old approximately 2.4 ms idle deficit cannot be equated with a blanket missing-kernel multiplier; real component durations, event-inclusive gaps and collective boundaries must stay separate.

### 5. Collective counts mostly exist; their timing scope remains unresolved

The retained native categories contain 273 TP all-reduces and 177 gather/scatter kernels: 89 AllGather (88 DP dispatch plus terminal TP logits gather) and 88 ReduceScatter. The current explicit formula already contains **272 TP + 176 DP** collective counts; the two terminal/embedding differences are boundary scope, not hundreds of missing collective calls. TP and DP groups must not be conflated.

`R/frontier/operators/spec.py:190-191` supplies one kernel per ordinary collective spec. `execution_time.py:550-567` adds that count when priced and puts dispatch/combine gaps in pre_dispatch/routed_compute. The exemption for `CommunicationOperatorTimes.costs` applies to explicit finite physical-scope costs, not merely to choosing `MeasuredCCBackend`; this sample demonstrably still charges the ordinary collective gaps.

The historical collective producer captures five calls (`R/frontier/profiling/collectives/vllm_collective_benchmark.py:487-506`) and divides CUDA-event begin/end time by five (`:508-525`). Its statistic is median of repeat maxima over ranks (`:192-219`), consumed through the measured backend (`R/frontier/cc_backend/backends/measured_cc_backend.py:135-191`). This includes timing boundaries/any internal gaps inside that replay; it is not a kernel-busy-only measurement. It neither proves nor disproves coverage of native idle immediately before a collective. Do not add that observed idle, rank waits, or five-call graph boundary overhead again as a per-collective constant. Existing Item 5 design explicitly leaves these distinctions to the collective experiment.

## Minimum next action

1. In the main thread's Item 5 analysis, replace the approximately 1,400 premise with the verified 2,654 explicit count breakdown and event-inclusive attention ownership. For any diagnostic step association, require its 88 waves; reuse the existing replica/time-window join. This review authorizes no repo edit.
2. Keep the current collective RCA/analysis first. Its eventual evidence must separate kernel duration, internal gaps, graph entry/exit and peer waits; a failed experiment provides no candidate price. Do not start the deferred Item 2b implementation from this review.
3. When a shared Item 5/2b correction is designed, keep it to source-bound routing/padding rows, removing the extra shuffle duration AND count for complete native-expert rows, and the small stage-owner gap correction. Check the one SWA prepare scope if an unexplained attention error remains. Use existing producers and ownership mechanisms; admit actual rows only under D31.5 CV ≤5%. No count scaling, residual constant, whole-step table, registry redesign or expanded native qualification. Rerun the relevant scenario/G only after the concrete correction's review and required checks.

## Verification and limits

- Local Python 3.10.6, standard-library CSV/JSON inspection; each heavy read used `timeout 60s bash -c 'ulimit -v 31457280; python3 ...'`. No arrays were dumped. The old Frontier join check streamed only through the selected step plus 0.1 simulated seconds (544,309,202 bytes); it did not load the 1.98 GB ledger into memory or rerun simulation.
- Arithmetic assertions PASS: all four current gap owners agree with the count breakdown within 1e-7 ms; EP32 b16 profile counts agree; total is 2654. Old-run step-window check PASS: 88 waves and the same explicit total; old source-ID association FAILS as a complete-step diagnostic (zero waves on the checked step).
- Source review covers the four requested predictor/entity files plus the immediate training, stage aggregation, profiling and native routing owners. The stage-boundary defect is source/arithmetic evidence, not a new executable regression test. CSV record numbers are logical records because cells can contain structured metadata.
- Native counts are one retained dp0/tp0 nine-request sample, not the 50-group critical path or all ranks. Profile kernel names and native implementation differ for SWA. The 78-event arithmetic remainder does not establish an exact universal missing-count total, and no count subtraction establishes a latency correction or closes E2E accuracy.
- D31/Item 5 requirements and ordered dependency were reread before closing. `check-progress` self-check: this evidence review is complete; main Item 5 correction/G, Item 4 and remaining Item 2b stay TODO. D1–D7 CLEAR for this review. S5: the old count and gap conclusions in plan/report are stale relative to the saved/current evidence; recommend updating those claims in the main task, with no other spec/ticket correction identified. User's read-only scope precludes changing those documents here.
