# Design: P1 decode-shaped DP collective measurement (D31.13)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-02 | First version for review: native-ordered decode sequence, in-graph timing, critical-rail statistic, admission, candidate table and G/E rerun plan. |
| 2026-11-02 | Second version after Codex review `3fe2c025` (changes_required, F001–F005): complete ten-call configuration (F004); critical-rank rule stated as an approximation with a measured bound (F002); per-call attribution check against profiled event-free replays and a stronger timing preflight (F001); predeclared disposition for gap-schedule sensitivity, plus expert-gap variants (F003); FP8/BF16-weighted step delta (F005); numerical output check; lookup scope and width-coverage wording. |

## 1. Purpose

YC approved P1 on 2026-11-02 (`requirements.md`, D31.13). The G TPOT gap (Frontier −11.5% on `h200_64`) points at the DP dispatch and combine collectives inside native decode. Frontier prices them from the existing five-call graph statistic, which is lower than what native decode pays. P1 measures these two collectives inside a GPU replay that has the native decode order and compute gaps, on DP4 (32 H200) and DP2 (16 H200). The result can enter Frontier only through the existing measured-collective `summary.csv` format; the Simulator core does not change (D31.10). Admission stays CV ≤ 5% (D31.5).

## 2. Evidence that shapes the design

Source: the Item 5 native DP4 device traces (`/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}_dp{0..3}.json.gz`, 32 ranks, 1,744 decode-only rank steps, 9–13 requests per engine, CUDA graph size 16). Scripts and outputs: `evidence/d31_13_p1_decode_sequence/`.

1. **Native order.** Every decode step has the same 450 collective kernels: 9 TP all-reduces (embedding and dense layers), then 88 × [DP dispatch all-gather, DP combine reduce-scatter, TP all-reduce, TP all-reduce, TP all-reduce], then the TP logits all-gather. This matches the complete benchmark plan: 273 TP all-reduces, 85 FP8 + 3 BF16 dispatches, 88 combines, 1 logits all-gather. Codex rebuilt the template from the eight traces and got the identical JSON (review §2, point 1).
2. **Native gaps** (median device time before each kernel, layer median): 37 µs before dispatch, 107 µs between dispatch and combine (routed experts), 0 µs between combine and the next TP all-reduce (it starts 1.6 µs early), 51 µs or 84 µs before the second TP all-reduce (alternates by layer), 15 µs before the third. Sum of all gaps: 20.0 ms per step.
3. **Per-rank durations already match the five-call benchmark.** Mid-layer per-rank median: dispatch 176 µs, combine 148 µs. Existing table at b16: 173 µs and 143 µs.
4. **The excess is in the layer coupling.** The TP all-reduce right after combine waits for all 8 local ranks, each on a different DP rail. Its mean duration is 70 µs (median 31 µs) against about 7.5 µs without waiting. Each layer therefore pays the slowest of the 8 rails. The native critical-path table (Item 5) selects, at every TP barrier, the last local rank to start the TP kernel; that gives dispatch 217 µs and combine 176 µs per call including waits (19.13 ms and 15.52 ms per step, 36 s window).
5. **Parts of the native excess are outside a collective price:**
   - The first dispatch of every step absorbs the step-start difference between the 4 DP engines (host scheduling): mean 1,167 µs against 176 µs, about 1.0 ms per step.
   - Routed-expert compute differs by EP rank under `position_cyclic` routing (gap p10–p90 87–137 µs). A slow rank delays its peers' combine; this wait appears inside native combine.
   - P1 replays with equal compute on every rank and an aligned start, so it measures the communication part only: collective time in decode order, including the rail coupling caused by the collectives themselves. Host skew and compute imbalance stay outside P1 and are reported as remaining budget.

Native lane widths over formal decode time (`lane_width_histogram.json`): G b16 56%, b8 16%, b24 13%, b1–b4 14%; E b32 47%, b24 21%, b16 17%, b8 8%, b1–b4 7%. These are estimates from `ceil(global live requests / DP)` rounded up to the capture size, not measured per-engine batch descriptors. They set the width priorities only.

## 3. Measurement design

### 3.1 Sequence template (data, not code)

`decode_sequence_template_dp4_b16.json` lists the 450 native positions in order. Each position has an operation class (`tp_all_reduce`, `dp_dispatch`, `dp_combine`, `tp_logits_all_gather`) and the native median gap before it. Position 0 has gap 0 (its native gap is host work and skew, not compute). Negative medians become 0. Built by `build_sequence_template.py` from the traces above; the same template serves DP4 and DP2 and every width (limitation in §8; sensitivity disposition in §4).

### 3.2 Building the replay from the complete plan

The benchmark reads the template and maps positions to the calls planned by `forward_collectives` for the scenario. `native_call_names` filters the plan (`vllm_forward_collectives.py:330–339`), so the configuration must list **all ten** Step-5 calls; the Item 5 list of four calls yields only 92 TP all-reduces and no logits call and cannot build the sequence (review F004):

`embedding_all_reduce`, `attention_all_reduce`, `dense_down_proj_all_reduce`, `shared_expert_down_proj_all_reduce`, `moe_dispatch_all_gatherv_fp8`, `moe_dispatch_all_gatherv_bf16`, `moe_combine_reduce_scatterv` (native into-output entry point), `routed_expert_all_reduce`, `logits_all_gather`, `dp_batch_sync_all_reduce`.

Mapping:

- `dp_dispatch` number k uses the FP8 call when the model's k-th MoE layer is in `fp8_moe_layers`, else the BF16 call.
- `dp_combine` uses the combine call; `tp_logits_all_gather` the logits call.
- `tp_all_reduce` uses one TP all-reduce call. All planned TP all-reduce calls have identical bytes; the benchmark checks this and fails otherwise.
- `dp_batch_sync_all_reduce` is a host (gloo) call outside the device sequence; it runs only in the per-call control.
- Fail fast when position counts differ from the planned `calls_per_forward` (TP all-reduce total 273, FP8 dispatch 85, BF16 dispatch 3, combine 88, logits 1), when a combine position is not followed directly by a TP all-reduce, when any rank does not take part in every call, or when the scenario is not a uniform-row CUDA graph scenario.

Each gap becomes one `torch.cuda._sleep` kernel of `gap × spin_scale` µs (the gap before a combine additionally × `expert_gap_scale`, default 1.0), converted with the runner's existing cycles-per-µs calibration; a zero gap adds no kernel. The whole forward is captured once per case in one CUDA graph inside vLLM's global `parallel_state.graph_capture(device)`, the context the native model runner uses (TP, PP and DP groups; review §2, point 2). Each call keeps one set of buffers, reused by every layer, as native does.

### 3.3 Three graph variants per case

| Variant | Content | Use |
| --- | --- | --- |
| `timed` | Full sequence plus in-graph timing events | Per-layer, per-rank statistics (30 replays × 3 passes) |
| `plain` | Full sequence, no in-graph events | Event-free total; profiled replays for the attribution check (§3.5) |
| `spin_only` | Same sleeps, no collectives | Compute-only total; `plain − spin_only` is the event-free collective total |

In-graph events are `torch.cuda.Event(enable_timing=True, external=True)` recorded during capture (event record nodes). Per MoE layer, six events on each rank: `ref` (after the previous TP all-reduce, before the dispatch gap), `a0`/`a1` (dispatch start/end), `r0`/`r1` (combine start/end), `t1` (end of the TP all-reduce after combine). That is 528 events per rank per replay.

**Preflight (inside the job, before any case; review F001).** The job stops with an error, with no fallback timing path, unless all hold:

1. `torch.cuda.Event` of the image accepts `external=True`.
2. A small graph `[e0, sleep S, e1]` (S = 500 µs) is replayed 5 times through the same path as the cases: outer begin event, an extra sleep D outside the graph (D = 0.2, 0.5, 1, 2, 4 ms, one per replay), `graph.replay()`, outer end event.
3. Every offset read relative to the outer begin event is finite, and begin ≤ e0 ≤ e1 ≤ end on every replay.
4. `e1 − e0` equals S within 1%, and `e0` moves with D: the change of `e0` between replays equals the change of D within 1% + 5 µs. This shows that captured timestamps are refreshed on each replay and that outer-relative reads are correct.

### 3.4 Replay timing

Each replay reuses the existing queued pattern of `gpu_repeat`: CPU barrier over the instance, device all-reduce to align the start, a GPU sleep longer than the measured enqueue time, outer begin event, `graph.replay()`, outer end event. After the end event completes, each rank reads all in-graph offsets relative to its own begin event. Only intervals on one rank's clock are used; no cross-rank clock comparison.

### 3.5 Profiled event-free replays (attribution reference; review F001, F002)

After the timed passes, each spin-1.0 case runs 5 `plain` replays under `torch.profiler` (CUDA activity) on every rank. Kernel timestamps are recorded as absolute profiler nanoseconds (kineto `start_ns`/`end_ns`, not the per-process relative `time_range` of the existing kernel-timeline export), so the 8 ranks of one node, which form one TP group, share one host-based clock; the native traces and the native critical-path analyzer use the same kind of clock. From this timeline the analyzer computes for every TP group and MoE layer:

- per rank: dispatch and combine call spans (first to last kernel of the call), `ref` = end of the previous TP all-reduce kernel;
- the critical rank by the P1 rule (§3.7) and by the native analyzer rule (latest start of the TP all-reduce kernel after combine; `native_decode_critical_path.py:113–147`);
- dispatch and combine on the critical rank, raw and clipped to the TP start (the native analyzer's overlap-free accounting).

The profiled replays are exported in the compact per-rank kernel format that `native_decode_critical_path.py` reads (`[{dp, tp, steps: [{ts, context, decode, kernels}]}]`, one step per replay), and the existing analyzer also runs on them. Its per-step phases (clipped, with wait estimates) are therefore computed by the same code that produced the native 217/176 µs, and link the replay to the native numbers.

The 5 profiled replays also give a profiled total, compared with the unprofiled `plain` total.

### 3.6 Cases and run settings

- Widths: DP4 b1, b2, b4, b8, b16, b24, b32; DP2 b1, b2, b4, b8, b16, b24, b32 (uniform rows, `cuda_graph=true`, all 8 DP rails active). b24 is new; the current tables interpolate it.
- Spin scale 1.0 for every width.
- Gap-schedule sensitivity at DP4 b16 and DP2 b32 (the dominant widths), 4 variants each: all gaps × 0.5 and × 2.0 (`spin_scale`); expert gap (before combine) only × 0.5 and × 2.0 (`expert_gap_scale`). The expert gap is the gap that grows most with width.
- Settings: 3 warm-up replays, 30 measured replays, 3 passes, case order shuffled per pass with the existing `pass_order`.
- Same-allocation control: the existing per-call plan (all ten calls, the same widths, five calls per repeat) runs first in the same job, so the five-call and sequence values come from the same nodes.
- Numerical check: after the profiled replays, each spin-1.0 case fills every call's input with rank-dependent finite values and replays `plain` once. The last output of each call must equal the expected value: dispatch gather = rows of every DP rank in rank order; combine = sum over the DP group; TP all-reduce = sum over the TP group; logits gather = rows of every TP rank. Tolerance: exact for gathers, BF16 relative 1e-2 for sums.

### 3.7 Statistics

For replay r, rank k, MoE layer l:

- dispatch = a1 − a0; combine = r1 − r0; arrival = r1 − ref; TP wait after combine = t1 − r1.
- Critical rank (P1 rule): within each TP group n (one DP rank) and layer l, the rank k* with the largest arrival. This is an **approximation** of the native rule, which picks the latest TP kernel start on a shared clock; P1 has no cross-rank clock in the timed variant and uses `ref`, the end of the previous TP all-reduce, as the common reference. On the native traces the two rules pick a different rank in 1.6–2.2% of layers, `ref` spread is p50 0.66 µs and max 1.9 µs, and the selected dispatch + combine changes by +0.037 µs and −0.022 µs per layer on average (Codex review F002, `native_rule_result.json`). Admission check A6 bounds the difference on the replay itself.
- Exported durations are raw: dispatch a1 − a0, combine r1 − r0. Native TP starts 1.6 µs before combine ends; the timed variant's `r1` event node removes that overlap. The native analyzer clips combine to the TP start; raw minus clipped combine on the native traces is 1.66–1.69 µs. The report gives both.
- Per replay and call: the mean over TP groups of the mean over the call's layers of the critical rank's duration. FP8 dispatch uses the 85 FP8 layers, BF16 dispatch the 3 BF16 layers, combine all 88. The mean over layers keeps the per-call sum of one replay.
- Per pass row: median, mean, sample std, min, max, p10, p90 over the 30 replays; CV = std / mean.
- Diagnostics (not exported to the candidate): rank-mean dispatch and combine, TP wait after combine (all ranks and critical ranks), first-layer values, measured sleep segments ([ref, a0] and [a1, r0], which hold only a sleep kernel) against programmed sleep, and per-call TP all-reduce duration on critical ranks.
- Native counterpart for the DP4 b16 comparison: the native traces evaluated with the P1 rule and raw durations (CPU script, before the GPU run), next to the native analyzer values 217/176 µs.

### 3.8 Outputs

Written next to the existing outputs:

- `sequence_measurements.jsonl`: raw per case, variant, pass, replay and rank (outer total, in-graph offsets).
- `sequence_summary.csv`: one row per pass, case and exported call, in the `summary.csv` schema. `timing_domain=decode_sequence_critical_rail`, `cuda_graph=True`, `concurrent_dp_rails=8`, identity and byte fields from the existing `call_record`, plus `spin_scale`, `expert_gap_scale` and `cv` columns.
- `sequence_totals.csv`: per pass and case, median `timed`, `plain`, profiled `plain` and `spin_only` totals, event perturbation `timed/plain − 1`, event-free collective total, and the event-attributed DP total.
- `sequence_profiled.jsonl`: per case and profiled replay, the per-rank kernel timeline (names, start, end), the selected critical ranks by both rules and the per-call values.
- `sequence_checks.json`: preflight values and the numerical check result per case.

## 4. Admission (task analyzer, after the run)

A row set may enter a candidate table only when all hold. The analyzer is the only admission boundary: the measured backend does not read `cv` or `timing_domain` (`measured_cc_backend.py:140–186`).

1. **A1 CV:** every exported row (FP8 dispatch, BF16 dispatch, combine; spin 1.0; every width) has CV ≤ 5% in each of the 3 passes (D31.5).
2. **A2 whole-graph perturbation:** |timed/plain − 1| ≤ 2% for every case and pass, and |profiled plain/plain − 1| ≤ 2% for every spin-1.0 case.
3. **A3 kernel identity:** each profiled replay has 89 NCCL AllGather (88 dispatch + 1 logits), 88 NCCL ReduceScatter and 273 FlashInfer one-shot TP all-reduce kernels, with the native kernel names (`ncclDevKernel_AllGather_RING_LL`, `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL`, `allreduce_fusion_kernel_oneshot_lamport`).
4. **A4 runtime:** preflight passed, numerical check passed for every case, and the runtime identity (image digest, communicator selection) equals the Item 5 runs.
5. **A5 per-call attribution (review F001):** for every exported call and spin-1.0 case, |timed P1-rule median / profiled-plain P1-rule median − 1| ≤ 3%, both on raw durations. This catches in-graph events that move time into or out of a DP call even when the whole-graph total does not change (Codex's equal-total counterexample); the analyzer's unit test must reject that counterexample.
6. **A6 rule bound (review F002):** on the profiled replays, |P1-rule / native-rule − 1| ≤ 2% for every exported call and spin-1.0 case, both on raw durations.
7. **A7 gap-schedule sensitivity (review F003), predeclared disposition:** S = the largest |price(variant)/price(spin 1.0) − 1| over the 4 variants, 2 cases and 3 exported calls.
   - S ≤ 5%: the price does not depend on the gap schedule within a factor of two; the spin-1.0 rows are admitted for all widths.
   - S > 5%: the price depends on the schedule, and the only native schedule is DP4 b16. P1 admits no candidate, reports the dependence, and brings width-specific schedules to YC as a new decision.

Diagnostic comparisons, not gates: same-allocation five-call against sequence; DP4 b16 against the native counterpart (§3.7); clipped against raw combine; measured against programmed sleeps; event-free collective total against the event-attributed total.

Interpretation: if the sequence values lie between the five-call and the native values, the collectives' own rail coupling explains part of the native excess. If they equal the five-call values, this is a null result for the sleep-based proxy: it does not show that the remaining native excess is host skew or compute imbalance, because the proxy also leaves out native compute's memory traffic and TP fusion (§8). Either way, P1 reports the result; prices change only through A1–A7.

## 5. Use in Frontier

1. **Candidate table (task script, not source):** start from the current `step5_tp8_dp{4,2}/summary.csv`. For every curve key and byte size the sequence exports, drop every existing row at that key and size (this includes `graph_idle_b8`, whose padded rows pool with `graph_decode_b8`; `measured_cc_backend.py:208–214`). Append the sequence rows at spin 1.0. Rows above b32 stay unchanged (existing five-call values). The combine rows carry `op=reduce_scatterv_into_output` (the native entry point); the builder writes `op=reduce_scatterv`, the measured backend's key for the same ATTN_DP reduce-scatter curve (`measured_cc_backend.py:43–44`), and records the original entry point in `source`.
2. **Lookup scope:** scenario names do not select rows (`measured_cc_backend.py:163–186`). Every graph-mode, uniform-row DP dispatch/combine lookup at these sizes gets the new price: decode steps, graph-shaped dummy lanes and PIECEWISE steps alike. Eager and unequal-row curves, TP curves and logits pricing do not change. Codex confirmed 42 exact synthetic lookups (review §2, point 5).
3. **CPU checks:** `MeasuredCCBackend` loads both candidates; `describe_curves()` shows the new points; TP and eager DP curves are byte-identical to the current tables; non-monotone warnings are reviewed.
4. **G/E CPU reruns:** frozen source `604385e0`, the ge08 configuration, and the candidate table through `--measured_cc_backend_config_summary_csv_path` (no source edit). About 5.4 h (G) and 4 h (E), run in parallel. Direct component change per decode step at a fixed width: `85 × ΔFP8 dispatch + 3 × ΔBF16 dispatch + 88 × Δcombine` (review F005). The report gives this fixed-width delta for the dominant widths separately from the observed workload TPOT change, which also depends on the widths reached and scheduler feedback.

## 6. Implementation scope

- Benchmark source: `frontier/profiling/collectives/` only. The sequence logic (template validation, mapping to planned calls, replay statistics) may live in a new module there; replay capture and timing reuse `CollectiveRunner`. `vllm_collective_benchmark.py` stays under 2,000 lines.
- Post-run analysis (CPU): a new admission analyzer and candidate-table builder under `tests/integration/step5_pd/`, next to `native_decode_critical_path.py`, which they reuse. They read the job outputs, apply A1–A7, and write the candidate tables and an admission JSON. No Simulator or backend source changes.
- Config: a new optional `decode_sequence` section in `benchmark.json` with `template` (path) and `cases` (list of `{scenario, spin_scale, expert_gap_scale}`; scenarios refer to `grid.scenarios`). Without it, behavior is unchanged. The section requires `grid.native_call_names` to hold all ten Step-5 calls.
- `--list-cases` also prints the sequence plan without CUDA: position counts per call, gap total per case. The stage check before the dry run asserts 7 widths × 2 geometries, the 8 sensitivity cases, counts 273/85/3/88/1 and ten distinct control calls.
- Unit tests in `tests/unit/`: template-to-plan mapping and its fail-fast checks with the real Step-5 model config (including the four-call Item 5 list, which must fail); critical-rank statistics on synthetic offsets with unequal references, near-tied arrivals and combine/TP overlap; the P1 and native rules on a synthetic profiled timeline; admission A5 rejecting the equal-total/changed-DP counterexample; A7 with low CV and a large sensitivity; sequence row schema. Existing `tests/unit/test_collective_benchmark_helpers.py`, `tests/unit/test_vllm_forward_collectives.py`, `tests/unit/test_measured_cc_backend.py` and `tests/unit/test_native_decode_critical_path.py` must keep passing.

## 7. GPU execution

- Fresh stages from a clean checkout of the implementation commit, following the Item 5 `d31_item5_collective04` and `queue01` templates, with the ten-call `native_call_names`: DP4 4 × 8 H200 and DP2 2 × 8 H200, non-preemptible, `step_main`, the Item 5 image digest, cloud output under `/mnt/codesign-exp/ycfeng/frontier/step5_comm/` with new names.
- Verify sources, run the stage check and the StepMind dry run, then submit both jobs once through ds4-exec after reading the RJob handbook. 48 H200 in total, within the 64 cap; no other GPU job of this task runs at the same time.
- Expected wall time about 20 minutes after start-up; timeout 2,400 s; about 32 GPU-hours at most. No automatic retry.

## 8. Limitations

- One gap schedule (DP4, b16, from native traces) serves all widths and DP2. Real gaps grow with width, and not uniformly. A7 tests uniform and expert-gap-only changes up to a factor of two; it does not test every per-operator pattern.
- Sleep kernels reproduce delay only, not the memory traffic, cache state or SM use of native compute. This can change collective timing and rail coupling, so it limits the DP result, not only the TP values.
- Equal compute on all ranks and an aligned start: host skew (about 1.0 ms per G step) and routed-expert imbalance are not measured by P1.
- In-graph events add nodes between kernels and remove the 1.6 µs early start of the TP all-reduce after combine. A2 bounds the whole-graph effect; A5 bounds the per-call effect against profiled event-free replays, which carry the profiler's own (small, A2-bounded) perturbation, as the native traces do.
- The critical-rank rule is an approximation of the native rule (§3.7), bounded by A6.
- The FlashInfer TP all-reduce in the benchmark uses fusion pattern 0 (plain all-reduce); native fuses residual and RMSNorm and may use programmatic dependent launch. This changes when the TP barrier starts and so also affects the rail coupling seen by the DP calls. TP values from the sequence stay diagnostic.
- Per-call means keep each call's sum within one replay; medians over replays and passes and the mean over TP groups do not guarantee a closed per-step sum. The report gives the per-step reconciliation (event-free collective total against the sum of attributed calls) before reading price changes as a TPOT budget.
- Width coverage comes from an estimate (§2), not from native per-engine batch descriptors or Frontier's queried shapes.
