# Task: Post-option-4 device-body budget and operator-ownership audit for the G topology (CPU only)

## Goal

After option 4 (last-entry collective prices, `e7544abe`), Frontier's G (`h200_64`, decode DP4/TP8/EP32) TPOT is 16.4% below native, and E fails TPOT p50 and E2E p50 at 0.1. The current explanation in the option-4 test report section 6 is wrong: it counts some intervals twice and omits a block (review finding F001).

Produce one consistent, non-overlapping per-step device-body budget at current prices for the two traced native load windows (t036 vs Frontier 9 requests, t048 vs Frontier 13 requests). Then audit who owns each remaining candidate difference, so that YC can decide which differences, if any, justify a price correction. This is a diagnostic. It changes no timing model, no source and no profile value.

The agreed scope is in two Codex review reports; read both completely before starting:

- Round 1, findings F001–F003 and its section 5: `task_memory/task_2026-10-15_step5_preview_h800/codex-review-5e55d340-ea84-46b7-b835-7cfcd3b1abfd/review.md`.
- Round 2, refinements R1–R5 (request `codex_review_request_ge10_round2.md`), amendment F004 and the R4 bounds in its section 2: `task_memory/task_2026-10-15_step5_preview_h800/codex-review-8e619d45-d008-4b90-af25-c580d2128375/review.md`.

### Acceptance

1. **Observed ledger.** The ge10 decode curve (below) is attributed at 9 and 13 requests with the existing follow-up-2 scripts. Its per-term change against the ge08 curve matches the fixed-footprint repricing within 0.01 ms per term, or each difference is explained. The repricing values are TP all-reduce −1.248154, dispatch −0.665318, combine −1.398144 and total −3.311616 ms.
2. **Closure.** Each complete device-body partition (non-MoE classes, dispatch block, expert phase plus combine, native tail and unmatched Frontier terms) closes within 0.01 ms. Rounding and unmatched terms are stated explicitly.
3. **No double counting.**
   - Each collective price change is applied once.
   - Expert phase plus combine is kept as one block until its ownership is reconciled.
   - The native expert-phase peer wait is not added on top of Frontier's routed maximum.
   - The layer-0 pause and TP exit skew are counted once.
4. **Ownership.** Each inspected operator or collective gets three items: its native caller (file:line in the retained image source), whether the profile includes or excludes it, and its Frontier owner (predictor operator or CC term). An absent mapping stays "unresolved" when another scope may already price it. The audit covers:
   - FP8 dispatch quantization (+0.20 ms);
   - attention `prepare_varlen_num_blocks_kernel` and the attention timing basis (+0.42 / +0.36 ms);
   - kernel-gap count and the Qwen3-235B proxy, including the attention-gap suppression at `frontier/execution_time_predictor/kernel_gap.py:195-198`;
   - the small non-MoE items;
   - the transport differences: dispatch about +0.96 / +1.13, combine about +0.73 / +0.66, and TP about −0.20 ms. For each, check whether native serving and the collective benchmark match in payload bytes per rank, dtype, group size, graph mode, routing or token distribution (native uses `position_cyclic`) and estimator (native transport after the last entry vs the benchmark's last-entry median).
5. **Classification.** Each candidate is assigned to exactly one of:
   - (a) residual under YC's principle;
   - (b) a difference specific to the native benchmark;
   - (c) a confirmed payload- or configuration-determined price error;
   - unresolved.

   Each row gives its size at t036 / t048, its evidence, and whether pricing it would need YC's approval (new modeling, a profile-value change or re-collection).
6. **Decision table under the R4 bounds.**
   - Label it exactly as a hypothetical sensitivity analysis: no candidate price is approved, implemented or admitted, and it is not a simulated result or a calibration PASS.
   - Show the measured ge10 baseline separately, and keep signed changes.
   - Include only (c) candidates whose ownership and timing basis are established.
   - State the workload-weighting and scheduling assumptions. Do not transfer DP4 window gaps to E (DP2) without evidence.
   - Note that E's TPOT mean already passes and that its failures are p50 metrics.
   - Where support is missing, report the projection as unverified.
7. **Limits stay visible.** The two-window body budget is not forced to equal the workload-wide G TPOT gap (10.033577 ms). Traced and event-time differences and residual uncertainty are stated.
8. **Nothing outside scope.** No change under `frontier/`, `data/`, profile CSVs or any existing task record. No routing switch, no rank-specific term, no new measurement, no GPU operation.

## Approach

- **YC's modeling principle** (`requirements.md`, the paragraph beginning "Follow-up, 2026-11-03: I reported the decomposition"):
  - A collective with the same payload costs the same on every rank.
  - Gaps from hardware or cluster instability, or found only by fine-grained trace or root-cause analysis, stay recorded residuals and are not modeled. Examples are entry skew, the slowest of N equal ranks, rare stalls, exit skew and layer-0 arrival.
  - The model must extend to other scales and models.
- **Earlier evidence to reuse; do not rebuild it:**
  - Follow-up 2 (non-MoE class reconciliation): `test_report_2026-11-03_nonmoe_device_time.md`, with scripts in `evidence/d31_13_nonmoe_device_time/` and outputs in `/data/ycfeng/tmp/d31_13_nonmoe/`. The native outputs `native/blocks_t0{36,48}.json` and `native/tp_ar_t0{36,48}.json`, and `attention_compare.json`, are unchanged native-side inputs.
  - Follow-up 3 (dispatch split): `test_report_2026-11-03_dispatch_sync_decomposition.md`, with scripts and outputs in `evidence/d31_13_dispatch_sync/`.
  - The DP4 wait decomposition: `test_report_2026-11-02_dp4_dp_wait_decomposition.md`.
  - Option 4 and the payload rows: `test_report_2026-11-03_option4_collective_prices.md`.
  - The principle review: `review_2026-11-03_uniform_collective_principle.md`.
  - Native traces: `/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}.json.gz`.
  - Retained native vLLM source: `T/native_pd_20261020/image_source/` and `T/step5_comm_20261020/image_source/`.
  - Profiles: `/data/ycfeng/tmp/step5_d31_profiles_20261026/merged04/`.
  - Collective benchmark: `frontier/profiling/collectives/vllm_collective_benchmark.py`, with raw records and summaries listed in the option-4 report section 5.
  - Here `T` = `task_memory/task_2026-10-15_step5_preview_h800/`.
- **The ge10 decode curve is already running; the lead launched it.** Do not relaunch, stop or modify it.
  - Output: `O=/data/ycfeng/tmp/d31_13_post_option4_budget/curve_ge10`. Runner: `evidence/d31_13_post_option4_budget/run_curve_ge10.sh` (frozen `/data/ycfeng/Frontier/.worktrees/step5-d31-13-payload` at `e7544abe`). Preflight: `$O/preflight.txt`.
  - It was launched 2026-11-03T18:01:54Z and is expected to take about 67 minutes. `$O/exit` appears when it ends.
  - Metrics: `$O/metrics/stepfun_ai_step_5_preview/online_serving/curve_ge10/`. The ge08 counterpart is `/data/ycfeng/tmp/d31_13_nonmoe/curve_ge08/`, attributed in `/data/ycfeng/tmp/d31_13_nonmoe/frontier_steps.json`.
  - Do the ownership and transport audit first, while the curve runs. Run the attribution after `$O/exit` reads 0. If it reads anything else, report the failure with `$O/run.log` evidence and finish the curve-independent parts.
- The fixed-footprint repricing in round 1 used the current DP4 backend lookups on the ge08 padded-16-token footprint. Reproduce it in a script so the observed-versus-repriced check is recorded.
- The routing decision stays: Frontier uses `balanced` routing, and the native `position_cyclic` routing-kernel difference (about 0.72 ms, about 1.1 ms in total) is recorded as a benchmark difference with no code change (`requirements.md`, around lines 1571–1576).

## Scope and context

- Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`, branch `feat/step5-preview`, HEAD `afbe6d13`. Task records: `T/requirements.md`, `T/plan.md`, `T/progress.md`.
- Writable:
  - New diagnostic scripts and small outputs (JSON or text, under about 50 MB in total) go in `T/evidence/d31_13_post_option4_budget/`. Reuse or import the follow-up-2 and follow-up-3 scripts instead of copying their logic. If one needs a parameter, add it with the existing behavior as the default.
  - One new report: `T/test_report_2026-11-03_post_option4_budget.md`. It starts with a `Modification History` table and records exact commands, environment, expected and actual values, PASS/FAIL, and the limits. It distinguishes observations from inferences.
  - Large scratch goes in your private `/tmp`.
- Preserve:
  - Do not edit `requirements.md`, `plan.md`, `progress.md`, the existing test reports or the review files; the lead updates them and rewrites section 6 of the option-4 report.
  - Do not touch `task_memory/task_2026-10-22_step5_position_routing/*`, `.pi/`, `.cortexkit/` or `tests/integration/step5_pd/attention_census.py`.
  - The frozen worktrees `step5-d31-13-payload`, `step5-d31-13-option4` and `step5-d31-11a-verify` are read only.
  - No Git commits; the lead commits.
- Environment:
  - Simulator and attribution scripts: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` with `PYTHONPATH` set to the source being read.
  - Tests: `/data/ycfeng/envs/frontier-py310/bin/python`.
  - Collective summaries: `/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python`.
  - Use `PYTHONDONTWRITEBYTECODE=1` and a `timeout` on long commands.

## Expected return

- Report language: English.
- Return:
  - the changed and new paths;
  - the budget tables;
  - the observed-versus-repriced check;
  - the ownership and classification table, with file:line evidence;
  - the decision table under the R4 bounds;
  - the checks run, with expected and actual results;
  - anything left unresolved, with the evidence that would settle it and whether it needs YC's approval.
