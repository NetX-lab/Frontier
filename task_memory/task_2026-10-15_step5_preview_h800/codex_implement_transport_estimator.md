# Task: Compare native and benchmark collective transport under one common estimator (CPU only)

## Goal

The post-option-4 audit (`T/test_report_2026-11-03_post_option4_budget.md`, sections 4–7) left the transport differences unresolved. Native minus Frontier, per G decode step, for the traced native windows t036 / t048 against Frontier at 9 / 13 requests:

| Collective at DP4 b16 | Calls per step | Current price per call (µs) | Native − Frontier (ms per step) |
| --- | --- | --- | --- |
| FP8 dispatch (all_gatherv) | 85 | 165.334 | dispatch total +0.957058 / +1.138379 |
| BF16 dispatch (all_gatherv) | 3 | 133.645 | (inside the dispatch total) |
| Combine (reduce_scatterv) | 88 | 127.360 | +0.733936 / +0.664905 |
| Matched TP8 all-reduce (graph) | 272 | 7.6224 | −0.233363 / −0.235393 |

The two sides use different estimators:

- **Native transport:** the shortest DP-peer NCCL kernel duration per call, averaged over 8 rails, engines, layers and the window (follow-up 3).
- **Current price:** the CUDA-event time of a 5-call back-to-back graph replay divided by 5, taken from the shortest rank per group and repeat, then the median over repeats and pooled rows (`frontier/profiling/collectives/vllm_collective_benchmark.py:214-279,555-593`).

YC adopted a CPU-only comparison under one common estimator, using existing data only. The question to settle: is each difference

1. an estimator or timing-basis artifact,
2. a replay-context effect (5 back-to-back calls versus calls separated by compute, as in a decode step),
3. a native-versus-benchmark difference that remains under the same estimator and context, or
4. still unresolved?

From that, decide whether the current price statistic is a confirmed payload- or configuration-determined price error (category c) or not.

### Acceptance

1. **Like-for-like table (G, DP4 b16).** For each of the four collectives, show per call:
   - native transport in each window;
   - the same estimator applied to every benchmark source that supports it;
   - the current price;
   - per-step differences scaled by the call counts above.

   Report each source's sample count and spread (median, mean, p10/p90 or similar) next to its central value.
2. **Split that closes.** Split each current difference into an estimator part, a replay-context part and a remaining same-estimator part. Each split closes within 0.01 ms per step, or the reason it cannot is stated with evidence.
3. **Classification.** Each part gets exactly one category under YC's principle (`requirements.md`, paragraph beginning "Follow-up, 2026-11-03: I reported the decomposition"):
   - (a) residual;
   - (b) a difference specific to the native benchmark;
   - (c) a confirmed payload- or configuration-determined price error;
   - unresolved.

   A part is (c) only if it is deterministic: reproducible across passes, repeats, ranks and rails; following payload or configuration rather than rare events; and present at DP2 too when DP2 data exist. For a (c) part, give a candidate corrected price per call, its source rows and the statistic used, and state the admission limits of that source.
4. **E (DP2).** Apply the same comparison at E's padded width, using native E traces from a load window that matches E's typical decode load and the P1 DP2 data. Do not transfer DP4 numbers to DP2. If E cannot be assessed, say why.
5. **Decision table under the R4 bounds**, only if a (c) candidate exists.
   - Label it exactly: "Hypothetical sensitivity analysis for YC's decision. No candidate price is approved, implemented, or admitted. It is not a simulated result or a calibration PASS."
   - Show the measured ge10 baselines separately and keep signs. The baselines are:
     - G TPOT mean −16.38%;
     - E TPOT mean −9.51% (passes);
     - E TPOT p50 −10.48% and E2E p50 −10.27% (both fail at 0.1).
   - State the workload-weighting assumption.
   - Mark every nonzero projection UNVERIFIED unless it is backed by a simulation, which this task must not run.
6. **Nothing outside scope.** No change under `frontier/`, `data/`, profile CSVs or any existing task record. No GPU operation, new measurement, price change, routing change or new modeling term.

## Approach

- **YC's principle.**
  - A collective with the same payload costs the same on every rank.
  - Gaps from hardware or cluster instability, or found only by fine-grained trace or root-cause analysis, stay recorded residuals and are not modeled. Examples are entry skew, the slowest of N, rare stalls, exit skew and layer-0 arrival.
  - The model must extend to other scales and models.
- **The price statistic was chosen by YC (option 4, last-entry).** This task tests whether that statistic, as measured, matches the native per-call cost at the same payload. It does not reopen the choice of statistic.
- **Existing evidence to reuse; do not rebuild it:**
  - Follow-up 3:
    - `T/test_report_2026-11-03_dispatch_sync_decomposition.md`;
    - scripts in `T/evidence/d31_13_dispatch_sync/`, including `dispatch_rail_structure.py`;
    - outputs `/data/ycfeng/tmp/d31_13_dispatch/rails_{t036,t048,p1,p1_dp2}.json`. These already apply the shortest-peer estimator to the native windows and to the P1 sequence replays at DP4 and DP2.
  - The post-option-4 audit:
    - scripts and outputs in `T/evidence/d31_13_post_option4_budget/`;
    - section 6 covers geometry, dtype, rail concurrency and the estimator.
  - The original price data, `/data/ycfeng/tmp/step5_d31_comm_20261026/downloads/d31_h200_s1_20261026_01/artifacts/collectives/`:
    - `measurements.jsonl` holds per-rank, per-repeat CUDA-event call times (`per_rank_call_us`) for graph_decode_b16 with 8 concurrent DP rails, 3 passes × 30 repeats;
    - `kernels.jsonl` holds kernel identities only, without durations.
  - P1 decode-sequence measurement (2026-11-02):
    - raw data in `/data/ycfeng/tmp/d31_13_p1_20261102/downloads/`;
    - report `T/test_report_2026-11-02_p1_decode_sequence_admission.md`, with evidence in `T/evidence/d31_13_p1_decode_sequence/`.
    - P1 was **not admitted** (criteria A1, A2, A4 and A5 failed), and YC closed it with the current prices. Use P1 only as diagnostic evidence. State whether each failed criterion affects the quantity you use, for example whether event bracketing changes its profiled kernel durations.
    - Its recorded event-free profiled prices at DP4 b16 are FP8 183.0, BF16 134.6 and combine 161.4 µs.
  - DP4 wait decomposition: `T/test_report_2026-11-02_dp4_dp_wait_decomposition.md`. It records the end-alignment uncertainty of about ±0.35 ms per step for dispatch.
  - Native traces:
    - G: `/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}.json.gz`.
    - E: decode-node traces `/data/ycfeng/tmp/step5_d31_devtl_20261026/h200_32_devtl01/stage/evidence/nodes/*/torch_trace/`, windows t016 / t040 / t088; `progress.md` around lines 2010–2020 describes them. Also check `/data/ycfeng/tmp/d31_item5_20261029/` for DP2 analysis outputs.
- **Benchmark source:** `frontier/profiling/collectives/vllm_collective_benchmark.py`, including how the graph replay is captured and timed and how the summary picks rows.
- **Reuse existing readers.** Reuse or import the existing scripts instead of copying their logic. If one needs a parameter, add it with the current behavior as the default.

## Scope and context

- **Working root:** `/data/ycfeng/Frontier/.worktrees/step5-preview`, branch `feat/step5-preview`, HEAD `4a436e2d` plus uncommitted lead edits to `requirements.md` and `plan.md`. Do not touch those edits.
- **T** = `task_memory/task_2026-10-15_step5_preview_h800/`. Task records: `T/requirements.md`, `T/plan.md`, `T/progress.md`.
- **Writable:**
  - new scripts and small outputs (JSON or text, under about 50 MB in total) in a new directory `T/evidence/d31_13_transport_estimator/`;
  - edits to existing follow-up scripts, only for the parameter case above;
  - one new report `T/test_report_2026-11-07_transport_estimator.md`. It starts with a `Modification History` table and records exact commands, environment, expected and actual values, PASS/FAIL and limits. It separates observations from inferences.
  - Large scratch goes in your private `/tmp`.
- **Preserve:**
  - Do not edit `requirements.md`, `plan.md`, `progress.md`, existing test reports or review files.
  - Do not touch `task_memory/task_2026-10-22_step5_position_routing/*`, `.pi/`, `.cortexkit/` or `tests/integration/step5_pd/attention_census.py`.
  - The frozen worktrees `step5-d31-13-payload` (`e7544abe`), `step5-d31-13-option4` (`f01277cf`) and `step5-d31-11a-verify` (`604385e0`) are read only.
  - Large raw files are read in place, not copied. No Git commits; the lead commits.
- **Environment:**
  - Trace and attribution scripts: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, with `PYTHONPATH` set to the source being read.
  - Collective summaries: `/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python`.
  - Tests: `/data/ycfeng/envs/frontier-py310/bin/python`.
  - Use `PYTHONDONTWRITEBYTECODE=1` and a `timeout` on long commands.

## Expected return

- Report language: English.
- Return:
  - changed and new paths;
  - the like-for-like tables for G and E;
  - the split and its closure;
  - the classification with evidence (file:line for source claims);
  - any (c) candidate with its source rows, or a statement that none is established;
  - the bounded decision table if applicable;
  - the checks run, with expected and actual results;
  - anything left unresolved, with the evidence that would settle it and whether getting it needs YC's approval (GPU run, re-collection, profile change or new modeling).
