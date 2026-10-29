# Test report: Item 4 dummy host run-ahead and device cost

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Close Frontier112ms arithmetic; identify PREFILL family selection error and prepare design review. |
| 2026-10-29 | Accept independently reproduced native bounds with explicit coverage/clock limits; Frontier attribution remains in progress. |

## Scope and current status

Item 4 step 4 follows the completed join prerequisite (`4dad40c6`). No GPU job is
launched and no prediction input changes. The native analysis below is diagnostic;
it never supplies a whole-step price (D31.10). Curie independently reviewed the inequalities and reproduced all 2,976 bounds and maxima exactly; findings and fixes are archived in `evidence/d31_item4_dummy_diagnosis_20261029/native_bounds_review.txt`.
The Frontier112.34ms split is complete; selector design review is next.

## Inputs and commands

- Repository: `/data/ycfeng/Frontier/.worktrees/step5-preview`, `4dad40c6`.
- `/usr/bin/python3`, Python 3.10.6; standard library; CPU only.
- Existing native job `exp-1027-141317-610373`, stage
  `/data/ycfeng/tmp/step5_d31_workload_20261027/h200_64_hostprobe01/stage`.
- Input files: `evidence/nodes/*/host_probe/prefill_*.jsonl.gz` and
  `evidence/replay/canonical_summary.json` under that stage. The previously verified
  formal windows and 384 resetting engine steps are used. The existing host-probe
  admission report is `evidence/d31_h200_64_kv_block_zeroing_host_report_20261027.json`.
- Source inspection: `tests/integration/step5_pd/host_probe_bootstrap/host_step_probe.py`
  and `/data/ycfeng/tmp/d29_published_sources01/source/vllm/`.

Exact commands (repository working directory; scripts and raw results retained in scratch):

```bash
ulimit -v 31457280
timeout 60s python3 /data/ycfeng/tmp/d31_item4_20261029/native/inspect_ahead.py
timeout 60s python3 /data/ycfeng/tmp/d31_item4_20261029/native/inspect_segments.py
timeout 60s python3 /data/ycfeng/tmp/d31_item4_20261029/native/inspect_host_blocks.py
```

The original segment report formatter raised `StatisticsError` when there were
zero infeasible intervals; reporting that empty distribution as `n=0` fixed it.
The rerun completed. A subsequent ordering review removed the false-query
`first_enter` upper bound: the query is after that timestamp. The retained
`segment_bounds02.log` is from the corrected rerun (exit 0). The positive-query
lower bound remains valid. No timestamp is fitted, clamped or shifted to make an
infeasible interval pass.

## Native bounds and their limits

Expectation: all considered launches have ordered CUDA gap/span intervals and
an offset interval compatible with host launch and blocking reset observations.
A full formal-window constant offset fails this check in **55/96** rank windows.
That model is rejected. Small accumulated clock/measurement differences are a
possible explanation; this analysis does not establish their cause.

The next analysis anchors each segment between adjacent real KV resets in the
same process. The first real reset has already drained previous main-stream work.
CUDA gaps/spans reconstruct relative starts `s_i` and ends `e_i`; host times are
relative to that segment's first launch. Each launch requires
`offset >= host_launch_i - s_i`. The last real reset's blocking `.tolist()` gives
`offset <= first_sync - e_previous`. If the end event was still pending at its
first hook, `offset >= first_enter - e_previous`. The false-query observation does
not tighten the upper bound because no query-return timestamp was recorded.

For each dummy launch, count preceding dummy ends after that host timestamp at
both permitted offset extremes. The observed maximum has a lower and an upper
bound; uncertain individual counts remain intervals.

- **2,976/2,976** reset-to-reset rank segments are feasible, covering all 96
  rank/window combinations. PASS for this local reconstruction model.
- Across those segments, both maximum bounds are **14 preceding unfinished dummy
  forwards**, plus **one dummy currently being launched at the host boundary**. This is not an observation of 15 already-submitted GPU steps: the launch stamp precedes the CUDA event submission. Exact maximum 14 occurs
  in 96 rank segments representing 12 distinct `(window, first ordinal, last ordinal)`
  intervals. These are correlated rank observations, not independent repetitions.
- The analysis covers **151,912 of 156,304** observed formal-window dummy launches;
  **4,392** launches before the first or after the last local reset are excluded.
  The 32 source files have no terminal probe `end` footer, so full-run capture
  completeness is unclaimed. The internally anchored intervals remain usable.
- Segments span **3.775–4.454 s**. A feasible constant offset checks consistency;
  it does not prove unit relative clock rate or absence of timing error. The
  measured maximum is conditional on this clock model and these covered intervals,
  not a whole-run maximum, hardware capacity or universal queue bound.
- The 4,980 complete DP×TP cohorts contain 384 mixed real/dummy cohorts and 4,596
  all-dummy cohorts. Sixteen additional dummy rank observations lack a complete
  cohort in the selected windows and do not enter the mode aggregates. Consecutive
  all-dummy runs over the complete cohorts have lengths 1–15; 236 runs have 15.

## Native timing attribution

All values below are host-probe diagnostics, not admitted new operator prices.
The cohort classification requires every DP/TP participant, avoiding confusion
between a dummy lane accompanying a real peer and a truly all-dummy group.

| Observed scope | Count | Mean ms | Median ms |
| --- | ---: | ---: | ---: |
| All-dummy device span, per rank | 147,072 | 32.092 | 30.964 |
| Mixed-cohort dummy device span, per rank | 9,216 | 592.762 | 589.790 |
| All-dummy launch to execute return, host | 147,072 | 0.958 | 0.888 |
| Mixed dummy launch to execute return, host | 9,216 | 468.478 | 465.994 |
| All-dummy CPU DP all-reduce | 147,072 | 10.541 | 2.486 |
| Mixed dummy CPU DP all-reduce | 9,216 | 199.860 | 208.667 |
| Real first reset hook interval, per engine | 384 | 186.352 | 194.772 |

The per-engine reset interval is `min_TP(first_sync) - min_TP(first_enter)` on one
node's clock; it includes the first copy/hook overhead, so it is not pure GPU
backlog. In 360/384 engine steps every TP rank reports the previous end event
pending; 22 report none, and two report 2/8 and 4/8 respectively.

Source evidence explains the blocking locations:

1. `multiproc_executor.py::execute_dummy_batch` blocks on every TP worker's host
   response, without an explicit wait for completion of the dummy GPU forward.
2. `core.py::run_busy_loop` invokes dummy execution outside the real batch queue.
   `_has_global_unfinished_reqs` checks at step 1 and every configured interval
   (16 here). The real batch queue of 2 cannot establish a dummy GPU limit of 2.
3. `model_runner.py::_dummy_run` queues a forward and returns without sampling.
   The host stamps show short return time for all-dummy work. Mixed eager work
   has a much longer host interval; this probe does not isolate its internal
   blocking API.
4. `KVBlockZeroer.zero_block_ids` copies group IDs to CUDA then invokes each side
   storage hook; `Step5SparseSummaryCacheLayer._ids` calls tensor `.tolist()`.
   The next real reset therefore waits for earlier queued main-stream work.

## Frontier component attribution

Bohr ran a short CPU DES diagnostic from clean `d5b11f63` with the retained
16-request trace and h200_64 host-wave options. Six involved source files are
byte-identical to this branch. Exact commands:

```bash
bash /data/ycfeng/tmp/d31_item4_20261029/frontier/run_components.sh
bash /data/ycfeng/tmp/d31_item4_20261029/frontier/run_family_queries.sh
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_item4_20261029/frontier/analyze_components.py
```

Interpreter: Python 3.10.6, GCC 11.3.0; BLAS/OMP=1, W&B/bytecode disabled,
`ulimit -v 31457280`, TMPDIR under `/data/ycfeng/tmp`. An initial 60 s total timeout
ended midway through layer 46 (exit124); a 240 s timeout completed all layers.
The successful DES section took 39.229 s after imports. Existing caches were
copied into fresh diagnostic output directories; original inputs were preserved.

All four first all-dummy stage ends equal the retained log exactly. Their descriptor
is FULL with one physical token per lane; host delay and pre-MoE peer wait are zero.
The 92 attention layers, four dense layers and 88 MoE layers fully close the elapsed
**112.340444 ms**, with arithmetic residual **7.19e-12 ms** (tolerance1e-8 ms).

| Component | Count | Current CUDA_EVENT ms | Same-shape KERNEL_ONLY query ms |
| --- | ---: | ---: | ---: |
| Attention scope, including norm and TP | 92 | 10.267609 | 3.982126 |
| Dense FFN | 4 | 0.877587 | 0.116857 |
| MoE pre-dispatch | 88 | 27.499133 | 3.541087 |
| Dispatch collective | 88 | 8.728451 | 8.728451 |
| Routed compute | 88 | 55.578134 | 10.368314 |
| Combine collective | 88 | 4.579379 | 4.579379 |
| Post-combine | 88 | 4.810150 | 0.915952 |
| Total | | 112.340444 | 32.232165 |

Each EP phase uses the maximum rank time exactly as the simulator does; adding
rank waits again would double count them. Rank0 has112.336498 ms priced work plus
0.003946 ms barrier wait; rank8 has51.955632 ms local work plus60.384813 ms waiting
on the same all-dummy cohort. No real prefill is in this cohort.

Root cause: `_select_measurement_type_for_batch` returns the PREFILL role default
before examining the source forward's agreed graph mode. It therefore selects
ordinary Python-call CUDA_EVENT prices for FULL execution. The selected H200
linear/MoE event scopes include host launch spacing; their paired KERNEL_ONLY
rows measure device activity. One-token input layernorm rows, for example, have
0.069392/0.070672 ms event medians versus0.001440 ms kernel-only medians.

Step attention already has an independent correct physical-root choice in
`step5_cost.py`: all92 root times, measurement types and model identities are
unchanged in the query. Their total is3.033864 ms. The larger attention-scope
change in the table is from surrounding norm/communication composition, not
switching the attention root.

The same-shape query is32.232165 ms, an80.108279 ms decrease. Against native
all-dummy mean32.091950 ms, signed/absolute error is+0.140215 ms (+0.437%). Against
native median30.964 ms it differs by+1.268165 ms (+4.096%). These are diagnostics
from operator inputs, not an implemented DES correction or accepted E2E result.

## Decision and remaining validation

Design revision: `design_dp_wave_tail.md` section8. Correct measured Step PREFILL
non-attention family selection using the agreed source-forward graph mode;
FULL/PIECEWISE use KERNEL_ONLY, NONE keeps existing eager policy. Preserve the
independent Step attention family, existing gap/collective pricing and host cadence.
Codex design review precedes the source change, then targeted regressions, the
77-case fidelity matrix, actual short DES replay and clean G/E reruns.

The all-dummy routed allocation currently has32 assignments on ranks0/1/2, while
native padding validity remains a separate concern. No routing change is inferred
from agreement with the native mean. Item2b retains ownership of that investigation.
No new queue capacity, scale factor, whole-step input, configuration switch or GPU
run is justified for this selector correction. G/E admission remains unchanged.
