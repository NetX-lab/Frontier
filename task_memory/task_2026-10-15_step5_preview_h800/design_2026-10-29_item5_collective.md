# D31 Item 5: DP4 collective measurement correction

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Accept no-price review and specify one queue-matched b16 BF16 dispatch diagnostic. |
| 2026-10-29 | Correct the experiment launch scope after the legacy native probe rejected the position-cyclic configuration. |
| 2026-10-29 | Revise after Hypatia review: resolve source equivalence, retain kernel boundaries, and prohibit automatic price admission. |
| 2026-10-29 | Propose a narrow operator measurement after completing actual DP4 phase attribution. |

## Decision requested from the implementation review

Review whether the proposed paired single-call/burst measurement distinguishes the remaining
collective cause and whether the resulting statistic is eligible for the existing measured
backend. No simulator price or measurement row is approved merely by this design. The user's
2026-10-29 request authorizes necessary operator/collective profiling and corrections, with
D31.10 and design → Codex review → implementation/verification. This is Item 5, with any B/C
work shared with Item 2b. It does not begin Item 4.

## Observed budget

`test_report_2026-10-29_item5_device_timeline.md` and
`evidence/d31_item5_devtl_20261029/phase_comparison.json` retain 50 complete DP4 groups from
9–10 and 12–13 requests per engine. No sample covers 15–16. The body excludes the reset/host
prefix. Native mean bodies are 57.432 and 59.345 ms; representative Frontier operator sums
are 50.667 and 50.684 ms. Component differences (Frontier minus native):

- DP dispatch/combine including waits: −6.916 / −9.197 ms.
- Internal idle/tail/TP exit skew: −2.108 / −1.860 ms.
- Routed experts and activations: +1.879 / +2.072 ms.
- TP collectives: +1.452 / +1.448 ms.
- Remaining device compute: −1.072 / −1.124 ms.

These are diagnostic component means versus individual simulation samples, not replacement
operator prices. Native peer minima estimate transport cost and cannot be admitted as profiles.
Native median own DP dispatch and combine are 16.453/12.732 ms (36 s window) and
17.341/13.491 ms (48 s window); medians are not additive and are not a closed budget.

## Inspected source and hypotheses

1. `frontier/profiling/collectives/vllm_collective_benchmark.py:468–524` captures five consecutive
   identical calls, times the graph between CUDA events, then divides by five. The H200 source
   plan confirms `calls_per_repeat=5`, `repeats=30`, `passes=3`. Native graphs interleave DP
   dispatch/combine with TP collectives and compute. **Hypothesis:** repeated calls amortize
   a device-side transition/start cost and understate a standalone native call. Prediction:
   on the same workers, one-call graph replay has higher fastest-member duration than the
   five-call replay, including on the measured b16 DP4 rows. This is unproven.
2. `MeasuredCCBackend._load_curves` already selects all eight concurrent DP rails and keeps
   row bytes, graph mode and equal/unequal layouts distinct. `moe_operator_times` uses the
   DP forward's physical token counts and the native dispatch row layout. There is no observed
   evidence yet that the payload or group size is wrong. Before launch, check native kernel
   identity and the scenario/model bindings rather than changing these inputs.
3. The current summary uses median(max over all participating ranks per repeat). Item 2b B
   proposes median(max over groups(min within group per repeat))) because the simulator waits
   for the phase's slowest compute before adding collective time. The existing raw DP2/DP4
   rows show that this statistic lowers the cost; it cannot alone explain the missing DP4
   time. Several DP rows exceed 5% sample CV under it, so a blanket re-export is inadmissible.
4. Internal kernel counts/gaps and routing/compute remain separate errors. They must not be
   absorbed into the collective price or a residual constant. `calculate_ep_wave_timing`
   already sums the maximum pre-dispatch work, dispatch, routed work and combine at barriers;
   adding observed native peer wait again would risk double-counting simulated imbalance.

## Review disposition and source comparison

Hypatia reviewed `00ac4064` and returned Revise. The review identified the old allocating
`reduce_scatterv` versus native `reduce_scatterv_into_output` contract, event-boundary
amortization, unsupported backend op spelling, and row-level CV admission. The following
revision addresses those findings before any submission.

`evidence/d31_item5_devtl_20261029/collective_source_comparison.json` records:
- The published derived-image patch changes only four routing/model files. The retained base
  and derived copies of `naive_dp_ep.py`, `all2all.py`, `cuda_communicator.py`,
  `pynccl_allocator.py`, `all_reduce_utils.py`, and `envs.py` have identical bytes.
- The historical DP4 runtime has `VLLM_USE_NCCL_SYMM_MEM=false`,
  `VLLM_BATCH_INVARIANT=false`, and PyNccl 23007. The native launch definition has no override
  for these two switches. The full inherited native environment was not recorded, so that
  part is an inference from the pinned source defaults and launch configuration.
- Native t036 DP0 contains the same AllGather RING_LL and ReduceScatter BF16 RING_LL kernels
  as the historical profile. This confirms kernel names, not identical duration or buffers.
- With NCCL symmetric memory disabled, native `allocate_combine_input` returns None and both
  uniform combine APIs reach `pynccl_comm.reduce_scatter`; allocation occurs during capture,
  outside timed replay. No measured source change explains the DP4 gap yet.

The new experiment selects the existing `native_call_names` mechanism and into-output API.
Before timing, it records the actual resolved environment, into-output buffer receipt and
selected native branch. This experiment is scoped to NCCL symmetric memory and batch-invariant
mode both disabled. If either resolves differently, do not claim native equivalence or admit
that row; report the mismatch and let healthy measurements finish. No new symmetric allocator
or alternate backend is introduced for an unobserved state. The first allocation also measures
one historical allocating combine control at b16, five calls, on the same workers. Its kernel
scope and duration distinguish the API change from the burst-length change.

## Proposed operator experiment

Reuse the existing collective producer on one fresh, non-preemptible **32-H200 step_main**
allocation (TP8/DP4/EP32, eight concurrent DP rails, the user's pinned position-cyclic image).
A paired sequence uses the same workers and source: five-call baseline, one-call candidate,
five-call baseline again. Each invocation has a separate immutable config/output directory.
Across the three selected-API invocations, only `calls_per_repeat` and output paths differ.
The separate allocating-combine control is labeled independently and never pooled with them. Reuse the existing CUDA-event queue-holding logic, native
collective entry points, graph capture and source metadata; no torch profiler in timed repeats.
The repeat-count experiment is diagnostic until the admission criteria below pass.

Initial grid: FULL graph physical widths 8, 16 and 32 per DP engine; BF16 and FP8 dispatch,
BF16 combine and TP all-reduce. Model configuration determines dtypes and row widths. Reuse
three passes, 30 repeats and the existing shuffled order. Collect raw per-rank times and queue
flags, the actual dispatched kernel names, payload vectors, native runtime, device identity and
terminal status. Extend only the existing untimed `kernel_names` pass to retain each CUDA
kernel's name, local start, local end and duration in microseconds, plus graph launch bounds.
This adds observation fields without changing timed execution or existing output fields.
Analyze within-rank kernel busy time, gaps and the first/last kernel span per native call.
Clock values from different ranks are not directly subtracted. The profiler remains off
throughout every timed pass and executes after all timing work in that invocation. The estimated work is at most 30 minutes / 16 GPU-hours, well below the
64-GPU session cap. Auxiliary validators remain soft gates.

Use the existing StepMind/Pi submission path. A task-local submission command executes the
unchanged Step5 worker wrapper once for each of four fresh prepared jobs: historical b16
control, selected-API five-call, selected-API one-call, selected-API five-call. All share the
same 32-H200 allocation; the existing worker handles each job's rendezvous and node exits.
This requires no general sequence schema in the benchmark or simulator. Freeze every job and
run source verification plus submission dry-run before passing the concrete command to Pi. Stop only this
session's exact job through `rjob_stop.sh` if a native execution failure requires it. Durable
outputs remain under `/mnt/codesign-exp/ycfeng/frontier/step5_comm/`; stage receipts stay local.

## Admission and next branch

For each operator/shape/mode/pass, recompute both the historical maximum-rank statistic and
the proposed per-group fastest-member statistic on the 30 repeats. Calculate sample standard
deviation / arithmetic mean on the chosen repeat statistic, never CV of pass medians. Preserve all raw samples. A candidate row requires finite
positive timings, correct identity/payload/mode, no timed auxiliary profiler, and within-pass
CV ≤5% under D31.5. Any queue failure remains explicit. Compare the two five-call baselines to
bound worker/time drift; do not attribute a difference to burst length if they drift by a
comparable amount. Independent-median agreement stays diagnostic under D31.5.

- If one-call event timing is higher, treat that as a diagnostic finding only. Check whether
  the independent kernel pass locates the change within the matching NCCL/TP kernel scope,
  inside inter-kernel gaps, or at graph boundaries. Profiler duration itself is not a price.
  Graph entry/exit amortization and kernel gaps must not be charged to every collective.
  Only a supported operator cause allows expansion to the G/E shape ranges and a separate
  reviewed new summary generation. Preserve native API and buffer provenance. In that export,
  the mathematical `reduce_scatterv` key may represent the into-output API only with an
  explicit `native_op=reduce_scatterv_into_output` field and the source receipt. CPU-load the
  actual candidate table before a rerun. Do not send raw unsupported op spellings to the
  backend. Every failed pass stays in the evidence and out of the admitted table; report
  missing coverage and remeasure only those required shapes. No current table changes here.
- If no meaningful shift appears, reject the hypothesis. Investigate the already identified
  graph kernel-count/routing scope or a source-proven collective difference. Do not scale a
  curve, add a step table, or run repeated variants without a new discriminating hypothesis.
- A difference seen only in the maximum-rank statistic may be rank-entry skew rather than
  intrinsic transport; do not price it on top of the simulator's existing barrier waits.

The group-minimum statistic stays diagnostic until DP collective endpoint agreement and
single-call scope support it; existing TP endpoint spread cannot establish DP agreement.
The proposed experiment can reject the burst hypothesis without resolving every admission
question. It does not automatically commit to a new statistic.

No core interface expansion is needed for this experiment. The final correction still needs
its own concrete design/review if it changes simulator semantics. Any simulator change runs
affected tests and the 77-case default fidelity matrix before its commit; then rerun G against
the existing clean reference. Item 4 and the remaining Item 2b work preserve the user's order.

## Recovery of the failed collective experiment

The original job `exp-1029-193456-740626` failed at 11:46:54 UTC after all four
`control5` collective subprocesses returned 0. Its subsequent native-probe subprocesses
returned 1 on all four nodes. The CPU reproduction passes the exact generated probe arguments
to `step5_dispatch_probe.parse_args` with `position_cyclic` selected and gets parser exit 2:
`Bound position probe requires explicit input file/IDs, not a legacy token vector`.
Pi's retained worker logs contain that same parser error. The dispatcher selected a legacy
native-layer qualification probe because the package has no position profile manifest.
The timed collective producer itself has no routing inputs and completed successfully.
No burst comparison or new price exists; the other three invocations did not run.

The next stage will invoke the existing standalone
`frontier.profiling.collectives.vllm_collective_benchmark` CLI, rather than the larger native
layer qualification workflow. This is a correction of the experiment's launch scope:
D31.4 forbids reopening native qualification without a measured need, and this experiment
needs the exact collective API, buffer, runtime and independent kernel timeline already
recorded by that producer. It does not need another native MoE forward. Do not change the
native-probe parser, invent positions, disable position routing, suppress a failing native
command, or add a benchmark-only flag to the shared worker.

A fresh task-local launcher will call existing worker functions for node topology,
source checks, runtime/device manifests, cloud-output preparation and collective command
construction. It runs only that planned collective command for each of control5, before5,
single1 and after5. It preserves per-node collective exits and cross-node coordination through
`worker.run_phase`; actual collective subprocess failures remain fatal. Source/runtime and
post-run analysis remain advisory, and are never converted to price admission. There is no
native dispatch report or claim of native-layer qualification. Keep the existing H200 driver
selection recipe, all platform NCCL values, worker-local caches, 32 non-preemptible H200,
company image and original payload grid. All four invocations must share the new allocation;
the old control remains separate evidence and is not pooled into that comparison.

The new launcher is task-local experiment code, with no simulator, benchmark timing,
shared worker interface or config-schema change. Preserve the failed stage/output and use
new stage/output names. Verification before Pi submission: reproduce the old parser failure;
validate all four actual benchmark commands with `--list-cases`; verify source/config/image
bindings, exact four-phase order and 30/36/36/36 row expectations; exercise the task launcher
with recording subprocesses to show only the planned collective commands, explicit exits,
and continued behavior after an advisory evidence failure; then StepMind dry-run.
A Codex review must accept this revised scope before constructing the new stage.

Runtime acceptance remains the earlier scope/CV/queue/kernel criteria. The original control's
rows may be analyzed and archived but cannot establish the 5→1→5 hypothesis. Pi first finishes
exact-job RCA, source/terminal collection and the original artifact download. This recovery
does not relax D31.5 or D31.10 and does not start Item 4 or the deferred Item 2b work.

Recovery review: Banach returned **Proceed** on 2026-10-29. See
`review_2026-10-29_item5_collective_recovery.md`. Retain four installed-image source receipts,
outer timeout 1800, native collective failure propagation, separate phase coordination/output
and all 16 node exits. The review does not admit prices. Pi
`d31-dp4-collective-recovery-1029b` prepares `d31_item5_collective02` and CPU checks only;
submission awaits completion and lead verification of that concrete stage.

## Queue-matched b16 diagnostic after stage04

Codex reviewer Godel accepts the no-price disposition. The timed and profiler passes
currently have different queue conditions, and eight participating rails do not prove
simultaneous starts. The next experiment tests that specific missing link, with no
new pricing, shape grid, native workload, or simulator change.

Use one fresh 32-H200 allocation (TP8/DP4, eight DP rails, non-preemptible step_main),
the same pinned position-cyclic image and source listing. Select only
`graph_decode_b16 / moe_dispatch_all_gatherv_bf16`, with native three-tensor payload.
Reuse `CollectiveRunner.prepare`, `time_call`, `gpu_repeat`, `gather`, and runtime
receipts from the existing benchmark in a diagnostic script under `tests/`.
Prepare 1-call and 5-call graphs once in the same process; run before5, single1,
after5 numeric phases (three passes, 30 repeats, existing warmup settings) before
any profiler is activated. Retain every rank's raw numbers, queue flags and sleep
budget. Each phase retains its original calls-per-repeat identity. No price export.

Then, for each numeric phase/pass, use its measured per-group sleep budget and
original prepared graph for three diagnostic repeats. Activate the profiler before
calling the unmodified `gpu_repeat`; annotate each call with a CPU record_function
range for attribution. This reuses the actual barrier, device alignment, queued
sleep, events, replay, query and synchronization. Retain raw rank-local profiler
ranges, CUDA-event total, queue-held flag and CPU enqueue time. An observer or trace
export error is a soft failure: report it and preserve healthy numeric results;
never filter bad repeats or relabel them as clean timing. Do not recalibrate budgets
or add sleeps merely to make the diagnostic pass.

The analysis compares, on each rank/repeat, event total with kernel busy time,
first-to-last selected-kernel envelope and internal gaps. Their difference is a
**combined outer residual**. CUDA events do not expose the absolute timestamps
needed to identify exact graph entry/exit in the profiler clock. A preceding sleep
end is a stream-order landmark only; its gap to the first graph kernel must not be
called exact event-begin-to-kernel time. CPU cudaGraphLaunch duration is not GPU
entry or exit. Keep negative closure or missing/ambiguous kernels as UNVERIFIED,
not clamped values. Keep all raw alignment/sleep/device events for inspection.

Within each host, report CPU launch/queue ranges only with their actual clock
identity. Do not subtract profiler timestamps between ranks or hosts. A proven
cross-rail simultaneous device start remains UNVERIFIED absent calibrated clocks;
record that limitation instead of adding clock synchronization infrastructure.

Decision conditions:

1. If the unprofiled 1-call/5-call increment disappears, the original phenomenon
   was not reproduced in this allocation; do not infer a cause or new price.
2. If it persists and queue-matched profiler observations reproduce it, distinguish
   kernel-contained increment from internal gaps and combined outer residual.
   A kernel-contained increase can still include peer entry or NCCL proxy startup.
3. If profiler perturbation, queue failures or missing bounds prevent attribution,
   report the unresolved quantity and stop this diagnostic branch. Do not repeat
   the campaign without a new discriminating hypothesis.

CPU checks cover the actual CLI under the shadow `tests` package, exact selection,
normal-pass-before-profiler ordering, reuse of gpu_repeat and raw failure retention.
Verify source, fresh stage and actual worker command; dry-run through the existing
StepMind resource builder before Pi submits once. The lead owns design, acceptance,
records and commits; Pi owns platform operations. Latest 77/77 fidelity is retained
because no simulator/predictor source changes in this diagnostic.
