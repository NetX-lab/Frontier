# Item 2b source-local timing diagnosis — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Diagnose retained source traces and define one variable experiment for event initialization without a price or core change. |

## Result and native feedback loop

The original source CV failures reproduce with `timeout 30s python3 -B /data/ycfeng/tmp/d31_direct_profiling_20261031_01/reproduce_source_cv01.py`: exit1 on the unchanged CV<=5% gate. Exact native statistics and rejected scopes are retained in source_cv_reproduction01.json. The replay takes less than one second; it changes no sample, threshold or input.

Three ranked hypotheses were recorded before trace inspection:

1. CUDA-event scope durations include host launch stalls while the paired kernel timings are comparatively stable. Prediction: same physical source's kernel sums show low CV, with significant gaps between routing kernels; event medians are much larger than kernel sums.
2. A slow first profiler observation causes the failures. Prediction: the first sample is the outlier, and the other19 meet CV<=5%.
3. GPU kernel duration itself remains unstable. Prediction: retained per-call kernel sums continue failing after the first sample, without changing kernel counts.

The scoped SSH reader inspected16 source traces from three original training runs; all remain on personal cloud storage. Single-GPU sequential execution and unique trace mtimes map each trace to its original CSV row. Scope counts and positive constant kernel counts validate that mapping; all8 KERNEL_ONLY operator summaries reproduce native CSV min/max/mean/median/std/count to1e-12 tolerance. CUDA-event samples were not persisted; their paired count pass is a separate observation and cannot recover individual original event stalls.

Observed examples:

- H20032 active dummy FP8 gating-linear: event CV130.31%, paired kernel CV2.96%. Routing-topk: event CV22.48%, paired kernel CV3.12%, mean device gap234.80us between its12 kernels.
- H20064 active BF16 routing-topk: event CV108.59%, paired kernel CV1.19%, mean device gap14.87us. Its event median44.88us versus paired kernel median about26.9us supports a scope-gap contribution; it does not locate the original343.14us event outlier.
- H20032 all-dummy BF16 gating-linear: actual kernel CV12.33% and9.09% on the two sources; after removing the first observation diagnostically, CV remains12.41% and9.22%. No observation is removed from admission. The first-call-only hypothesis is rejected for these scopes; sustained kernel variation remains.

Source DeviceTimer constructs new lazy CUDA events at every entry and exit, and records the end event after the operation. For short operations, host work between start/end records can extend the measured device interval. This is a plausible contributor, not an established causal explanation. Repeating the original full PREFILL campaign without testing this contributor is not warranted.

## Decided diagnostic experiment

Use the unchanged actual Step BF16 SigmoidBiasGatingNetwork and MoEWrapper._profile_cell_callable on three source shapes from the reviewed existing inputs: H20032 active dummy source(1,0), H20064 active source(6128,6128), and H20032 all-dummy source(1,0). Retain native position-cyclic binding, runtime context, per-repeat L2 eviction, two warmups and20 measured calls. Source gating does not depend on the later expert preparation; only these two original gating scopes are executed.

The sole variable for CUDA_EVENT is event allocation/initialization. Compare baseline, prepared-events, prepared-events, baseline. The baseline runs the original timer. Prepared-events supplies a unique, already initialized real CUDA event for every original Event constructor call, including warmups, by a temporary test-script factory; the same timers, event records, operations, ordering and elapsed-time summarization remain. The experiment never reuses one event for multiple measured samples. Each variant must consume exactly88 events from2 scopes ×2 endpoints ×(2+20) calls. Prepared events initialize before the measured loop. Preserve all20 duration samples and the existing paired profiler kernel counts. Do not publish either variant as input.

The KERNEL_ONLY case executes two unmodified baseline traces to check whether sustained tiny-GEMM variability reproduces. No first-call clipping, new warmup count, CUDA Graph, family substitution, arbitrary scaling, statistic change, new simulator flag or core patch is allowed. Job size1 non-preemptible H200/step_main; frozen source16d83e79, existing image/source listing/offline environment, direct local personal StepMind submit and required launcher lifetime. Output path is a new personal-cloud diagnostic directory. The other two original decode jobs remain protected.

Before submission, verify dry-run input/shape parsing, compile the actual script, check frozen source/manifest and shell syntax, and complete Codex review of this concrete script. Timing comparisons must retain every variant and quality verdict. A causal result requires a consistent change in both prepared variants relative to both baselines; otherwise report the hypothesis unconfirmed. A timer behavior repair needs a separate reviewed design and affected verification. This experiment itself changes no Frontier predictor numbers and does not satisfy measured-input, position-schedule or G/E gates.

Artifact script: /data/ycfeng/tmp/d31_direct_profiling_20261031_01/event_allocation_probe01.py. Retained diagnosis: source_timing01.json and its SSH command/script/hash evidence. Three separately prepared source follow-up stages remain unsubmitted pending the diagnostic disposition.
