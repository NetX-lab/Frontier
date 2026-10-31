# D31 Item 2b source-timing diagnostic review — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Review the concrete event-allocation diagnostic and frozen stage; identify the missing original inference context and record the remaining causal limits. |
| 2026-10-31 | Finalize the resumed review: scratch and frozen probe remain unchanged, so F001 still blocks submission. |
| 2026-10-31 | Close F001 on the corrected script and fresh stage02; verify exact inference-only AST change and final manifest/readiness binding; clear the bounded diagnostic for submission. |
| 2026-10-31 | Review the collected ten-variant outcome; retain no timer/price admission, park unchanged H20032 retries, and accept one reviewed H20064 original-producer follow-up with per-observation gates. |

## Reviewer, scope, and verdict

Reviewer: OpenAI Codex, the independent reviewer requested by the user for this D31 source-timing decision.

**Final outcome verdict: F001 remains closed and the diagnostic is collected. The event intervention did not consistently improve both repeats against both baselines. No timer repair or diagnostic-price admission is justified. Park unchanged H20032 source retries; one existing reviewed minimal H20064 active CUDA_EVENT follow-up with the unchanged original producer is justified for collection and per-observation review.** The script/design clearance remains valid; it does not grant production admission.

**Historical stage01 resumption disposition, superseded by the closure below:** following the main agent's stated resumption at `07002fd2`, the targeted F001 closure check found both scratch and frozen probe still at SHA-256 `f98f0f098936d66c50ab5b33a4fffd10e911c2c5e8871a7d1aceae6d8832844a`, with no inference context. The manifest remains `99298cd157bdc3db105c225d43566d40b1c0bb8a664e9cc850e3a06b687cd764` and still binds that script. F001 remains open; the current stage is not cleared for submission. The design remains acceptable and no additional defect was identified. Previously completed event, Singleton, sample, provenance, and CV checks were not repeated.

## Collected diagnostic outcome and scoped next disposition

Reviewer: OpenAI Codex. This continuation reviews only the retained result interpretation and proposed next disposition. It does not reopen script, source, staging, trainer, prior L2, or platform review.

**Outcome verdict: accept the proposed scoped disposition. Event allocation/initialization has not demonstrated a consistent improvement against both baselines. Do not repair the timer, publish diagnostic prices, or retry the H20032 CUDA_EVENT/KERNEL_ONLY source stages unchanged. One execution of the existing reviewed minimal H20064 active CUDA_EVENT source follow-up, using the unchanged original producer, is justified as measurement collection; its results still require individual source/group/frame/count/CV review before any admission.**

The main agent reports job `exp-1031-124021-199056` Succeeded with exact H200 identity and launcher exit zero. This reviewer did not inspect the platform or launcher again. Local outcome artifacts inspected:

| Artifact | SHA-256 |
| --- | --- |
| `/data/ycfeng/tmp/d31_source_event_probe_20261031_02/results01.json` | `e4b21360bac9ff8d9b2c59c697fbf97d63b4f9273c46da0a49f2bda158a542f5` |
| `/data/ycfeng/tmp/d31_source_event_probe_20261031_02/collection01.log` | `393a7febc0fa35cf275c7e68724c01ffaa8d912fccde0a0d3e75ea805125bc8e` |

The persisted outcome contains ten variants and ten trace observations, with two operators and 20 samples per operator. Prepared variants record 88 prepared/consumed events each. All source counts are one kernel for the H20032 gate linear, two for the H20064 gate linear, and twelve for routing top-k. The main agent's collection checks are accepted; they were not rerun. Reading the recorded quality flags gives 11/20 duration observations passing and 18/20 paired-kernel observations passing. These are diagnostic observations, not admitted rows. The result keeps `all_samples_retained=true`, `price_publication=false`, and `routing_switch=false`.

| Case | Operator | Baseline 0 CV | Prepared 1 CV | Prepared 2 CV | Final baseline CV |
| --- | --- | --- | --- | --- | --- |
| h20032_active_dummy_source | moe_gating_linear | 7.744% (FAIL) | 103.413% (FAIL) | 118.386% (FAIL) | 42.491% (FAIL) |
| h20032_active_dummy_source | moe_gating_routing_topk | 4.890% (PASS) | 21.416% (FAIL) | 23.058% (FAIL) | 18.629% (FAIL) |
| h20064_active_source | moe_gating_linear | 2.604% (PASS) | 0.329% (PASS) | 0.351% (PASS) | 0.251% (PASS) |
| h20064_active_source | moe_gating_routing_topk | 2.023% (PASS) | 2.112% (PASS) | 1.668% (PASS) | 2.056% (PASS) |
| h20032_all_dummy_source | moe_gating_linear | 9.485% (FAIL) | — | — | 11.866% (FAIL) |
| h20032_all_dummy_source | moe_gating_routing_topk | 1.449% (PASS) | — | — | 1.596% (PASS) |

### R001 — P2 interpretation limit: baseline drift prevents an allocation attribution

For H20032 active dummy gating linear, the first baseline has median 120.432 us and all twenty event samples lie between 101.280 and 142.528 us. The final baseline has median 6.976 us, while the prepared medians are 7.008 and 7.024 us. Routing medians likewise fall from 348.464 us initially to 156.560/155.056 us prepared and 168.224 us finally. The first baseline is a different timing regime throughout its measured loop, not just a slow first observation. Prepared events resemble the later baseline in median, yet fail CV more severely. This ABBA result does not isolate an event-allocation cause or justify a timer repair.

The paired H20032 active-dummy kernel CVs are 0.997–2.436% for linear and 1.966–2.914% for routing, so those separate traced calls remain comparatively stable. They cannot identify which kernel, host delay, or event-endpoint delay caused an outlier in an earlier unprofiled event call. Preserving the per-sample event arrays does not make the later paired trace simultaneous with them. Report the event initialization hypothesis unconfirmed for the measured instability; do not claim that allocation has zero cost or no possible contribution.

H20064 does not supply a positive causal result either. Both unmodified baselines pass both operators. Prepared linear CVs of 0.329/0.351% improve on the first baseline's 2.604%, but exceed the final baseline's 0.251%. Routing CVs of 2.112/1.668% are not both better than both baselines' 2.023/2.056%. The original H20064 active failure was not reproduced in this diagnostic. This supports collecting a fresh original-producer measurement, not using a prepared-event variant as its replacement.

### R002 — P2 disposition boundary: H20064 follow-up is collection, not blanket qualification

Two unmodified-timer diagnostic baselines meet the D31.5 CV threshold for the tested H20064 BF16 `88-90`, lane 0, physical/live shape 6128/6128, with constant positive kernel counts. These two passes make the already reviewed minimal H20064 active CUDA_EVENT follow-up a reasonable single next execution. No new allocation scheme, timer patch, kernel-count substitution, or independent-second-median campaign is needed.

That evidence is specific to the tested active frame. It does not qualify `3-87`, dummy sibling lanes, other physical widths, the gathered frame, or the previously unsupported consumed query by assertion. The full original producer also has source/expert preparation outside the two diagnostic scopes. Preserve every output and evaluate each applicable original source/group/frame/operator/method/count/CV observation before admitting any row. Keep failed sibling observations excluded. A successful job or a passing active lane cannot waive paired-input, fitted support, native identity, or later numerical-publication gates.

Run only the already reviewed minimal H20064 active source follow-up once with its unchanged original producer and existing bindings. This result review adds no stage, input, or family beyond that proposal. Do not run the two H20032 source stages unchanged merely to seek a passing sample set. Neither historical data nor these diagnostic observations are rewritten or selectively clipped.

### R003 — Tiny H20032 variance: the narrow evidence points to late single-kernel outliers

The H20032 all-dummy KERNEL_ONLY gate remains at CV 9.485/11.866%, while routing top-k passes at 1.449/1.596%. Each linear scope contains exactly one kernel and therefore has zero within-scope device gap. Its longest kernel records are:

| Repeat | Active call, one-based | Kernel duration | Median kernel duration | Paired CPU scope duration |
| --- | ---: | ---: | ---: | ---: |
| 0 | 11 | 4.416 us | 3.0725 us | 84.164 us |
| 1 | 8 | 4.768 us | 3.0555 us | 88.196 us |

These are actual late single-kernel duration outliers. Dropping the first call diagnostically still leaves CV 9.584/12.094%; no sample is dropped from the outcome or admission. Increasing warmups, clipping the first call, changing event objects, or correcting a within-scope kernel gap is unsupported by this evidence.

| Repeat | Retained trace for the exact launch neighborhood | SHA-256 |
| --- | --- | --- |
| 0 | `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_source_event_probe_20261031_02/diagnostic/h20032_all_dummy_source/profiler_traces/profiler_trace_e344dfd2.json` | `355ea2ca366b79851aa9a12a65e1df911790d5ba945b59088719bc569daeb492` |
| 1 | `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_source_event_probe_20261031_02/diagnostic/h20032_all_dummy_source/profiler_traces/profiler_trace_3d55773b.json` | `6ccdd7b20dffc50f8233111909dcb05da2352c888a0d1558335b50c24d406514` |

The only narrower next attribution step justified by inspected traces is to examine those two exact retained launch neighborhoods, including their preceding L2 eviction and launch ordering, using the existing trace-reading mechanism. That is a read of existing evidence, not another GPU run or new tooling campaign. The exported call summary lacks the preceding launch/eviction timestamps, device-clock state, and concurrent-activity attribution; it cannot establish a causal mechanism from kernel duration and CPU scope duration alone. No specific changed GPU intervention is justified until that attribution reveals a concrete discriminator. Do not infer a clock, scheduling, or data-dependent cause from these records.

### Outcome verification limits and route

Reviewer work was limited to targeted JSON/collection-log summaries and the forty retained tiny-linear call records. CVs and the first-call-only diagnostic were calculated from those existing values with standard-library Python; no tests, raw trace reread, platform operation, or GPU run occurred. Native facts inside the result were not reread in full.

F001 remains closed; the original script/stage binding verdict is unchanged. This outcome review completes the requested interpretation milestone. The next route is the one reviewed H20064 original-producer collection in parallel with existing independent main-agent work; H20032 unchanged retries remain parked. There is no new documentation or execution-scope defect requiring a broader task. A causal explanation of tiny H20032 kernel variability remains open, while timer repair and diagnostic price admission remain unsupported.

## Targeted F001 closure and final bindings

The closure review inspected only the corrected scratch script, frozen stage02 script, the corresponding manifest and readiness receipts, and the original preserved stage01 script for a focused AST comparison. It did not rerun the broad review, native evidence replay, dry run, compile check, shell check, full 7,733-file verifier, or tests.

| Final artifact | SHA-256 |
| --- | --- |
| Scratch `event_allocation_probe01.py` | `2524dd4623a3b8a7482996678674734cff8e7558eb9f8438cedc10083c3dcce9` |
| `/data/ycfeng/tmp/d31_source_event_probe_20261031_02/stage/profile_artifacts/event_allocation_probe01.py` | `2524dd4623a3b8a7482996678674734cff8e7558eb9f8438cedc10083c3dcce9` |
| `/data/ycfeng/tmp/d31_source_event_probe_20261031_02/stage/manifest.json` | `e0d8f2f0f52e2eb1fbd03b847205ca24d874bd83c2dd760df525f5c2d2f9e498` |

At corrected script lines 51–96, `with torch.inference_mode()` encloses hidden-state materialization at line 53, frame binding at line 54, and all CUDA_EVENT and KERNEL_ONLY variants, including the private helper call at line 82. Wrapper construction at lines 47–50 remains outside that context, matching the original producer. Removing this one added context from the corrected AST produces an exact match to the previously reviewed stage01 AST: all existing calls, timers, counts, ordering, capture, and output statements are unchanged. **F001 closure PASS.**

Scratch and frozen stage02 bytes are identical. The recomputed script hash matches the manifest's `sha256` entry. The recomputed manifest hash matches both `verification.json` and `ready01.json`, and both receipts name the exact stage02 path. **Corrected manifest binding PASS.** The receipts record the main agent's 7,733-file, syntax, compile, and exact three-case dry-run PASS; those checks were not repeated.

Stage02 retains the pinned source/image and declares one non-preemptible H200, `step_main`, with new personal-cloud output `item2b_source_event_probe_20261031_02`. `admitted`, `price_publication`, and `routing_switch` remain false. Original stage01 is preserved and remains outside this clearance; the user reports it unsubmitted. No job was submitted or inspected by this reviewer.

The earlier findings and hashes below identify the original review snapshot. F002–F004 and their causal limits remain unchanged. This closure performs no new general event, Singleton, sample, source, or trainer review. Its scope self-check is complete: only F001 and the corrected binding were verified, and no further correction is required before the main agent's authorized local diagnostic submission.

The unique prepared-event scheme, explicit Singleton method assignment, original timer/store capture, source-frame binding, ABBA order, and retained paired profiler execution have no identified source-level defect. These are source-review conclusions; no CUDA event allocation, native callable execution, or causal effect has been verified by this reviewer.

This review writes only this record. It does not change the diagnostic script, stage, core, trainer, prior L2 review, prices, or routing. No GPU, platform, authentication, SSH, submission, branch review, or broad test is performed.

## Inspected artifacts and bindings

Repository: `/data/ycfeng/Frontier/.worktrees/step5-preview`.

Task: `task_memory/task_2026-10-15_step5_preview_h800`.

Retained evidence: `/data/ycfeng/tmp/d31_direct_profiling_20261031_01`.

Current cleared diagnostic stage: `/data/ycfeng/tmp/d31_source_event_probe_20261031_02/stage`. Original review stage: `/data/ycfeng/tmp/d31_source_event_probe_20261031_01/stage` (preserved). The following inventory records the initial review snapshot; final hashes are above.

| Artifact | SHA-256 / inspected scope |
| --- | --- |
| `design_2026-10-31_item2b_source_timing.md` | Lines 9–39, retained evidence, hypotheses, experiment, and acceptance boundaries |
| Initially reviewed `event_allocation_probe01.py` | `f98f0f098936d66c50ab5b33a4fffd10e911c2c5e8871a7d1aceae6d8832844a` |
| Original stage01 frozen `profile_artifacts/event_allocation_probe01.py` | Same hash as the initial scratch script; original manifest binding matched |
| `source_timing01.json` | `c29ad2685e23083f3227e3bf6dc5b5de1ee39d56733ae491ec15f504ec1091f3` |
| `source_cv_reproduction01.json` | `d42e3b59fd2352db1a2483bbdd311b02edc234150abde002eb498a7dbec0b084` |
| `reproduce_source_cv01.py` | `fa6c2c155004d71cd998d5c3770cdc5a3d54cd47b695a55830f9988b9aae95f5`; inspected, not executed because it writes its receipt |
| `inspect_source_timing_remote01.py` | `df1c1b55281977a014641f6bd57a0383ee2117a83e0ca14f38a4b639d2feee05`; inspected locally, no remote operation |
| Diagnostic `stage/manifest.json` | `99298cd157bdc3db105c225d43566d40b1c0bb8a664e9cc850e3a06b687cd764`, as recorded by readiness and verification |
| Diagnostic readiness | `ready01.json`, `verification.json`, `dry_run.log`, `profile_plan.json`, and the frozen worker command |

Actual source inspected: `frontier/profiling/common/{device_timer.py,cuda_timer.py,timer_stats_store.py,l2_cache.py}`, `frontier/profiling/utils/{singleton.py,__init__.py,record_function_tracer.py}`, `frontier/profiling/moe/{moe_wrapper.py,moe_impl.py,inputs.py}`, and frozen `tests/integration/step5_profiling/run_on_worker.sh`.

The diagnostic manifest binds source commit `16d83e797ec6f8d6c2041f97455a94a1e8f3212e`, model-config hash `e535c5c9e6385e5c39d55daf346fc0b42dd93496bf5e540ea442168b2524bb63`, and image digest `f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`. Targeted manifest hash checks matched the script, three inputs, DeviceTimer, TimerStatsStore, Singleton, MoEWrapper, and MoE implementation. The full 7,733-file check and dry run were accepted as the main agent's recorded results and were not repeated.

Requirements reread: `requirements.md:108–116` (October 31 continuation and key-decision review), `:181–183` (D31.5, unchanged CV at most 5%), `:187–189` (D31.7, no new qualification machinery), and `:207–213` (D31.10, no whole-step table as prediction evidence). Relevant current plan/progress: `plan.md:197–205` and `progress.md:278–285`. The relevant glossary and dummy-weight ADR were checked; neither changes this diagnostic's scope.

## F001 — P1, closed: the original baseline bypassed the inference context

Locations: `event_allocation_probe01.py:47–55,80–81`; `moe_wrapper.py:1047–1075,948–1019`; `moe_impl.py:337–351`; frozen `run_on_worker.sh:84–94`.

The original producer enters `MoEWrapper.profile()` under `@torch.inference_mode()`, then creates the source tensors, binds the selected frame, and invokes `_profile_cell_callable` through `_profile_position_cell`. The probe instead materializes hidden states and calls `_profile_cell_callable` directly from an undecorated `main()`. Neither the probe nor its worker launcher establishes an inference context. An AST check found zero `inference_mode` or `no_grad` references in the reviewed probe.

The private callable does not supply the missing context. `.eval()` on the gate is a different setting and does not establish the original inference context. Consequently, both event variants and both KERNEL_ONLY repeats execute in a different environment from the retained source producer. Even if a native gate has non-trainable parameters, the original inference-state contract is still absent. This review does not assert that extra kernels necessarily result; the source mismatch itself prevents calling this the original baseline.

**Original remediation, now completed by the targeted closure above:** in the diagnostic script, restore `torch.inference_mode()` around source tensor materialization, binding, and all variant executions. Apply the same context to baseline, prepared events, and KERNEL_ONLY; leave wrapper construction and the original warmup/repeat/timer logic unchanged. This is a task-script correction, not a core timer repair. A `no_grad` substitution does not reproduce the explicit original mode.

Then regenerate the stage through the existing staging mechanism and bind the corrected script hash. Recheck only the affected script compilation, payload binding, and existing exact three-case dry run. The current frozen script and readiness hash must not be treated as reviewed for submission after an unbound scratch edit. No broad test, branch review, trainer change, or GPU measurement is needed to resolve this finding.

## F002 — Event ownership, Singleton method, and store capture pass source review

Locations: `event_allocation_probe01.py:44–46,58–85`; `device_timer.py:29–45,65–105`; `timer_stats_store.py:7–55`; `singleton.py:7–17`; `moe_wrapper.py:327–365`.

- **Singleton:** constructing `TimerStatsStore(profile_method=...)` again does not rerun initialization. The explicit assignment to `store.profile_method` before wrapper construction correctly addresses this. Wrapper and its gate timers obtain that same existing store. The CUDA_EVENT helper switches to RECORD_FUNCTION for paired counts and restores the original method and clears statistics in `finally`. The subsequent KERNEL_ONLY case explicitly assigns RECORD_FUNCTION, so it does not inherit CUDA_EVENT by accident.
- **Unique events:** each prepared variant creates 88 distinct real Event objects. Each is recorded once for initialization and synchronized before warmups; then the factory supplies it to exactly one original constructor request. It is never supplied to another warmup, endpoint, or sample. The initialization record is intentionally overwritten by that event's one diagnostic record. All events remain referenced until duration materialization. Exact consumption and unexpected-consumer assertions are present.
- **Count:** two native scopes times two endpoints times `(2 warmups + 20 event calls)` is 88 events. The 20 paired RECORD_FUNCTION calls construct no DeviceTimer events. A complete CUDA_EVENT variant therefore invokes the selected gating callable 42 times, not 22: two warmups, 20 event measurements, and 20 paired profiler calls. A KERNEL_ONLY variant invokes it 22 times. The probe preserves this original helper behavior.
- **Store capture:** replacing only `TimerStatsStore.get_stats` materializes event pairs after the helper's device synchronization, appends the resulting float lists, and calls the unchanged `get_stats_from_times`. Warmup statistics are cleared before capture; preparation records never enter the timer store. Expected CUDA_EVENT capture is one mapping with 20 samples for each of the two scopes. RECORD_FUNCTION bypasses this method, so its `event_samples_ms` is correctly empty and its samples reside in the native profiler trace.
- **L2 and scopes:** the helper retains two original warmups without explicit eviction, then eviction before each active event or profiler call. The gate's existing two timer boundaries and the tracer's existing four untimed prime kernels remain. The experiment does not turn every scope into an independently cold-L2 operation.

The global Event patch remains active during the paired trace, but the store is in RECORD_FUNCTION and the selected gate does not request events in that phase. Any additional Python Event consumer would fail the exact-budget assertion instead of silently reusing an event. Runtime confirmation of that budget remains pending.

## F003 — Source-frame binding passes; retain the precise comparison scope

Locations: `event_allocation_probe01.py:18–28,47–55,86–92`; `inputs.py:14–59,93–109`; `moe_impl.py:280–320,333–351`.

| Diagnostic case | Input identity | EP / selected source lane | Physical / live rows | Runtime context | Variants |
| --- | --- | --- | --- | --- | --- |
| H20032 active dummy source | `h200_32_prefill_00000` | 16 / 1 | 1 / 0 | `standalone_legacy` | CUDA_EVENT B, P, P, B |
| H20064 active source | `h200_64_prefill_00000` | 32 / 0 | 6128 / 6128 | `standalone_legacy` | CUDA_EVENT B, P, P, B |
| H20032 all-dummy source | `h200_32_prefill_00001` | 16 / 0 | 1 / 0 | `standalone_legacy` | KERNEL_ONLY B, B |

All cases deliberately use the resolved `88-90` group. The gate is the native FP32 `GateLinear` plus native Simulated position-cyclic router; BF16 describes the selected expert group and hidden-input configuration, not an FP32-to-BF16 router substitution.

The input reader validates contiguous source lanes. The probe binds that selected frame before timing and passes its runtime context for every call. Native gating enters `set_forward_context` with the frame's padding mask and `set_routing_positions` with its signed positions. Dummy frames have one physical row, an all-padding mask, and no logical request; the active frame has 6128 non-padding positions from its actual interval. Wrapper rank zero does not replace the selected source lane in this source-local path. No expert preparation, gathered expert execution, or input-quantize scope is added.

Within each case, one wrapper, weight initialization, hidden tensor, and frame binding are retained for all variants. ABBA reduces simple ordering drift. Event initialization happens before the warmups and active loop and its extra records are not timer samples. The prepared factory also changes Python constructor dispatch and retains a pool of initialized objects, so a positive result supports the event allocation/initialization intervention as a whole; it cannot separately quantify Python dispatch, driver allocation, and GPU execution without further evidence.

The frozen inputs are the concrete original identities shown above. Shape assertions alone would not identify arbitrary replacement inputs, but the current payload hashes and serialized `input` records preserve the actual frame content. Native installed-source facts are collected by the existing gate verifier. No new source receipt or full provenance inspection is required here.

## F004 — Retained evidence supports the experiment, not an established timer cause

The read-only reproduction matched the persisted FAIL receipt exactly: 20 scopes exceed the unchanged 5% CV gate. The timing summary contains 32 operator observations from 16 source traces across three original runs. Every traced scope has 20 calls and a constant positive per-call kernel count. Recomputing the small retained call arrays reproduced all 32 kernel summaries and all eight KERNEL_ONLY original duration summaries to the existing `1e-12` tolerance. Raw cloud traces were not reopened.

| Relevant retained `88-90` observation | Original duration CV | Paired kernel CV | Interpretation |
| --- | ---: | ---: | --- |
| H20032 active dummy, gating linear | 146.4681% | 8.4558% | Event instability is large, but paired kernels also fail; event initialization need not repair both. |
| H20032 active dummy, routing top-k | 27.7349% | 3.0677% | Scope-gap contribution is plausible; not causally identified. |
| H20064 active, routing top-k | 108.5938% | 1.1903% | Event median 44.880 us versus kernel median 26.704 us; paired mean device gap 14.867 us. |
| H20032 all-dummy lane 0, gating linear | 12.3261% | 12.3261% | After the first observation, CV remains 12.4114%; a first-call-only explanation fails. |
| H20032 all-dummy lane 1, gating linear | 9.0872% | 9.0872% | After the first observation, CV remains 9.2227%; the planned repeat samples only lane 0. |

The design's 130.31%/2.96% example belongs to group `3-87`; it is not the exact BF16 `88-90` baseline selected for this experiment. This is not a reason to add another case. Interpret the three planned cases against their matching group and lane.

Original individual CUDA_EVENT samples were not persisted. The paired profiler executes different calls after event measurement. Its kernel sums and device gaps therefore cannot locate the original event outlier or prove that the original event failure was host work. The retained trace-to-row mapping uses sequential execution, unique mtimes, scope counts, and exact KERNEL_ONLY summary reproduction; CUDA_EVENT rows have no corresponding raw-event equality proof. The design states this limit appropriately.

## Historical pre-run disposition and minimum next action

1. F001 is closed on the corrected scratch script and frozen stage02, with the final hashes above. The main agent may proceed with the previously authorized one-H200 diagnostic using that exact stage and readiness binding.
2. The corrected stage retains the same three cases and ABBA/two-baseline design, which are sufficient for the bounded diagnostic submission. Preserve all 20 event samples per scope, each paired trace, and every variant, including failures. Ten variants produce ten native paired traces; associate each trace with case and order before interpreting it. Explicit CV and quality verdicts can be derived from the retained unchanged statistics during analysis; the script's COMPLETE marker means collection finished, not that any quality gate passed.
3. A consistent change in both prepared variants relative to both baselines supports an event allocation/initialization contribution in that case. A quality pass alone is not proof of cause. If the effect is inconsistent, or the matching baseline no longer reproduces the symptom, report the event hypothesis unconfirmed. KERNEL_ONLY sustained variation remains a separate diagnostic outcome.

This experiment supplies no production admission, fitted support, price publication, routing switch, timer repair, or G/E accuracy result. It does not reopen the prior 169-candidate L2 disposition. Any core timer behavior change requires the separate design/review already required by the main design.

## Verification and review limits

Reviewer commands used `/usr/bin/python3 -B`, Python 3.10, standard-library AST/compile, JSON, SHA-256, statistics, and CSV parsing with `csv.field_size_limit(64 * 1024 * 1024)`. The CV replay duplicated the existing writer's selection in memory and asserted exact equality with its retained receipt; it did not execute the writer. Result: receipt equality PASS, unchanged admission gate FAIL with 20 rejected scopes. Small-array reconstruction: 32 summaries and eight KERNEL_ONLY source summaries PASS. In-memory script compilation PASS; inference-context references zero. Targeted frozen script/input/source manifest bindings PASS.

No probe, worker script, remote reader, source reproduction writer, stage builder, dry run, full hash verifier, GPU callable, or trainer was executed. Timing values are observations from retained evidence. Host launch stalls and allocation costs remain hypotheses. Event uniqueness and method/capture correctness are established by inspected control flow, pending actual runtime receipts.

The diagnosing-bugs workflow was used to inspect the existing reproducible symptom and test whether the proposed one-variable intervention preserves its source conditions. Implementation, GPU reproduction, and regression-test phases are intentionally outside this user-authorized review.

## Initial bounded check-progress self-check

Current mainline: retained source diagnosis -> correct the concrete diagnostic -> observe the three cases -> decide the timing hypothesis. This review and its actionable finding complete the requested review milestone; diagnostic correction and GPU observation remain TODO for the main agent. Prior L2 work and parallel trainer/decode work were not re-reviewed.

D1 HIT: one filename-discovery command accidentally traversed the broader temporary root and produced unrelated names and permission errors. It read no unrelated file contents, changed no files, and was not repeated; subsequent discovery was confined to the two known D31 diagnostic directories. D2–D7 CLEAR within this bounded review: no retry loop, side implementation, repeated L2 checks, extra cases, or deviation from the requested diagnostic. S1–S6 show no task-plan defect requiring a scope or acceptance change. Branch A: stop broad discovery; follow the concrete F001 correction and existing affected checks. No additional checkpoint or task document is written.

The initial stage01 hold was resolved by the targeted closure above. The correct 88-event/Singleton/store control flow and the absence of original per-sample event evidence remain the material boundaries. Only corrected stage02 is cleared for the bounded diagnostic submission.
