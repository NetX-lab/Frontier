# Concrete script review 01 — same-pass source-event attribution

Reviewer: `reviewer` subagent `ses_e6a8f418bffeuWjvBmBB6HECBH`, 2026-11-01. Static, read-only review; the reviewer could not run commands or write files.

Inspected: the design `design_2026-11-01_item2b_source_event_attribution.md`, conditions C01–C04, requirements/plan/progress, the runtime and association scripts and their staged copies, the CPU checks, the fixture trace and the package evidence. The production call chain is the clean `16d83e79` checkout. The reviewed bytes are kept in `/data/ycfeng/tmp/d31_source_event_attribution_20261101_01/reviewed01/`. SHA-256 prefixes: runtime `552a6342`, association `0b88ce43`, lifecycle `b6362a9f`, fixture `a0bdab9c`, build `fa5f2faf`.

## Verdict: FAIL. Package 01 (`item2b_source_event_attribution_20261101_01`, manifest `87da57bb…`) is not submitted.

| # | Severity | Finding | Fix applied |
| --- | --- | --- | --- |
| 1 | blocker | If stopping the profiler or querying its state failed, the failure was only recorded and the native RECORD_FUNCTION pass still ran, possibly with the added profiler still on, so two profilers could nest. | `disabled()` returns True only when torch confirms the profiler is off. At the native stats boundary, `close()` raises `AddedProfilerStillEnabled` when it is not confirmed off. A failed start also stops the profiler or raises. |
| 2 | blocker | A missing correlation could still give ASSOCIATED, for example a memcpy without a correlation id. Launches excluded by the strict boundary test and unowned activity were not checked. | A device-work call with no correlation is now a reason. So is a same-thread runtime call that crosses the annotation boundary. So is any unowned activity on the bound stream inside the timed window, unless its only launch ended before the annotation started. |
| 3 | blocker | Overlapping device activity did not change the verdict, against C04. | Overlap larger than 1 ns, Kineto's export resolution, is now a reason. Gaps and residuals stay signed. |
| 4 | blocker | The device/stream check only tested that the activity was consistent. It did not tie the activity to the stream that recorded the event pair. | The added tracer's existing priming step is wrapped in the `d31attr|stream_marker|0` annotation, and the torch current stream is captured there and at every timer enter and exit. Binding requires full identity and matching captures; otherwise the sample is UNVERIFIED. |
| 5 | should-fix | Exception cleanup after a warmup failure could start the added profiler. The tracer constructor was outside the failure isolation. | The tracer starts at the first L2 eviction after the post-warmup clear; that phase requires exactly `WARMUP_STEPS` completed runs. The constructor is now inside the isolation. |
| 6 | should-fix | The CPU launch "gap" was a start-to-start interval. | Gaps are now end-to-start after sorting by time (`cpu_launch_end_to_start_gaps_us`). |
| note | — | `torch.cuda.empty_cache()` between groups is not in production. | Removed. |

The reviewer confirmed the normal path statically. Wrapper kwargs, precision/FP8 resolution, device binding, inference mode, all four frames, 2 warmups/20 samples, L2 eviction and the store lifecycle are preserved, and the CE observer starts and stops at the correct boundaries. Measuring lane 1 alone and the ABBA repetition are differences the design allows. They do not reproduce the process state of the full producer sequence.

Revised package 02: `item2b_source_event_attribution_20261101_02`, manifest `64783bea9b92e47409b4f2642ce1f767b26a5a84f048def8aaf17baf2011be34`. Re-review is requested from the same reviewer session.

## Re-review 02: FAIL; package 02 not submitted

Same reviewer session, static review. Bytes reviewed are kept in scratch `reviewed02/`: runtime `aeba3b4b`, association `85e567ab`, lifecycle `cc261ca7`, fixture `84aaa3ad`; package 02 manifest `64783bea…`. Five of the six original findings are closed; finding 2 is only partly closed.

| # | Severity | Finding | Fix applied |
| --- | --- | --- | --- |
| 1 | blocker | An orphan activity after the last owned activity and before the end event passed, because the unowned-activity check stopped at the end of the owned span. | The window now ends at the earliest bound-stream activity whose only launch started at or after the annotation end. In stream order, that activity comes after the end event. Any activity inside the window that is neither owned nor proven to be enqueued before the start event is a reason. If no later activity is proven, the window has no end. |
| 2 | should-fix | Evidence stat or save errors could replace a propagating native exception. | `exported()` records a `trace_stat` failure. `run_variant()` saves after a native exception inside its own try, logs `SECONDARY_RECORDING_FAILURE` to stderr and re-raises the native exception. On the normal path a save failure still raises. |
| 3 | should-fix | Binding failures and shared-correlation reasons reached only the operator verdict; rows could stay `associated: true`. | Binding reasons are added to every row and shared-correlation reasons to each row involved. `associated` is computed after both. |

Checks, CPU only. Lifecycle adds two cases: a native failure while the trace stat fails, and the `run_variant` failure paths. Result PASS. The fixture check adds three controls: a trailing orphan memcpy, binding failure on every row, and a shared correlation. On the real trace all 40 rows stay associated under the extended window. The trailing-orphan control returns ASSOCIATED on the `reviewed02` association code, which reproduces the defect, and UNVERIFIED on the fix. Result PASS, 16 controls.

Package 03: `item2b_source_event_attribution_20261101_03`, manifest `2fe13c53851d942838b2bd2095fa3ffc5cef33e47712e712f1139d39d06842dc`; runtime `03292a13`, association `b143a85b`. The second re-review was requested.

## Re-review 03: PASS WITH CONDITIONS; condition met before submission

Same reviewer session, static review of package 03. The bytes reviewed are kept in scratch `reviewed03/`. The reviewer confirmed that all three re-review 02 findings are closed.

| # | Severity | Finding | Disposition |
| --- | --- | --- | --- |
| 1 | should-fix (condition) | `run_variant()` saved before the caller assigned `record["row"]`. Every snapshot lacked the current row, and the final baseline row (group 88-90, index 3) was never saved. | `run_variant(record, observe_call, save)` now assigns `record["row"]` before it saves. The lifecycle check now confirms three things across eight sequential variants: each save sees the current row, the final snapshot holds all eight rows, and a native failure saves the record without a row. PASS. |
| 2 | note | The extended window can mark a correct sample UNVERIFIED. This happens when unproven activity from another thread lands on the same stream, or when a neighbouring activity has several launch aliases and so cannot bound the window. A correct sample can be rejected this way, but no wrong sample can be accepted. | No rule change. When interpreting results, "unowned device activities" means the order could not be proven. It does not mean the activity was proven to fall inside the timed interval. |

Package 04: `item2b_source_event_attribution_20261101_04`, manifest `20f418eec720fb02642aec2ead538fdda6abba9947ac5065effb586782f74297`; runtime `c261cc4d`, association `b143a85b` (unchanged from 03), lifecycle `395c594b`, fixture `ad4ed07d`. 7733 source files; staged scripts are byte-identical to the scratch copies; dry run PASS; `--gpus 1`, H200, step_main, non-preemptible, timeout 3600 s. The manifest's other `gpus: 32` entry is the plan's serving-topology metadata for h200_64 and does not request GPUs. Packages 01–03 were never submitted.
