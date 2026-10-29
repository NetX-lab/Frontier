# Item 5 collective scope review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Close the queue diagnostic with no price admission; resume Item 4 step 4 from retained evidence. |
| 2026-10-29 | Archive Godel's no-price decision and smallest follow-up diagnostic. |

## Component, reviewer and evidence

Component: D31 Item 5, stage04 collective experiment and price admission.
Reviewer: Codex agent Godel, `01a187ab-4e71-70a2-93de-c75a2bf6e41e`.
Inspected: canonical collective report; 138 raw measurement rows and 276 computed
median/CV statistics; gpu_repeat, time_call, kernel_names; EP timing and transport
follow-up evidence. The reviewer performed no edits or GPU/cloud operations.

## Disposition

Proceed with **no price admission**. The 27 single1 DP passes have 26 max-rank CV
failures and 25 group-min CV failures. The b32 BF16 dispatch pass 1 max-rank CV
is 4.99888%, but its measurement scope is still insufficient for pricing.
No evidence establishes a simulator numerical correction or proves that current
operator prices overcharge. Do not charge the whole graph-event difference per
collective.

The independent profiler pass lacks numeric alignment and queued sleep. Its first
kernel cannot identify the timed difference. DP-group sleep budgets differ across
the eight rails (b16 BF16 pass 0: before5 197–477 us; single1 205–438 us); this is
not a measured start skew. Queue-held flags alone do not prove identical rail
concurrency. Original logs establish Stepfun-IB/GDRDMA, with no Socket data channel.
This is transport initialization evidence, not measured bandwidth.

## Remediation and verification

The lead accepts one queue-matched b16 BF16 dispatch 1-call/5-call diagnostic,
defined in the final section of `design_2026-10-29_item5_collective.md`.
Normal numeric passes remain unprofiled. Diagnostic passes reuse actual gpu_repeat
and retain queue failures. GPU clocks are rank-local; CPU launch ranges are not GPU
graph boundaries. Kernel-contained delay still needs peer-entry/proxy attribution
before any price change. Completed native timeline and phase/count work stay closed.

The same reviewer then inspected the concrete final design and returned Proceed
with no fatal finding. Required formulas: whole event T = gpu_repeat per-call time
multiplied by the graph's calls_per_repeat; outer residual = T minus the selected
kernel envelope. T minus kernel busy also contains internal gaps and must remain
separate. Every call restores the count matching its prepared graph. Profiler entry
failures are agreed across the instance before replay; native timing exceptions
are not swallowed by observer handling. Exact head/tail, simultaneous rail starts
and intrinsic NCCL costs remain unverified. Patch review is pending.

## Implementation review and P2 closure

Godel reviewed the 247-line producer, 354-line unit tests and analyzer version
present during review. Producer: Proceed, no blocking finding. The analyzer's
partial-event path was P2: raw_events may legitimately preserve a row missing time
fields, while direct indexing aborted analysis. The lead added a completeness and
finite-time check before attribution; any partial event marks that sample
unverified and keeps the raw event/error. It does not silently remove the event.
Six direct checks pass, including three partial-event forms (missing end, null
scope timestamp and empty row). Exact formulas remain unchanged. Parent closes P2;
no remaining actionable finding. Fresh GPU execution remains unverified.

## Completed queue diagnostic — Franklin review, 2026-10-29

Reviewer: Codex Franklin, agent 01a187cd-58c7-7ca1-893f-379aecf7acbc. Inspected D31,
Item 5 plan/design and numeric/diagnostic analysis01, with lead's analysis02 correction
and runtime checks supplied separately. Read-only; no GPU, code or price change.

**Accepted:** no new collective price, stop this diagnostic branch, no repeat campaign.
Item 5 correction/G remains incomplete. Numeric single1 is slower, but max-rank CV fails
2/3 passes and group-min fails 3/3; the single CV-passing pass still lacks native operator
scope. Do not select it opportunistically or replace within-pass CV by CV of pass medians.
Profiler observations have only three repeats per pass, correlated across ranks; 864 rows
are not 864 independent repeats. Same-statistic profiler/numeric comparisons and drifting
before5/after5 baselines prevent unprofiled quantitative attribution. This does not prove
all drift was caused by the profiler. The 68–69 us/replay outer residual is compatible
with amortization but cannot be added to or subtracted from a price. Kernel time may include
peer/proxy waits; group-min is not an admitted intrinsic transport estimator.

The lead corrected the observed spin_kernel selector, verified 864 unique preceding
landmarks and unchanged duration fields, and retained six queue failures. Missing sleep
landmarks are therefore no longer a reason for rejection. Exact GPU graph boundaries and
cross-rank simultaneous starts remain unverified.

Next route accepted: Item 4 step 4's retained-evidence analysis, with Item 5 residual kept
open. Repair the real-batch/stage-end join first; then measure host run-ahead and split
Frontier's 112 ms. Batch queue depth two does not itself prove a bound on dummy graphs;
native mixed eager versus all-dummy graph cohorts must be distinguished. Design/review
precedes changes and G/E, then remaining Item 2b. No unverified correction is adopted.
