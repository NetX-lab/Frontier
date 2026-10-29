# Item 5 collective experiment review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Record Hypatia review and revised experiment scope. |

Reviewer: Hypatia (`01a1875d-ec4e-7890-bf6b-c35e8f1753d3`), read-only Codex agent.
Baseline: `00ac4064`. Inspected design, native source, retained raw DP4 profile, measured
backend, and EP barrier pricing. No platform/GPU operations or file edits by the reviewer.

Initial verdict: **Revise**.

| Finding | Disposition |
| --- | --- |
| P1 allocating versus supplied-output combine; ordinary versus registered input | Six base/derived source files match. Historical symm/batch-invariant modes are false; native launch has no override and matching RING_LL kernels. Inherited environment remains a limitation. New selected API experiment records branch/buffers and uses a separate same-worker allocating control. |
| P2 whole-graph event amortization cannot identify native kernel cost | Retain kernel and graph launch time bounds in the existing independent untimed pass. Event increase alone never admits price. |
| P2 into-output op spelling is unsupported by measured backend | No prediction table change in this experiment. A later export must preserve native_op/buffer provenance while mapping mathematical semantics, and CPU-load the actual candidate. |
| P2 chosen statistic must pass within-pass CV; failed rows must not be pooled | Sample CV per operator/shape/mode/pass on 30 repeats. Raw failures retained, no blanket republish. |
| Group-min statistic needs DP endpoint agreement | Diagnostic only; TP endpoint spread is not DP evidence. |

Evidence: `evidence/d31_item5_devtl_20261029/collective_source_comparison.json` and
`raw_collective_statistics.json`. No new payload/group-size bug or whole-step prediction
input was found in the inspected paths. Revised-design review: **Proceed**, no blocking P1/P2 in the narrow experiment. The reviewer accepted the disabled-symmetric-memory scope, separate allocating control, kernel-boundary diagnostics and explicit non-admission. Code review of the two-file observation change: **No findings**. Reviewer checked capture-time observation, unchanged timed replay, soft timeline errors and the regression assertions; `git diff --check` passed. Parent focused suite: 221 passed.
