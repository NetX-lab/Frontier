# D31 A3/D count-domain and shared runtime review

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | Close the ordinary runtime review after empty-kind and linear-query corrections; verification remains separate. |

## Scope and disposition

Reviewer: Volta, `01a18902-1b1b-7ad1-b6b3-c061892cc727` (ordinary Codex
review). Base: `4a07ce706f1c`; clean source/test candidate:
`27b6609f4722dbdf5489290cda69f7d5df9379d4` (final parse follow-up included).

Inspected the eight changed/new core files and four test files listed in
`evidence/d31_item2b_curve_runtime_20261029/runtime02_snapshot.json`, against
requirements D31.7/D31.10 and `design_2026-10-29_item2b.md:200` onward.
Review includes actual role/family construction, ordered-count admission,
source-first measurement identity preservation, expert-first binding selection,
paired count ownership, ordinary communication and both result types.

Final Standards: no actionable findings. Final Spec: no outstanding findings.
This is source review, not H200 timing, canonical coverage or accuracy acceptance.
The reviewer did not execute tests or modify source.

## Findings and corrections

| Finding | Correction | Verification |
| --- | --- | --- |
| P1: empty-local and all-dummy launches share zero-count RF features and could reuse the wrong exact duration/count. | Preserve exact lookup per empty kind; overlay paired estimators only after admission; retain original model identity and normal count recording. Runtime alias includes empty kind. | public10: .05ms/count1 and .09ms/count2 through actual shared P/D callers, including repeated queries. |
| P2: ordinary linear operators in curve execution still required exact widths. | Apply legacy exact enforcement only to the selected physical-point role/family; ordinary norms/shared/merge retain their linear contract. | public10: width8 query from ordinary linear measurements at widths4/16/32. |

The same reviewer checked the final phase/count and native-binding ambiguity
assertions. public11 passed phase/count checks before failing at construction of
its alternate identity (string used as dict). The reviewer acknowledged missing
that fixture error in the initial static review. The final fixture parses via
`_measurement_identity`, deep-copies, changes `native_source`, and serializes via
`_canonical_measurement_identity`; both public callers must reject the new
ambiguity even after a successful cached query. Registry changes are restored.
Final serialization and both binding-parse follow-ups find no actionable issue. Test/fidelity results
are recorded in the accompanying test report, not inferred from this review.

## Module boundary and remaining acceptance

The shared count-domain owner is185 lines; Step-specific model/communication
selection is168 lines. Training1931, MoE predictor1916, Step704 and routing-workload881
remain under the2000-line guideline. Disaggregation3018 retains its existing
exception (`docs/general/module-size-exceptions.md`); its additions only pass the
already-resolved role coverage to existing routing construction, and set role
config before the base constructor. No new subsystem is embedded there. Moving
those delegates alone would duplicate lifecycle ownership. The existing staged
measurement-family/CPU split remains the later boundary plan; no broad refactor
is included in this correction.

Default77/77 fidelity and affected regressions are complete in the test report.
Actual H200 observations with CV<=5%, held-out latency/count errors and intended
canonical input coverage remain separate acceptance steps. No whole-step timing input or routing switch is
approved by this review.
