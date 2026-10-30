# Item 2b MoE supplement selection review — October 30, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Close Standards and Spec review after the final active-count correction. |

Component: tests-only source-based MoE supplement selection and explicit-family analysis entry. Fixed pre-step commit: `9723ea6f6eb3b4d28d9c9401c0becf4fffd6410c`. Reviewed artifacts: `moe_curve_selection.py`, the scoped `moe_curve_analysis.py` diff, D31 requirements/current plan, and retained source/entry/counterexample evidence. Final code hashes are in `evidence/d31_item2b_moe_selection_20261030/verified_sources.json`.

## Standards

Reviewer: Erdos, `01a18c2e-9b32-7562-8652-528af7d72c0d`. Final disposition: **No findings**.

The corrupted prior-support count example now fails explicitly. All planning inputs are recomputed once through the actual source routing, including prior-only inputs. Source launch keys use one tuple representation. Symmetric packages can omit a pair, analysis labels the missing evidence, prediction counts use actual flags, and writes into either retained root or its child are rejected.

The final seven-line active-count correction uses the same candidate function at every call site and introduces no new interface or core change.

## Spec

Reviewer: Heisenberg, `01a18c2e-d1b4-7651-8666-97b94a9b6098`. Final disposition: **No findings**.

The initial symmetric-package problem is resolved by optional pair input and `NOT_COLLECTED`. The final P2 was that an unseen all-zero vector could make a partition look ready for active accuracy validation. `unseen_active()` now excludes zeros, while source/order pairs and empty launches remain separate. The reviewer checked the DP2/DP4 `empty06` script, results, logs and matching source hash. Both show zero unseen active vectors, one preserved pair, `NOT_AVAILABLE_FROM_RECORDED_INPUTS`, ready=false and estimated accuracy=false.

Native lookup, measurement quality and estimated operator accuracy remain later acceptance obligations. No software fixture admits a profile or establishes a position-priced schedule.

Standards findings: 0, no remaining issue. Spec findings: 0, no remaining issue. Both agents were closed after their final reports.
