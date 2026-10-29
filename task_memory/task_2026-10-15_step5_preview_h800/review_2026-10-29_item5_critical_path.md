# Review: D31 Item 5 phase analysis

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Record the independent analyzer review, P2 repair and final validation. |

## Component and inspected artifacts

Reviewer: Codex agent Ohm (`01a1871a-6741-76d2-81e1-3519bbc2c505`). Scope: `tests/integration/step5_pd/native_decode_critical_path.py` and `tests/unit/test_native_decode_critical_path.py`, after `abdf2fda`. The review covers diagnostic DP4 phase attribution, not simulator prices or native/G accuracy acceptance.

## Finding and remediation

P2: matching collective sequences and a small closure residual did not prove that a forward was complete. When every rank was truncated at the same position, all could be accepted together. The analyzer now takes required `moe_layers` from its input and requires the configured dispatch/combine count and exactly one terminal TP logits AllGather for both the reference and each candidate rank. The stage model has 88 backbone MoE layers. No model-specific count is hardcoded.

## Validation and disposition

The independent reviewer ran the three added truncation/count regressions: 3 passed, 5 deselected; P2 closed, no remaining concrete issue. The lead's full relevant set passed 24 checks; the retained DP2 export still matches 26 groups and excludes three mixed groups. Its complete step records and summary are unchanged, with maximum closure residual 0.003111328129307367 µs. Commands and environment: `test_report_2026-10-29_item5_device_timeline.md`. Retained machine-readable evidence: `evidence/d31_item5_devtl_20261029/review_regression.json` and `pytest_critical02.log`.

DP4 trace coverage and clock alignment remain to be verified on the running campaign. Minimum-peer collective duration is a diagnostic estimate and is not an admitted transport profile. No Frontier source or prediction input changed.
