# D31.11a device-pricing review

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Record frozen core Standards review; Spec and qualification integration remain pending. |

## Scope and evidence

- Fixed pre-change commit: `33980177625b84b6d4a55043a659e61140d22810`.
- Diff artifact and source snapshot: `evidence/d31_idle_source_device_activity_20261101_01/review01/{change.diff,manifest.json,snapshot/}`; 15 changed core/test files, including the new pricing module and tests.
- Origin: `requirements.md` D31.11a/b, `plan.md` Item 2b and tickets 10/16/22. Design: `design_2026-11-01_item2b_idle_source_device_pricing.md`.
- Frozen review excludes the concurrently edited analysis, qualified-fit and consumer files. Those must be checked after integration.
- Author evidence: 236 passed / 36 skipped; 77/77 identical metrics and 519/519 equal cache names against saved `cabcff41`. Dirty source caused comparator exit 1; clean provenance is not accepted.

## Standards

Reviewer `ses_e69fb88afffe9zCE25B7qo21O1`: **PASS, no actionable findings** on the frozen core diff. Shared pricing selection and derived target/identity are centralized; actual live rows reach both predictor paths. The producer reuses the existing paired RECORD_FUNCTION pass and device-activity parser. No new flag, fallback price, cross-width reuse or whole-step time table was found.

This was a static review only. The reviewer read saved verification evidence but did not execute tests, inspect GPU/platform/cloud/SSH state or assess the concurrent qualification changes.

## Spec

Reviewer `ses_e69fbb42fffeojhfAoSHOKYoiP`: pending. Source acceptance and GPU submission remain pending this result, integration checks and any required remediation.

## Primary acceptance limits and next checks

1. Apply all actionable findings and verify the affected scenarios before committing source.
2. Integrate analysis, whole-cell consumer and qualified fitting with the same row-specific statistic and duration/count identity. Retain raw event verdicts; never reinterpret old event statistics as device measurements.
3. Run a clean candidate default-fidelity check. The saved scheduler candidate at `77b1cbac` is a valid pre-change baseline: `git diff --stat 77b1cbac 33980177625b -- frontier tests/e2e/refactor_fidelity` returns no differences. This avoids rerunning an unchanged 77-case baseline merely to change its commit label.
4. Stage new source bytes and verify both full native inventories before submission. Neither the static review nor CPU/fidelity results establish actual device CV, association, numerical admission, position coverage or G/E acceptance.
