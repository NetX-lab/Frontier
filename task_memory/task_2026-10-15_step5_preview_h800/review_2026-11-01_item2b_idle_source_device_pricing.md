# D31.11a device-pricing review

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Record final clean source acceptance and two successful native packages; numerical admission remains a separate gate. |
| 2026-11-01 | P2 is implemented and analyzer-confirmed; source acceptance now waits for the separate qualification lookup correction and final committed-source checks. |
| 2026-11-01 | Record both review axes, reproduce and repair incomplete-copy association; physical_point role isolation and integration remain pending. |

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

Reviewer `ses_e69fbb42fffeojhfAoSHOKYoiP`: **FAIL**, two actionable findings.

1. **P1, incomplete-copy association**, `moe_wrapper.py:365–383`: the parser skips GPU activities without CPU launch links, but the new pricing caller only checks kernel counts. Missing memcpy launches can therefore produce an incomplete kernel-plus-copy price. Primary reproduced this with one missing copy launch: expected 0.0162 ms, accepted 0.0154 ms, 12 kernels and one skipped uncorrelated activity. Trace and result: `/data/ycfeng/tmp/d31_causea_orphan_copy_20261101_01/{missing_copy_launch.json,result.json}`. Remediation: the pricing caller rejects any unassociated activity; preparations with proven root-external launch links remain excluded. The production callable regression now injects this missing copy launch and requires failure. Targeted test result: 59 passed in 20.86 s. This closes the observed CPU counterexample, not native GPU association.
2. **P2, physical_point role isolation**, `step5.py:542–544`: role-specific source prices also apply to physical_point, but shared training dedup and registry selection can collapse PREFILL and DECODE sharing the same CUDA_EVENT input. Analyzer `ses_e69f6d709ffeKcnlt8Me5ExZ7x` confirms a real CPU regression with shared trainer/registry: P→D trains only P and rejects D's pricing declaration; D→P trains only D and rejects the old event price for P. The smallest complete repair reuses `prediction_cluster_type` in native-position CUDA_EVENT physical-point signatures, selected metadata, requested binding and both candidate selectors. Generic registry/hash, legacy and KERNEL_ONLY identities stay unchanged. Configured role selects policy; real source metadata selects idle/live; the chosen model's schema governs feature projection. Original core owner `ses_e6a2c1a6fffeba10ltmfDe3DiI` is implementing it and both cold/warm P/D order regressions. No suppression, role restriction or fallback is approved.

The initial frozen Spec review remains FAIL as recorded above. Its P1/P2 findings are subsequently remediated at CPU level. Corrected qualification review and final clean-source verification now complete; this does not establish native timing or numerical admission.

Analyzer reproduction evidence: `/data/ycfeng/tmp/d31_causea_role_repro_20261101_01/{reproducer.py,original_command.sh,observed_output.txt,evidence.md}`. These preserve the previously executed broken-source test; the export did not rerun it. Synthetic P idle target is 0.007 ms and D event target 0.0101 ms. The test shares real trainer/dedup/registry state but isolates disk caches, loader and unrelated linear work and injects the actual registry-selected model at the prediction boundary. Full requested-binding construction and CLI are not covered by that before-fix probe; the remediation regression must cover actual binding selection.

## P2 remediation confirmation

Core owner completes the eight-file role repair and reports 10 genuine shared-manager/cache/registry checks PASS for P→D/D→P, absent/explicit physical_point, cold/warm without refit, actual requested binding, both selectors and three source operators. Wrong role/source/layout/physical width remain rejected. Synthetic P idle is 0.007 ms; P active and D values remain 0.0101 ms. Evidence: `evidence/d31_idle_source_device_activity_20261101_01/review01_p2/` and the core test report. P1 source/test hashes are unchanged.

Analyzer `ses_e69f6d709ffeKcnlt8Me5ExZ7x` returns **CONFIRM, no required changes**. The central role-binding predicate propagates through FFN dedup, shared duration/count metadata, requested binding and both selectors. Effective coverage is normalized only for role-bound native-position CUDA_EVENT points; original facts/rows and generic hash/registry remain untouched. Complete measurement identity continues to salt/validate warm caches. Legacy/non-position and KERNEL_ONLY identities are unchanged; feature projection follows the selected model declaration, not role alone.

The author total is247 unique PASS/36 SKIP from affected04 plus a corrected fixture-file rerun, not one fresh full run. The analyzer only inspected static source and saved tests. The separate quantize lookup finding is now remediated by actual CE/KO RED2→GREEN2 and98 relevant tests. Primary fresh combined345 PASS/36 SKIP and corrected qualification Spec PASS supersede the partial CPU totals for final source acceptance; native timing remains unverified.

## Primary acceptance limits and next checks

1. DONE: all actionable source findings repaired; fresh14-file345 PASS/36 SKIP on clean604385e0.
2. DONE at CPU level: analysis/consumer/fitting use the same row-specific statistics/target/identity and retain raw event verdicts; corrected qualification Spec PASS.
3. DONE: clean604 versus saved acceptedcabcff41,77/77 identical,519/519 cache names,clean provenance/comparator0. Baseline was not rerun. Only21 exact tested blobs are committed on main as083f1ac1.
4. DONE for native controls/receipts: both unchanged-stager packages pass four dry runs, then both authorized1H200 jobs and replicas Succeeded. All324 CSV cells/6480 pairedsamples and sixstatistics/kernelcount pairs pass verification;324 rawtraces remainpersonal cloud. See `test_report_2026-11-01_d31_11a_native_packages.md`. This is not independent replay of everytrace or numericaladmission.
5. NEXT: complete native numerical qualification/heldout and analyzer confirmation, then actualpositioncoverage/routing review/cleanG-E. None is inferred from CPUsource or native control/receiptPASS.
