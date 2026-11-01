# D31.11 runtime preparation02 completion archive

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Archive frozen preparation and static validation; no initialization/runtime execution. |

Task ID: `D31.11-runtime-preparation02`. Prepared, not executed.

## Deliverables

- Fresh scratch `/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01`: six input/receipt links; per-case `predictor_options02.json`, `init_preflight02/command.json`, `commands02/normal_command.json`, `commands02/runtime_command.json`, and empty `seed_manifest02.json`.
- Scratch `run_recovery_init01.py` and `observe_runtime01.py`: evidence-only reviewed recipe bindings to clean604; not imported/executed by validation. No launcher was created.
- This evidence directory: `frozen_manifest02.json`, `final_key_checks02.json`, `seed_inventory02.json`, `recipe_bindings02.json`, `normal_recipe_diff02.patch`, `observer_recipe_diff02.patch`, `static_check02.json`, checkpoint and dated static report with exact ordered post-admission commands.

## Observed validation

Exact604 whole-tree clean source and actual initialized clean collective-sim3dac verified; 469 source Python SHA checks, six byte-preserving input/receipt mappings, every option/argv field compared, nine original hook/function ASTs preserved. Four KO duration/count pairs miss under final options; one unchanged non-MoE sample exactly reproduces old `5a5ee2af` and moves to absent `a6731b6e`. Current demonstrated matching seed count is zero. Inventory contains 1148 `.pkl` files, including 30 old runtime prediction-cache files excluded from model seeds; no same-case filename conflict found.

Key check took 6.440s with 363756 KiB peak RSS; inventory took 1.625s; final static checks passed. Three script-only inventory failures are preserved in the report and corrected without production edits. No estimator creation, fitting, cache write, normal initialization, Simulator construction, workload/support wave, runtime/G-E, GPU/platform/network operation, commit or publication occurred. Parent/analyzer output files were not changed.

## Open limits and next decisions

A numerical admission remains pending; B is confirmed separately with the retained 9.090909% witness. Unchecked exact keys are unverified, not asserted hits or misses. Ordinary missing-key fitting remains the approved route; a fresh combined initialization may be expensive. Existing 7200s timeout previously left 141/146 original partial models and is not proven sufficient. Old accepted 187/163 completions and terminated runtimes remain preserved. Actual position coverage, raw domains, routing, clean G/E and E2E acceptance remain separate parent-owned gates. Combined numerical_admission, runtime_started and pricing_publication remain false.
