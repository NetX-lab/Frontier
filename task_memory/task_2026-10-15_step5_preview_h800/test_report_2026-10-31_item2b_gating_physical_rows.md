# Physical-row gate correction: code and CPU verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Complete ordinary core review and retain production cache/runtime and evaluator checks; candidate fidelity and numerical execution are pending. |

The accepted Item 2b change prices the Step position gate projection with physical rows, matching its native matrix input. Routing and input quantization retain physical/live features. Complete selected measurement/layer identities are preserved, and only the new gate adds `feature_columns: ["num_tokens"]` to distinguish its duration/count cache keys. No D31.10 whole-step timing table, CV override or routing switch is introduced.

Candidate worktree: `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031`, branch `feat/step5-d31-gating-physical-20261031`, base `fa2164a7`. Exact source snapshots and commands are in `evidence/d31_gate_physical_20261031_01/source_snapshot01.json` and the retained implementer's report. Runtime Python is `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (3.10.6); every pytest uses the recorded `/data/ycfeng/tmp/d31_pytest/` basetemp, disabled cacheprovider/logging and a 30 GiB virtual-memory limit.

| Check | Expected | Observed | Status |
| --- | --- | --- | --- |
| Production cold/warm duration/count cache and exact source support | Gate keys change; other source keys reuse; missing physical/routing keys and conflicting count fail | 5 passed in 26.36 s | PASS |
| Existing affected regressions | No new failures | 122 passed, 1 existing skipped in 184.17 s | PASS with recorded skip |
| Actual P/D runtime query tests | Both builders use the shared operator schema | Initial 11 passed/3 environment failures; those 3 pass after dependency link in 25.68 s | PASS |
| Frozen-observation/candidate identity evaluator | Preserve original identities, quality, actuals and every row | 19 passed in 1.66 s | PASS |
| Ordinary Standards/Spec review and source gates | No actionable finding; small scoped core change | 0/0 findings, hashes match, 5 core modules below 2,000 lines, diff check passes | PASS |
| Fresh default fidelity | 77/77 identical, 519/519 cache names | Not yet executed; clean committed source required by the harness | PENDING |
| Real qualified-input candidate | Frozen heldout accuracy <=10%, count mismatch 0, exact reuse of unchanged operators | Six completed baselines and seed caches verified; candidate not yet launched | PENDING |

There are 160 distinct passing CPU checks across the core/runtime and evaluator slices, with one existing skipped regression. The first runtime failure log remains retained; its three FileNotFoundError failures came from missing collective-sim dependency discovery. Linking the absent `collective-sim/python` to the existing parent dependency resolves them without backend edits.

The independent evaluator review precedes this current-session ordinary core review. Two delegated reviewers and the original DECODE numerical reviewer returned HTTP 429; their unavailable results are not counted as review passes. The current session finishes their remaining scope from the saved artifacts without repeating completed fitting or successful tests.

Both original qualified DECODE fits completed normally on frozen core `359e142a`: H20032 at 2026-10-31T12:07:56Z, H20064 at 12:09:25Z. Saved outcomes are 738/738 qualified/supported with maximum error 4.5439679%, and 1135/1145 with maximum 7.3477957%; both count mismatches are zero. Independent saved-result arithmetic review is pending. These are operator checks, and neither actual position-priced schedule coverage nor fresh G/E acceptance is established.
