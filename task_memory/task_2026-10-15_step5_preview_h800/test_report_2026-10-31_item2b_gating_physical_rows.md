# Physical-row gate correction: code and CPU verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Verify clean candidate fidelity without rerunning the baseline; record saved-cache state diagnosis and completed pytest cleanup. |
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
| Fresh default fidelity | 77/77 identical, 519/519 cache names | Candidate cabcff41 passes all 77 cases against retained 359e142a; clean caches, no provenance or evidence findings | PASS |
| Real qualified-input candidate | Frozen heldout accuracy <=10%, count mismatch 0, unchanged estimator state and cache identity | Four PREFILL and H20064 DECODE fits completed; saved-result review proceeds from the existing candidate | PENDING |

There are 160 distinct passing CPU checks across the core/runtime and evaluator slices, with one existing skipped regression. The first runtime failure log remains retained; its three FileNotFoundError failures came from missing collective-sim dependency discovery. Linking the absent `collective-sim/python` to the existing parent dependency resolves them without backend edits.

The independent evaluator review precedes this current-session ordinary core review. Two delegated reviewers and the original DECODE numerical reviewer returned HTTP 429; their unavailable results are not counted as review passes. The current session finishes their remaining scope from the saved artifacts without repeating completed fitting or successful tests.

Both original qualified DECODE fits completed normally on frozen core `359e142a`: H20032 at 2026-10-31T12:07:56Z, H20064 at 12:09:25Z. Saved outcomes are 738/738 qualified/supported with maximum error 4.5439679%, and 1135/1145 with maximum 7.3477957%; both count mismatches are zero. Saved-result arithmetic review is complete as recorded in `review_2026-10-31_item2b_qualified_decode_models.md`. These are operator checks, and neither actual position-priced schedule coverage nor fresh G/E acceptance is established.

## Fresh fidelity and retained baseline

The existing command `evidence/d31_gate_physical_20261031_01/fidelity01/run_fidelity01.sh` runs only the clean candidate on `/data/ycfeng/envs/frontier-py310/bin/python` and compares it with `/data/ycfeng/tmp/d31_role_inputs_fidelity_20261031_01/candidate01`. The complete comparison is PASS: 77/77 identical, 519/519 cache names, zero new failures, missing cases, evidence gaps or provenance findings. The original baseline is not rerun. Exact manifests, results, log and comparison are retained beside the script.

## Saved duration-cache byte diagnosis

The first four PREFILL saved-result audits fail only their byte-invariance check for 19 unchanged duration pickles. Their cache names, full measurement/layer identities, training IDs/counts, predictions and count-pickle bytes are unchanged. `pickle_state_review01.py` compares the complete loaded estimator state, including every tree-node array, paired count estimator and physical/support metadata, against both the actual copied source in `cache_sources.json` and the completed qualified baseline: all 19 partitions have zero state differences; all recorded source SHA256 values match.

`prediction_family_trainers.py` recreates physical-row receipts and shared curve support, then atomically saves every loaded duration model. Thus exact estimator reuse does not imply an unchanged serialization byte stream. A second same-process serialization test retains unequal byte streams despite complete state equality, consistent with preserved differences in object-reference sharing. It does not claim canonical pickle encoding. Review generation02 requires unchanged complete estimator/source states and identities, unchanged count bytes, and no unchanged-operator CACHE MISS; the original generation01 failures remain intact. No estimator is refitted or prediction rerun for these audits.

Four completed pytest basetemp directories are removed after checking retained passing logs and active readers. `evidence/d31_gate_physical_20261031_01/cleanup02.json` records the exact paths and 838,938,624 allocated bytes released. Current candidate inputs, caches and all fidelity evidence remain active.
