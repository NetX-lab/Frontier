# Physical-row gate correction: code and CPU verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Close all six candidate fits and saved-result numerical/state reviews; start support generation02 with exact command relocation evidence. |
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
| Real qualified-input candidate | Frozen heldout accuracy <=10%, count mismatch 0, unchanged estimator state and cache identity | Six original candidate fits and saved-result reviews PASS: 2,205/2,219 qualified/supported, max7.347796%, count mismatch0; 39 fresh gate and99 unchanged partitions | PASS with explicit coverage limits |

There are 160 distinct passing CPU checks across the core/runtime and evaluator slices, with one existing skipped regression. The first runtime failure log remains retained; its three FileNotFoundError failures came from missing collective-sim dependency discovery. Linking the absent `collective-sim/python` to the existing parent dependency resolves them without backend edits.

The independent evaluator review precedes this current-session ordinary core review. Two delegated reviewers and the original DECODE numerical reviewer returned HTTP 429; their unavailable results are not counted as review passes. The current session finishes their remaining scope from the saved artifacts without repeating completed fitting or successful tests.

Both original qualified DECODE fits completed normally on frozen core `359e142a`: H20032 at 2026-10-31T12:07:56Z, H20064 at 12:09:25Z. Saved outcomes are 738/738 qualified/supported with maximum error 4.5439679%, and 1135/1145 with maximum 7.3477957%; both count mismatches are zero. Saved-result arithmetic review is complete as recorded in `review_2026-10-31_item2b_qualified_decode_models.md`. These are operator checks, and neither actual position-priced schedule coverage nor fresh G/E acceptance is established.

## Fresh fidelity and retained baseline

The existing command `evidence/d31_gate_physical_20261031_01/fidelity01/run_fidelity01.sh` runs only the clean candidate on `/data/ycfeng/envs/frontier-py310/bin/python` and compares it with `/data/ycfeng/tmp/d31_role_inputs_fidelity_20261031_01/candidate01`. The complete comparison is PASS: 77/77 identical, 519/519 cache names, zero new failures, missing cases, evidence gaps or provenance findings. The original baseline is not rerun. Exact manifests, results, log and comparison are retained beside the script.

## Saved duration-cache byte diagnosis

The first four PREFILL saved-result audits fail only their byte-invariance check for 19 unchanged duration pickles. Their cache names, full measurement/layer identities, training IDs/counts, predictions and count-pickle bytes are unchanged. `pickle_state_review01.py` compares the complete loaded estimator state, including every tree-node array, paired count estimator and physical/support metadata, against both the actual copied source in `cache_sources.json` and the completed qualified baseline: all 19 partitions have zero state differences; all recorded source SHA256 values match.

`prediction_family_trainers.py` recreates physical-row receipts and shared curve support, then atomically saves every loaded duration model. Thus exact estimator reuse does not imply an unchanged serialization byte stream. A second same-process serialization test retains unequal byte streams despite complete state equality, consistent with preserved differences in object-reference sharing. It does not claim canonical pickle encoding. Review generation02 requires unchanged complete estimator/source states and identities, unchanged count bytes, and no unchanged-operator CACHE MISS; the original generation01 failures remain intact. No estimator is refitted or prediction rerun for these audits.

Four completed pytest basetemp directories are removed after checking retained passing logs and active readers. `evidence/d31_gate_physical_20261031_01/cleanup02.json` records the exact paths and 838,938,624 allocated bytes released. Current candidate inputs, caches and all fidelity evidence remain active.

## Completed real candidate numerical review

All six original candidate fits end normally on fixed core `cabcff41`: H20064 DECODE at2026-10-31T14:59:27.702188Z and H20032 DECODE at15:03:57.926203Z; supervisor finishes15:03:57.943684Z. No fit or native collection is restarted. `models_state01.json` retains each exact timeout/Python command, cwd, declared environment and exit0. The saved-result reviewer is the current Codex session; this is not labeled an independent external review.

| Case | Role/method | Qualified / supported | Maximum relative duration error | Count mismatches |
| --- | --- | ---: | ---: | ---: |
| h200_32 | DECODE KERNEL_ONLY | 738 / 738 | 4.543968% | 0 |
| h200_32 | PREFILL CUDA_EVENT | 75 / 74 | 4.189373% | 0 |
| h200_32 | PREFILL KERNEL_ONLY | 39 / 37 | 1.515823% | 0 |
| h200_64 | DECODE KERNEL_ONLY | 1145 / 1138 | 7.347796% | 0 |
| h200_64 | PREFILL CUDA_EVENT | 141 / 137 | 7.150439% | 0 |
| h200_64 | PREFILL KERNEL_ONLY | 81 / 81 | 3.109265% | 0 |

All2,310 evaluation rows,91 original quality rejections and full actual/CV/source fields remain intact. The fitted gate has39 new duration/count partitions, with78 gate CACHE MISS entries. All99 other duration/count estimator states and identities equal both the actual copied source and the completed qualified baseline; count pickle bytes and all unchanged operator predictions are identical. Fourteen qualified outcomes remain unsupported. The physical-only feature change adds three supported H20064 gate heldouts; every unchanged operator outcome remains exact.

The largest-error witness in each package retains predicted/native absolute values and error arithmetic (all times in ms):

| Case / role / method | Operator | Native | Predicted | Absolute error | Relative error |
| --- | --- | ---: | ---: | ---: | ---: |
| h200_32 / decode / KERNEL_ONLY | moe_gating_routing_topk | 0.0149280000 | 0.0142496765 | 0.0006783235 | 4.543968% |
| h200_32 / prefill / CUDA_EVENT | moe_gating_routing_topk | 0.0469760001 | 0.0450080000 | 0.0019680001 | 4.189373% |
| h200_32 / prefill / KERNEL_ONLY | moe_grouped_gemm | 0.0108625000 | 0.0110271562 | 0.0001646562 | 1.515823% |
| h200_64 / decode / KERNEL_ONLY | moe_input_quantize | 0.0021435000 | 0.0023010000 | 0.0001575000 | 7.347796% |
| h200_64 / prefill / CUDA_EVENT | moe_gating_routing_topk | 0.0452000014 | 0.0484320000 | 0.0032319985 | 7.150439% |
| h200_64 / prefill / KERNEL_ONLY | moe_gating_routing_topk | 0.0149285000 | 0.0144643333 | 0.0004641667 | 3.109265% |

Exact source/partition identities and witnesses are in `evidence/d31_gate_physical_20261031_01/numerical_review02/`. The review compares complete measurement/layer/feature/cache identity, admitted row counts and training IDs; it pairs every saved outcome, recomputes error arithmetic, verifies the10% qualified-error gate and zero kernel-count error, and preserves every rejection/unavailable outcome. It does not rerun estimation, raw-CSV reading or support queries.

Commands use the runtime Python3.10.6 with `PYTHONPATH` set to the frozen candidate checkout, one BLAS/OpenMP thread and `ulimit -Sv31457280`:

```bash
timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_gate_physical_20261031_01/review_saved_candidate02.py h200_32 decode KERNEL_ONLY
timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_gate_physical_20261031_01/review_saved_candidate02.py h200_64 decode KERNEL_ONLY
```

The four PREFILL reviews use the same command with their saved case/role/method and120s timeout. Original uppercase/lowercase log names and exact commands remain in the receipt; no review outcome is overwritten.

## Candidate support continuation

The first H20064 support invocation exits1 before any query because the stored collective CSV path references the16d83e7 worktree. Exactly one argument differs: `--measured_cc_backend_config_summary_csv_path`. Both old/candidate DP2 files have SHA256`96d5d282a8e01b8c4fbcc6bbf5e27fac5805c9040f93c68e94cbaebc31c4e57d`; both DP4 files have`9df50758c8ab15a26b591c3da53512eb52ee3eb0669bb4861bfd608702324875`. The original failure, command and complete finite diagnosis are retained in `evidence/d31_gate_physical_20261031_01/support_entry02/`.

`coverage_entry02.py` binds only that SHA-identical relocated CSV and retains the existing exact comparison for every other stored argument. It imports the current runtime selector/query builder without changing the frozen checkout or original inventory. Each case runs once in new support generation02 through `run_support02.py`, which verifies the three completed saved-result reviews, builds a model index without fitting and calls the existing coverage tool. After its queries finish, the runner joins saved previous queries with new queries and retains every complete-group transition and query range; no old gate model is queried through the new schema.

Both CPU support runs are ongoing. Their original states are `/data/ycfeng/tmp/d31_gate_physical_20261031_01/support02/{h200_32,h200_64}/state01.json`, with tool sessions88796/25262. No GPU is submitted. This numerical milestone does not establish active PREFILL grouped-GEMM accuracy, BF16 live11 direct accuracy, complete support, actual position-priced schedule coverage or fresh G/E acceptance. The original source96/PREFILL/L2 limits, CV exclusions and closed diagnostics remain.
