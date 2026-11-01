# H20032 Native PREFILL CUDA_EVENT CPU Qualification

## Modification History
| Date | Change |
| --- | --- |
| 2026-11-01 | Archive the single completed native02 qualification, consumer, candidate and exact-key audits. |

Task ID: `D31.11a-native-qualification-h20032-02`. **Local CPU pipeline: PASS; numerical admission awaits primary + analyzer.**

## Scope and environment
- Read-only clean source: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package`, commit `604385e0447c5d8bbe177ca941439f8b5b8b9a93`; no source edits, commits, delegation, platform/cloud/SSH/network/credential/worker-log access.
- Inputs: `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/collected02/h200_32/train/moe/compute/h200/stepfun-ai/Step-5-Preview/moe.csv` and `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/collected02/h200_32/heldout/moe/compute/h200/stepfun-ai/Step-5-Preview/moe.csv`. SHA256: train `dfd7ae8d46e6d7c17a4725154346cf3f0d4d7ec32e025308083b39ed1e70db1e`, heldout `087248e0524b2c81a248dff345dbb8f429b4cb26d9abf76a4926d8155989d8ea`.
- Native run `exp-1101-171833-007409` is Succeeded according to the primary's supplied local receipts; this subtask does not independently inspect the platform or cloud traces.
- Python `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`: 3.10.6; NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2. No conda activation command was used.
- `-B`; OMP/OpenBLAS/MKL/NumExpr/BLIS threads = 1; `RLIMIT_AS=32212254720` bytes, equivalent to `ulimit -Sv 31457280`; `TMPDIR=/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_32/tmp`. Supervisor and child logs are regular files.
- Exact executed commands, including timeouts and paths: `commands02.txt`; command exit codes, versions and timestamps: `execution02.json`. No live or completed analysis/fit was replayed.

## Admission observations
Expected: the existing shared R2 admits CV ≤ 0.05, or exactly one kernel with median < 0.010 ms and exact std ≤ 0.001 ms; CV remains std/mean. Configured PREFILL/CUDA_EVENT, source-owned live=0 rows use device activity (kernels plus copies); live source and expert rows retain raw event medians.

| Operator | Train selected pass/rows | Heldout selected pass/rows | Train raw-event pass/rows | Heldout raw-event pass/rows | Heldout single-kernel/std branch |
| --- | --- | --- | --- | --- | --- |
| `moe_gating_linear` | 4/4 | 8/8 | 2/4 | 4/8 | 3 |
| `moe_gating_routing_topk` | 4/4 | 8/8 | 2/4 | 4/8 | 0 |
| `moe_grouped_gemm` | 32/32 | 64/64 | 32/32 | 64/64 | 0 |
| `moe_input_quantize` | 2/2 | 4/4 | 1/2 | 2/4 | 0 |

Observed: 42/42 train and 84/84 heldout applicable observations pass the selected policy; zero selected rejections. Raw-event policy alone rejects 5 train + 10 heldout idle-source observations. All 15 are selected device-activity rows; 12 use CV and 3 use R2's single-kernel/std branch. Exact min/max/mean/std/median/count, raw vs selected verdicts and all idle rows are retained in `observation_audit02.json` and `analysis02/CUDA_EVENT/observations.csv`.

Only these 3 rows use the added R2 branch; all are idle `moe_gating_linear`, one kernel:
| Heldout input | Layer | Source lane | Selected median (ms) | Exact std (ms) | CV |
| --- | --- | --- | --- | --- | --- |
| `h200_32_prefill_00002_heldout_original` | 3-87 | 0 | 0.003072 | 0.00028302177919729073 | 0.09010993176919967 |
| `h200_32_prefill_00002_heldout_source_order` | 3-87 | 1 | 0.003072 | 0.00026001309582403736 | 0.08303678849807983 |
| `h200_32_prefill_00002_heldout_original` | 88-90 | 0 | 0.003072 | 0.00026133282897485347 | 0.08358504708859717 |

Physical-frame admission: 36/36 train and 72/72 heldout cells pass; exclusions = 0 in both splits. A physical cell is kept only when every applicable operator observation passes; no operator-only row removal or manual verdict changes.

## Export and normal consumer
- Qualified target: `/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_32/qualified_inputs02/h200_32/prefill/moe.csv.gz`; SHA256 `15b3918adc91254c8af9bd90dc8dfc8796802c72d33389ecd2ca97174e453108`. Receipt: `qualified_inputs02/h200_32/prefill/moe.csv.receipt.json`.
- `quality_policy={"max_cv":0.05,"single_kernel_median_ms":0.01,"single_kernel_max_std_ms":0.001}` is identical in analysis, export, consumer and candidate receipts.
- Exact schema: 123 fields, header SHA256 `409b65f6b2b2849dd49787a432e8cd8f9938fae6eccbca8d6bbe4c59ede817ce`; all field names and the direct source/target equality check are in `schema_audit02.json`. Every string field and row is identical between the 36-row raw train source and exported gzip. Retained field-sequence SHA256 `88d92867fb8b2c08c6211a5975a5afede0ee4feb69699e7ce5bab2c1b3c824e0`.
- Heldout rows promoted = 0; train/heldout IDs are disjoint. The source and native-source identities are not relaxed; gathered width remains 6129 and role is PREFILL.
- The unchanged normal consumer recipe reports PASS on 36 physical cells, 42 applicable observations and 7 partitions. Consumer script SHA256 equals its original recipe SHA256 (`5d1a8f9e1c7618e010ec0a16bf34dc1a64457e23bfb7dbb3c51d41fe7bdf9102`).

## Candidate fit and heldout verification
Expected: production binder facts/targets/features and exact native identity are retained; candidates train on qualified train rows only. Check supported heldout error ≤ 10%, correct counts and no idle/live identity collision.

- Seven duration candidates and paired kernel-count caches use actual returned binder facts. Source operators target `time_stats.<operator>.source_pricing_median` with features `[num_tokens, live_routing_token_count]` and identity `source_pricing_median`, idle=`device_activity_median`, live=`median`; expert duration target remains `time_stats.moe_grouped_gemm.median` with its returned 15 features. Count targets are `time_stats.<operator>.kernel_count` with the matching configured PREFILL identity.
- Analysis trained once (560.194 s). Normal consumer: 2.701 s. Candidate materialization: 4.275 s, reusing only the 14 same-package, same-clean-code duration/count caches from this completed analysis, not an old dataset or diagnostic. Source cache SHA/paths, saved candidate hashes, actual identity/facts/targets and count proof are in `candidate_audit02.json` and `candidate02/cache_sources.json`.
- All 84 qualified heldout observations are inside support and predicted; max relative error = 6.703928356% (**PASS at 10%**). Predicted kernel-count mismatches = 0. Expert heldouts also preserve exact ordered local-count support; candidate predictions equal the completed analysis's returned predictions.
- Heldout input variants remain heldout. No complete actual-position/runtime/G/E or separately requested heldout pair-equivalence qualification was performed.

Each row below is that operator's maximum-relative-error heldout observation, not its maximum-absolute-error observation; full per-observation absolute/relative/count errors are in `analysis02/CUDA_EVENT/heldout_predictions.csv`.
| Operator | Predicted (ms) | Actual selected (ms) | Absolute error (ms) | Relative error | Supported/heldout |
| --- | --- | --- | --- | --- | --- |
| `moe_gating_linear` | 0.5155839920043945 | 0.5128639936447144 | 0.0027199983596801758 | 0.530354713% | 8/8 |
| `moe_gating_routing_topk` | 0.016800000000000002 | 0.0157445 | 0.0010555000000000009 | 6.703928356% | 8/8 |
| `moe_grouped_gemm` | 1.4097599983215332 | 1.3975200057029724 | 0.012239992618560791 | 0.875836666% | 64/64 |
| `moe_input_quantize` | 0.0020324999999999996 | 0.0020965000000000003 | 6.400000000000069e-05 | 3.052706892% | 4/4 |

No zero-duration actual occurs in these supported rows. The audit explicitly leaves relative error undefined if actual = 0; it does not divide by a substituted denominator.

Same-physical gate isolation: each layer's idle measured key `(physical=1, live=0)` is separate from `(1,1)`. The latter is **rejected**, not mapped to idle: `MoE source-local curve requires an exact physical/live measured key`. This is a negative isolation check, not evidence that an active one-row key was measured or admitted. Rebinding the same rows with DECODE yields `median`, not the PREFILL source-pricing identity.

## Former cause-A key support and limits
Exact historical keys are available at `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_gate_physical_20261031_01/support_entry03/h200_32/missing_keys.json`. All 5 H20032 unique PREFILL/CUDA_EVENT width-6129 source-local 1/0 keys now have exact feature support with the same layer, context and native binding. That historical file represents 10 occurrences across two old input IDs; this audit proves 5 unique keys, not a full replay of those occurrences or the position schedule.

| Operator | Layer | Candidate duration (ms) | Kernel count |
| --- | --- | --- | --- |
| `moe_gating_linear` | 3-87 | 0.003072 | 1.0 |
| `moe_gating_routing_topk` | 3-87 | 0.016193 | 12.0 |
| `moe_input_quantize` | 3-87 | 0.0020324999999999996 | 1.0 |
| `moe_gating_linear` | 88-90 | 0.0030875 | 1.0 |
| `moe_gating_routing_topk` | 88-90 | 0.016800000000000002 | 12.0 |

Remaining missing support **within those 5 unique keys: 0**. Complete actual position coverage, other widths/roles/keys, routing review, pricing/runtime promotion and clean G/E remain outside this CPU subtask.

## Audit correction and final status
The first candidate audit failed a byte-equality assumption for 7 duration cache copies. Inspected existing trainer code (`prediction_family_trainers.py:1697-1708`) reattaches source support and rewrites duration pickles during candidate materialization. Initial same-package seed hashes and original analysis source bytes remain verified; final candidate files are checked by their new SHA, estimator state, binder identity, features, target, support and predictions. Count copies remain unchanged. Only the owned audit expectation changed; source, thresholds, admissions, fitted predictions and package inputs did not. `candidate_audit02.log` preserves the failure; corrected `candidate_audit03.log` and `candidate_audit02.json` report PASS. No analysis or fit rerun.

The archive's first attempt stopped at an already created, empty owned destination (`archive_evidence02.log`). Its retry accepts only that verified empty directory and the identical schema artifact from the first attempt; no prior receipt is replaced. No qualification or candidate work is replayed.

All requested local CPU deliverables are complete. `check_progress02.md` records the route checkpoint. Parent task records are untouched. Final numerical admission is reserved for the primary + analyzer; this report grants no pricing/runtime promotion.
