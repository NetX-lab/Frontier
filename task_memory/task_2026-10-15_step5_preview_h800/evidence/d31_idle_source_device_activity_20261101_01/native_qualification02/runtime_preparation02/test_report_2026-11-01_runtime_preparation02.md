# D31.11 runtime preparation02 static report

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Freeze six inputs and final configuration; verify sample misses and prepared recipe ASTs, without executing them. |

Task ID: `D31.11-runtime-preparation02`. **PASS, preparation only.** Combined numerical admission, runtime_started and pricing_publication remain **false**. B admission is separately confirmed by the completed analyzer/primary, including its explicit H64D 9.090909% witness; A admission remains pending.

## Frozen source and inputs

Runtime cwd: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`, exact HEAD `604385e0447c5d8bbe177ca941439f8b5b8b9a93`. Whole-tree porcelain is empty, including untracked files/submodules. Actual initialized collective-sim HEAD is `3dac53c544e546574cb6e8078cd14053d0916113`, with empty submodule status. `frozen_manifest02.json` records 469 source Python SHA values, exact receipt SHA values, retained verified gzip SHA values, sizes, unaffected input/workload hashes and complete option/argv differences. No huge raw CSV or complete gzip was rescanned.

Scratch root `R=/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01` was asserted absent and created exclusively. Six gzip links plus six receipt links retain the original bytes; no consumer receipt, CSV transformation or data promotion was created.

| Case/role/method | Link relative to R | Exact target | Rows |
| --- | --- | --- | ---: |
| H32 PREFILL CE | `h200_32/inputs02/prefill/moe.csv.gz` | `/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_32/qualified_inputs02/h200_32/prefill/moe.csv.gz` | 36 |
| H64 PREFILL CE | `h200_64/inputs02/prefill/moe.csv.gz` | `/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/qualified/h200_64/prefill/moe.csv.gz` | 72 |
| H32 PREFILL KO | `h200_32/inputs02/prefill/moe_kernel_only.csv.gz` | `/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/qualified_inputs01/h200_32/prefill/moe_kernel_only.csv.gz` | 36 |
| H32 DECODE KO | `h200_32/inputs02/decode/moe_kernel_only.csv.gz` | `/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/qualified_inputs01/h200_32/decode/moe_kernel_only.csv.gz` | 12456 |
| H64 PREFILL KO | `h200_64/inputs02/prefill/moe_kernel_only.csv.gz` | `/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/qualified_inputs01/h200_64/prefill/moe_kernel_only.csv.gz` | 72 |
| H64 DECODE KO | `h200_64/inputs02/decode/moe_kernel_only.csv.gz` | `/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/qualified_inputs01/h200_64/decode/moe_kernel_only.csv.gz` | 11808 |

Corresponding receipt links are named `moe.csv.receipt.json` and `moe_kernel_only.csv.receipt.json`. DECODE CE remains absent, exactly as in the accepted original recipe. A candidate cache paths were discovered from each complete `candidate02/cache_sources.json`, not guessed. B paths were selected from rebuild summaries/receipts and final acceptance evidence. No fb55acce Cause-A CE file enters the seed list.

## Configuration comparison

All 11 predictor-option fields and all 181 argv elements are compared per case, including switch-only options. Only these changes occur against accepted original preflight/recovered-normal commands:

1. Two MoE input template paths now point into R; unchanged lowercase `{CLUSTER_TYPE}` semantics.
2. New output/cache destinations in R; original completed/timed-out roots are not reused.
3. Measured collective-summary path uses clean604 rather than oldcabcff41; both files have the same SHA/bytes.
4. Source pin/import cwd uses clean604 with the actual initialized submodule. The reviewed scripts' seed provenance now references the explicit final-key inventory. Zero files are selected for copying.

Attention, linear, CPU-overhead, kernel-gap, NIXL, cluster/parallelism, routing, workload, random seed, predictor hyperparameters, log modes and training-thread flag remain unchanged. Runtime argv is the normal argv with only its output destination and existing warning log mode changed. No new simulation flag, alias, fallback, hash relabel or compatibility mechanism was added.

| Case | `predictor_options02.json` SHA256 | `commands02/normal_command.json` SHA256 |
| --- | --- | --- |
| H32 | `789383ed9b1a708573f0d479287ed5df5832aebeb5db54a28a36fac3bb55e7d9` | `616f724872a4bb5fda82c6d2273dead35222ccfd4fb0c551b9011b738267622e` |
| H64 | `afc3db7759ff0fea14b4d00f878da05fabefaa0b1e328d84a61d00e9e4636d15` | `3354cdb4dce71a4343eeacb7111c95a957cc14543ee426d4c069672f97ec0414` |

These paths/options were frozen once. No original-options counterexample or numerical audit was repeated.

## Actual final-configuration key checks

`check_final_keys02.py` reconstructs the completed B analyzer's same small shard/index/frame and calls existing read-only row/identity/hash seams. No saved estimator is loaded. All sampled targets are `moe_gating_linear`, group `88-90`, with unchanged selected frame, feature and measurement identity.

| Case/role | Saved duration/count | Final duration/count | Final files in selected B cache |
| --- | --- | --- | --- |
| H32 PREFILL | `54b8f54d / 47257137` | `55b0ef65 / 86d17bb4` | absent / absent |
| H32 DECODE | `4d3b7f4f / 8585db76` | `e9cc7c0f / 1eba2cd8` | absent / absent |
| H64 PREFILL | `13d21183 / 99fb5b17` | `7a881a0a / ba1092cd` | absent / absent |
| H64 DECODE | `58a20668 / 3df536c5` | `28a20a3f / 54a6c8f6` | absent / absent |

An unchanged non-MoE `input_layernorm` CUDA_EVENT sample reproduces the real old normal key `5a5ee2af` on 40 rows, then gives `a6731b6e` under frozen final options. The old cache contains the former but not the latter. This confirms a configuration miss even for unchanged linear input. Source registry lines 72–82 and 128–166 include all profiling paths for every hash.

`seed_inventory02.json` inventories 1,148 `.pkl` files: 28 new604 A files, 740 files in the selected B cache directories (including unused origins), and 380 files in prior normal directories. The latter comprise the accepted 187/163 model files plus 10/20 runtime prediction-cache files; no accepted model is missing. Existing operator registry names classify 74 old non-MoE models, exclude 276 stale MoE models, and exclude the 30 unclassified prediction-cache names. No prefix compatibility classifier was added. No same-case duplicate filename or conflicting full-SHA filename group was found. Eight-digit hashes are not mathematically collision-free.

**Selected seeds: 0.** Four sampled B duration/count pairs and one non-MoE duration are measured misses. Other candidate keys remain unverified, not promised hits or blanket declared misses. Unverified files are not copied. Ordinary normal initialization fits missing final-config keys; no zero-KO-refit promise is made.

## Recipe readiness and cost limits

Prepared `R/run_recovery_init01.py` is an evidence-only copy of the accepted `run_recovery_init01.py`, not a second cache generator. It retains exclusive output creation, closed-original assertions, exact filename/size/SHA copying, source preservation, normal manager initialization, ordinary unseeded fitting and original fit/load/refit tracking. The frozen final command/options/empty seed manifest are SHA-bound. `R/observe_runtime01.py` preserves the original reviewed observer's no-fit refusal, cache-load/position/operator recording, non-blocking recording errors and strict rejected-prefix limitations. Nine relevant hook/function ASTs match their accepted originals. Both are ready for parent-authorized execution but **only AST/path checked**, not executed. No launcher was created or run.

Accepted old completions remain H32 336 loads / 46 fits / 0 seeded refits / 187 model files; H64 301 loads / 17 fits / 0 seeded refits / 163 model files. Recovery wall time was 6777.160 s / 4446.208 s; retained completed fit-call time sums were 1587.372 s / 633.160 s, longest calls 80.507 s / 70.189 s. Parsing/support/cache work accounts for the remaining wall time; it is not ignored in cost expectations. Original unseeded runs timed out at 7200s with 141/146 partial model files. Both old runtime attempts terminated with exit 1. None is restarted or overwritten.

The new configuration has no demonstrated warm seed and can require broader fitting than those recoveries. Retain the existing 7200s timeout unless primary chooses otherwise; it is **not proven sufficient**, and no accurate new completion-time estimate is available. A timeout/failed new generation must be preserved and reviewed, not silently restarted. No agent-written formal GPU hard gate or GPU/platform action is involved.

## Static verification commands and outcomes

All commands ran from clean604, Python 3.10.6, with `-B`. Key/metadata checks used `PYTHONPATH=<clean604>`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=R`, OMP/OpenBLAS/MKL/NumExpr threads = 1, a 30 GiB address-space limit and 60s timeout. The completed B analyzer already established systemd scope enforcement unavailable; no scope retries were made and no cgroup limit is claimed.

```bash
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/prepare_inputs02.py
ulimit -Sv 31457280
timeout 60s env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/check_final_keys02.py
timeout 60s env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/prepare_cache_inventory02.py
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/bind_recipes02.py
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/static_check02.py
```

The actual prepare-input command also set OMP/OpenBLAS/MKL/NumExpr = 1. Preparation scripts use exclusive output writes; **do not rerun creation scripts over this frozen root**.

Expected final-config key calculation without fit/write, preserved byte references, clean source/submodule and unchanged hook ASTs: PASS. Key check: exit 0, 6.440s, peak RSS 363756 KiB. Inventory: exit 0, 1.625s. Final static check: exit 0, six input/receipt mappings, 469 source SHA checks, nine preserved function ASTs, no normal-init/runtime output directory. No estimator creation, fitting or cache write was executed.

Three inventory-script iterations failed before any output writes: direct registry import encountered the existing circular-import error (`model architecture profile 'step3_text' references unknown operator family`), an incomplete original state had no `created_model_files` key, and an incorrect non-MoE hash-name construction failed the expected-old-key assertion. Corrections used the established config-first import order, retained terminal file count, and actual trainer plain-name mechanism. No production changes/fallbacks were made. `checkpoint02.md` records the retry-loop route correction.

## Ordered commands after parent admission and explicit execution decision — NOT RUN

1. Parent accepts A and B numerical decisions, retained raw-domain limitations and this frozen configuration. Reconfirm clean604/submodule, linked input receipt SHA/size and absent new outputs. Do not launch from dirty main. Resolve the 7200s risk if a different limit is required; do not change paths/hash identities to force cache reuse.
2. Run each existing normal-init copy below from the clean604 cwd, preserving fresh log paths. `set -o noclobber` prevents redirect overwrites. These are direct existing entrypoints, not a new launcher.

```bash
set -o noclobber
timeout 7200s env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/run_recovery_init01.py h200_32 > /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/h200_32/normal_init02.log 2>&1
timeout 7200s env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/run_recovery_init01.py h200_64 > /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/h200_64/normal_init02.log 2>&1
```

3. Inspect each normal state/exit/log: require exit 0, COMPLETE, normal_initialization_complete, unchanged final command/options SHA and zero seeded_keys_refit before its observer. Record actual model files, completed fit/load calls, duration/count pairing and missing-key fits. Do not infer completion from an exit alone. The accepted `num_training_job_threads=4` remains unchanged; static-check thread caps were not substituted into that option.
4. Only after the completed initializer and parent runtime decision, run the corresponding prepared observer from clean604:

```bash
timeout 7200s env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/observe_runtime01.py h200_32 > /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/h200_32_runtime01.log 2>&1
timeout 7200s env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/observe_runtime01.py h200_64 > /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/h200_64_runtime01.log 2>&1
```

5. Independently inspect actual source frames, strict rejections, duration/count domains, request metrics, recording failures and the 19 B / 10 A missing keys plus every reached group. A rejected prefix cannot establish later coverage. Routing confirmation then precedes clean G/E; no G/E command is authorized or prepared here.

Formal diagnostic flags remain off: `--no-metrics_config_store_frontier_stage_batch_ledger`, `--no-metrics_config_enable_op_level_tracing`, `--no-metrics_config_enable_chrome_trace` (also batch/utilization/plots off). The reviewed observer's demand records are for this explicitly observed diagnostic runtime, not formal G/E. D31.10 forbids measured whole-step lookup tables as prediction evidence; the recipe retains operator-profiling/communication inputs and introduces none. No input/index, pricing/publication, routing or full-position acceptance is claimed.
