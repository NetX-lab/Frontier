# D31 Item 2b E: native expert shuffle ownership

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Record native-scope, persistent-cache and actual DES verification; complete clean-cache 77/77 default fidelity comparison. |

## Result and scope

The source correction omits separate shuffle duration and kernel count when the actual selected Step grouped-GEMM model declares an inclusive native expert implementation. Selection follows the active layer, measurement family and precision, including callers that query shuffle first. Legacy identity-free rows keep their shuffle. Both duration and count cache identities retain the validated native backend/class; old persistent cache files remain intact and new keys prevent identity-mismatch startup failures.

The ordinary Codex review is complete with no outstanding findings in `review_2026-10-30_item2b_e.md`. The first review's cache-key finding was reproduced in the actual short DES, corrected, and verified with an old-cache/cold-fit/warm-reload regression. This correction implements the reviewed E slice under D31; it introduces no whole-step prediction table, price multiplier, runtime flag, or measurement-table edit.

## Sources and environment

- Baseline: `aabc536b5cb42dc4af240f608e1560982374fafb`.
- Final verification snapshot: `34a370eb62a05b108a8078a46ce6851568799033`, clean `/data/ycfeng/Frontier/.worktrees/step5-d31-e-candidate02-20261030`.
- Three core files: `frontier/execution_time_predictor/{step5,moe_operator_times,prediction_family_trainers}.py`. Their working-tree bytes equal Candidate02; line counts are 701/880/1900. The first Candidate01 omitted the cache-key correction and is not final validation.
- Runtime Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`.
- Fidelity Python: `/data/ycfeng/envs/frontier-py310/bin/python`, Python 3.10.6; package versions are retained in the manifests.
- Scratch: `/data/ycfeng/tmp/d31_item2b_e_20261030` (`S` below).
- Archive: `evidence/d31_item2b_e_20261030` (`A` below).
- All heavy commands used `ulimit -v 31457280`, a timeout, `TMPDIR=/data/ycfeng/tmp`, and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. Pytest used `PYTHONPATH=$PWD:$PWD/tests/unit`, unique basetemp and disabled cache/logging plugins. No GPU operation occurred.

## Unit and affected regression checks

134 distinct checks passed. Nine failing IDs were reproduced on the unchanged baseline, with zero new failures. These nine are separate from the seven already deferred measurement-family selector failures; they are recorded here without expanding this correction into fixture repair.

```bash
# New persistent-cache scenario, existing public constructor, FFN/training regressions:
timeout 600s "$RUNTIME" -B -m pytest \
  tests/unit/test_step5_native_expert_scope.py::test_native_scope_invalidates_old_cache_and_reloads_the_new_pair \
  tests/unit/test_step5_measured_public_predictor.py tests/unit/test_step5_measured_ffn.py \
  tests/unit/test_step5_measured_ffn_replay.py tests/unit/test_step5_measured_training.py \
  -q --basetemp /data/ycfeng/tmp/d31_pytest/item2b_e06 -p no:cacheprovider -p no:logging

# Affected count, family, shared-model and import boundaries:
timeout 300s "$RUNTIME" -B -m pytest tests/unit/test_kernel_gap_pricing.py \
  tests/unit/test_step5_measured_cost.py tests/unit/test_step5_prefill_measurement_family.py \
  tests/unit/test_shared_prediction_model_manager_mixed_layer_moe.py \
  tests/unit/test_profiling_runtime_boundary.py -q \
  --basetemp /data/ycfeng/tmp/d31_pytest/item2b_e07 -p no:cacheprovider -p no:logging
```

The inherited scope05 log reports 12 cases; its exact command receipt is not retained in this continuation. The following result is taken from that log, without rerunning those unchanged cases.

Results: `scope05` 12 passed/77.15 s; `regression06` 54 passed, 7 failed/112.19 s; `regression07` 68 passed, 2 failed/3.39 s. The native-scope assertions cover P/D, NONE/FULL/PIECEWISE, FP8/BF16, both public caller orders, absent shuffle prediction, invalid argument rejection, missing/mixed/unknown metadata and paired duration/count identity.

Baseline checks ran from `/data/ycfeng/Frontier/.worktrees/step5-d31-e-base-aabc536` with the same runtime/environment. `test_step5_measured_ffn_replay.py` returned the same seven failing IDs and five passes (8.12 s); the two failing nodes from `test_kernel_gap_pricing.py` and `test_profiling_runtime_boundary.py` both failed identically (3.08 s). Their unique basetemp names are `item2b_e_baseline_replay` and `item2b_e_baseline_other`; timeouts 240/180 s. Exact IDs are in `A/baseline_failure_comparison.json`.

The initial scope01–04 failures were test setup/expectation failures: family inventory, required EP lane object, actual CC stub method, and eager legacy identity. No production fallback was added to satisfy those fixtures. The compressed logs preserve each failure.

## Actual short DES

```bash
timeout 600s "$RUNTIME" -B "$S/dummy_forward_components02.py" actual_des02
timeout 60s "$RUNTIME" -B "$S/check_actual_des03.py"
```

The observer reuses the existing 16-request trace, measured merged04 inputs, and old cache generation. It stops after the first complete DP4 all-dummy FULL forward. The pre-correction reference is the already completed Item 4 family-fix DES; it was not rerun.

| Observation | Before E | After E | Difference |
| --- | ---: | ---: | ---: |
| Dummy stage span, ms | 32.23216504623727 | 31.49002000137635 | -0.74214504486092 |
| Component sum, ms | 32.232165046239 | 31.490020001380906 | Consistent with stage span |
| Attention roots | 92 | 92 | Exact operator values unchanged |
| MoE waves | 88 | 88 | Exact non-shuffle operator values unchanged |

All four dummy stage ends agree. Component closure error is -4.55e-12 ms. The sum of phase-critical shuffle and gap removal is 0.7421450448544794 ms. The existing phase schema retains a zero-valued shuffle field; the selected cost/count map omits shuffle entirely. Per-lane pre-dispatch gap removal is either zero (no priced shuffle previously) or 0.001719490576214 ms; other gaps are unchanged. The check validates all 88 waves and their lane records, not only a displayed sample.

Against the retained native diagnostic mean 32.091950 ms, the new single-forward difference is -0.601930 ms (-1.875642%). This is diagnostic only, not an E2E result or evidence of complete canonical coverage. No target total was used to choose the correction.

The first actual DES failed on old native caches (`actual_des01.log.gz`). Candidate02 completed normally after changing the existing key input. The first comparison script also failed because it assumed the fixed phase schema would remove the shuffle field; the corrected check requires its zero value and the absent cost/count entry. Raw DES was not rerun or modified for that checker correction.

## Default fidelity and remaining work

PASS: the unchanged official comparator exits 0, with 77/77 identical cases, a complete comparison, no missing/failing cases or provenance findings, and verified clean predictor-cache generation. Both cache inventories have 519 files with no differences. Both runs used `--clean-cache` while their new worktree cache directories were absent; no existing cache was deleted. The superseded Candidate01 result is preserved separately and was not used for acceptance. The already completed baseline was reused.

```bash
timeout 1200s /data/ycfeng/envs/frontier-py310/bin/python -B tests/e2e/refactor_fidelity/run_matrix.py run \
  --repo-root /data/ycfeng/Frontier/.worktrees/step5-d31-e-candidate02-20261030 \
  --label candidate02 --output-root /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030 \
  --python-bin /data/ycfeng/envs/frontier-py310/bin/python --clean-cache
timeout 60s /data/ycfeng/envs/frontier-py310/bin/python -B tests/e2e/refactor_fidelity/run_matrix.py compare \
  --output-root /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030 \
  --baseline-label baseline --candidate-label candidate02
```

Source consistency, module sizes and scoped `git diff --check` pass. E's source/CPU verification is complete; canonical accuracy awaits the combined operator correction and fresh G/E.

E2E accuracy remains open. Original G w02 continues on frozen c6526b39 and must only be collected; E w02 already rejects dummy cadence. After E's scoped commit, continue L2, then the reviewed A3/D producer and covered inference, and fresh G/E. No completed native campaign or deferred task is reopened.
