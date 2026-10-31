# Step gate physical-row features: implementation verification

READY FOR ORDINARY REVIEW. The scoped implementation is complete and uncommitted: 141 distinct tests pass, with one existing skipped test. CPU fixture fits provide API/cache evidence only; no qualified-input fit, real model evaluation, support campaign or fidelity matrix was launched.

Worktree: `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031`; branch `feat/step5-d31-gating-physical-20261031`; base `fa2164a737d31243fef81c410cc2e203269a4f39`. The accepted design and its retained `gating_features01/design_review.md` were read from the parent task directory.

The central `MOE_SOURCE_LOCAL_FEATURES` table selects physical rows for the gate projection and physical/live rows for routing and input quantization. Both runtime query builders use `moe_source_local_features`. Only the new physical-only source gate adds `feature_columns` to its Step measurement identity; a supplied conflict raises ValueError. The old two-feature point fixture and non-gate/default identity behavior remain intact.

Production-manager CPU tests fit both duration and kernel count for both measurement families and routed layer groups. Gate hashes change relative to the old two-feature fit; other source hashes remain identical. Warm managers retrieve the same hashes without estimator creation. Full identities, selected-layer identities, model names, exact reductions and kernel-count consistency are checked. The existing default FFN and old two-feature warm-cache checks also pass.

Actual P/D constructors and curve calls cover active, local-empty and all-dummy CPU sources for both DP geometries. Gate queries contain physical rows only; routing and quantization retain live rows. Unmeasured physical keys fail at the gate, while unmeasured live keys pass that gate and fail at routing. The existing native/width identity, exact empty-launch and unexpected-feature checks remain in use.

## Owned files

- `frontier/moe_load_imbalance.py`
- `frontier/execution_time_predictor/moe_dataset_training.py`
- `frontier/execution_time_predictor/moe_routing_workload.py`
- `frontier/execution_time_predictor/step5_moe_curves.py`
- `frontier/execution_time_predictor/step5.py`
- `tests/unit/test_step5_gating_physical_features.py`
- `tests/unit/test_moe_routing_runtime.py`
- `tests/unit/test_step5_moe_curves_runtime.py`

Parent-owned evaluator, coverage and evaluator regression changes are excluded from this implementation file list. No task main document was edited and no commit was created.

## Runs and results

| Run | Observed result | Evidence |
| --- | --- | --- |
| features01 | 5 passed in 26.36s; exit 0 | `/data/ycfeng/tmp/d31_gating_physical_20261031_01/features01.log` |
| runtime01 | 3 failed, 11 passed in 114.84s; exit 1 | `/data/ycfeng/tmp/d31_gating_physical_20261031_01/runtime01.log` |
| regression01 | 122 passed, 1 skipped in 184.17s; exit 0 | `/data/ycfeng/tmp/d31_gating_physical_20261031_01/regression01.log` |
| runtime02 | 3 passed, 9 deselected in 25.68s; exit 0 | `/data/ycfeng/tmp/d31_gating_physical_20261031_01/runtime02.log` |

The three initial runtime failures all raised FileNotFoundError from `CollectiveSimCCBackend._resolve_collective_sim_repo_root`, before the affected checks could proceed. The new worktree and main repository had empty submodule directories; the parent worktree already held the dependency. The hypothesis was missing dependency discovery, not a feature or backend regression. Linking only the absent `collective-sim/python` path to the parent dependency directory made all three tests pass. No backend code or existing dependency file changed. The initial failure log is preserved, and the 122 passing regression cases were not repeated.

Dependency link: `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031/frontier/cc_backend/backends/collective-sim/python` -> `/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/cc_backend/backends/collective-sim/python`. Git reports no tracked change for this submodule path.

## Exact runtime and commands

Runtime `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python 3.10.6. Commands ran from the worktree above with a 30 GiB virtual-memory soft limit and one BLAS/OpenMP thread. Each run used its own pytest basetemp.

```sh
ulimit -Sv 31457280
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 120s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest tests/unit/test_step5_gating_physical_features.py -q --basetemp /data/ycfeng/tmp/d31_pytest/gating_physical01 -p no:cacheprovider -p no:logging > /data/ycfeng/tmp/d31_gating_physical_20261031_01/features01.log 2>&1
timeout 360s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest tests/unit/test_step5_moe_curves_runtime.py tests/unit/test_moe_routing_runtime.py -q --basetemp /data/ycfeng/tmp/d31_pytest/gating_physical_runtime01 -p no:cacheprovider -p no:logging > /data/ycfeng/tmp/d31_gating_physical_20261031_01/runtime01.log 2>&1
timeout 360s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest tests/unit/test_moe_prediction_coverage.py tests/unit/test_prediction_measurement_bindings.py tests/unit/test_moe_grouped_gemm_padded_features.py tests/unit/test_step5_measured_ffn.py tests/unit/test_moe_operator_curves.py tests/unit/test_moe_position_routing.py tests/unit/test_on_demand_prediction_contract.py -q --basetemp /data/ycfeng/tmp/d31_pytest/gating_physical_regression01 -p no:cacheprovider -p no:logging > /data/ycfeng/tmp/d31_gating_physical_20261031_01/regression01.log 2>&1
timeout 120s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest tests/unit/test_moe_routing_runtime.py -k 'collective_input_binds_both_role_constructors_and_refreshes_next_run or position_runtime_binds_retained_source_and_full_plan_policy' -q --basetemp /data/ycfeng/tmp/d31_pytest/gating_physical_runtime02 -p no:cacheprovider -p no:logging > /data/ycfeng/tmp/d31_gating_physical_20261031_01/runtime02.log 2>&1
```

Scoped `git diff --check` passed. The five core modules remain below the documented 2,000-line limit. `implementation_receipt01.json` records the eight owned file hashes.

The completion self-check keeps the accepted scope unchanged: implementation and affected CPU verification are complete; ordinary review, the combined verified commit and clean 77/77 fidelity belong to the parent. No routing switch, numerical admission or E2E acceptance follows from these synthetic checks.
