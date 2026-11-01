# Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Record review01 P1 quantize evaluation RED, exact registry lookup correction, GREEN and affected integration verification. |

# D31.11a-qualification-review01-P1

## Request and scope

[Original Request] The Standards review identifies uncaught `StopIteration` at `moe_qualified_models.py:291`: selecting applicable operators with context None excludes legitimate FP8 `moe_input_quantize`. Capture real CUDA_EVENT/KERNEL_ONLY heldout-query/evaluation RED, use exactly the existing `get_moe_family_operator_by_profiling_name(row['operator'])`, then verify GREEN. Two code paths only: `tests/integration/step5_pd/moe_qualified_models.py` and `tests/unit/test_step5_moe_qualified_models.py`. Update the existing test report and scoped evidence. No core/other-file/progress/candidate edit, commit, GPU/platform/cloud/SSH, delegation or investigation of the parent's independent collective_sim_core environment issue.

Acceptance path: real FP8 evaluation RED -> exact lookup correction -> same test GREEN -> existing 96 integration cases plus regressions -> report and parent handoff. The user explicitly approved the heldout query/evaluation seam. The reviewer supplied a precise root cause, so no broad hypothesis/bisection or unrelated environment investigation was performed.

## Evidence and change

Both owned files matched the immutable `review01/snapshot/` before this follow-up (`cmp`, exit 0 for each). That snapshot was not edited. The relevant registry APIs are `frontier/operators/families.py:203` (context-dependent applicability selector) and `:208` (exact registered profiling-name lookup). `_source_prepare_applicable(None)` is false, so applicability selection is not a lookup for an already-qualified heldout operator.

The source change is exactly:

```diff
-from frontier.operators.families import get_moe_profiling_operators
+from frontier.operators.families import get_moe_family_operator_by_profiling_name
-        spec = next(spec for spec in get_moe_profiling_operators() if spec.profiling_name() == row['operator'])
+        spec = get_moe_family_operator_by_profiling_name(row['operator'])
```

No map, fallback, new exception handler, flag or core behavior was added. The existing ValueError/PairingError behavior and pricing/identity/count checks are unchanged.

New test: `tests/unit/test_step5_moe_qualified_models.py:529`, `test_fp8_quantize_heldout_evaluation_retains_duration_and_count_queries`, parametrized over CUDA_EVENT and KERNEL_ONLY. It reuses `curve_rows`, `_idle_source_rows`, `_heldout_rows`, `_manager` and `_config`. Actual `position_moe_operator_facts` and `filter_moe_operator_rows` prove applicability; the selected native context has `quant_dtype='float8_e4m3fn'`, `defer_input_quant=False`, and an explicit quantize typed contract. The real priced binder, shared fitting, original model-cache loading, heldout binding, evaluation and model query are not mocked. Input IDs remain disjoint between training and heldout fixtures.

Selected RED stack, independently reproduced for both methods:

```text
tests/integration/step5_pd/moe_qualified_models.py:338: in evaluate_heldout
    row.update(heldout_query(case, row, model), domain_membership='inside', prediction_error=None)
tests/integration/step5_pd/moe_qualified_models.py:291:
    spec = next(spec for spec in get_moe_profiling_operators() if spec.profiling_name() == row['operator'])
E   StopIteration
2 failed, 37 deselected in 9.80s
```

The RED happens after valid scope/applicability checks and actual duration/count model fitting and cache loading, not from a fake gate test or unavailable fixture dependency. GREEN returns six `inside` observations per family rather than aborting the full evaluation.

## Exact verification commands

Workdir `/data/ycfeng/Frontier/.worktrees/step5-preview`; existing runtime Python 3.10.6. Every pytest call used:

```bash
ulimit -Sv 31457280
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR=/data/ycfeng/tmp/d31_causea_qualification_20261101_01 FRONTIER_TMP_ROOT=/data/ycfeng/tmp/d31_causea_qualification_20261101_01
```

RED, before source correction:

```bash
timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest -q tests/unit/test_step5_moe_qualified_models.py -k fp8_quantize_heldout_evaluation_retains_duration_and_count_queries --basetemp=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/review01_p1_red -o cache_dir=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest_cache > /data/ycfeng/tmp/d31_causea_qualification_20261101_01/review01_p1_red.log 2>&1
```

Expected FAIL: uncaught StopIteration for CE and KO. Actual: exit 1, **2 failed, 37 deselected in 9.80s**, both exact line-291 StopIteration.

GREEN, unchanged test after the two-line source correction:

```bash
timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest -q tests/unit/test_step5_moe_qualified_models.py -k fp8_quantize_heldout_evaluation_retains_duration_and_count_queries --basetemp=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/review01_p1_green -o cache_dir=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest_cache > /data/ycfeng/tmp/d31_causea_qualification_20261101_01/review01_p1_green.log 2>&1
```

Expected PASS: complete evaluation and correct duration/count query for each source. Actual: exit 0, **2 passed, 37 deselected in 9.40s**.

Affected integration suite, without core/fidelity reruns:

```bash
timeout 900s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest -q tests/unit/test_step5_moe_curve_analysis.py tests/unit/test_step5_moe_qualified_models.py --basetemp=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/review01_p1_integration -o cache_dir=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest_cache > /data/ycfeng/tmp/d31_causea_qualification_20261101_01/review01_p1_integration.log 2>&1
```

Expected PASS: previous 96 cases plus the two new family cases. Actual: exit 0, **98 passed in 36.69s**, no failures or skips. All raw logs, model caches, synthetic CSVs and pytest artifacts are under the approved temp root above.

```bash
git diff --check -- tests/integration/step5_pd/moe_qualified_models.py tests/unit/test_step5_moe_qualified_models.py
```

Actual: PASS, exit 0, no output.

## Observed query results

| Method | Duration target | Active physical1/live1 actual/predicted (ms) | Idle physical1/live0 actual/predicted (ms) | Kernel-count actual/predicted | Result |
| --- | --- | --- | --- | --- | --- |
| CUDA_EVENT | `time_stats.moe_input_quantize.source_pricing_median` | 0.030 / 0.030 | 0.006 / 0.006 | 3 / 3 | All 6 rows inside, no evaluation abort |
| KERNEL_ONLY | `time_stats.moe_input_quantize.median` | 0.030 / 0.030 | 0.200 / 0.200 | 3 / 3 | All 6 rows inside, no evaluation abort |

All duration absolute/relative errors and count absolute/relative errors are zero against these synthetic actuals. Both count models target the original `time_stats.moe_input_quantize.kernel_count`; both source feature schemas remain `num_tokens, live_routing_token_count`.

## Diff and limits

Relative to the immutable reviewed snapshot, the runner changes **2 inserted / 2 deleted lines** and the unit file adds **62 lines**: **2 files, 64 insertions, 2 deletions**. The existing dirty integration changes are not attributed to this follow-up. `git diff --no-index` returns exit 1 for this expected difference, not a test failure.

This is real CPU call-path verification using synthetic labelled fixtures, not native GPU timing, completed package qualification, a new admission verdict, runtime/fidelity calibration or G/E acceptance. It does not validate the parent's candidate worktree or repair its independent missing checkout. No GPU/platform/cloud/SSH, raw analysis, core/fidelity rerun, delegation, commit or source promotion occurred.

The P1 code correction and requested regressions are complete. Pending Spec review and clean-candidate/environment acceptance remain owned by the parent. Existing primary native-consumer evidence in the main report is preserved.
