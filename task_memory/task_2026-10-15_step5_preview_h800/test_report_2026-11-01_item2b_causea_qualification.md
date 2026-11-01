# Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Fix review01 P1 exact quantize registry lookup after a real CE/KO heldout RED; GREEN 2 passed and integration 98 passed. |
| 2026-11-01 | Primary validates the new consumer on isolated copies of two completed native KO PREFILL exports; original input/receipt SHA256 are unchanged. |
| 2026-11-01 | Record five-file Cause-A qualification integration, the fixture correction, and final 123-test CPU validation. |

# D31.11a qualification integration

## Scope and implementation

Continued the five files owned by the R2 subagent after `fb55acce`. The source of truth is `requirements.md` D31.11 and the Concurrent-owner handoff in `test_report_2026-11-01_item2b_idle_source_device_activity.md`. No commit, core-source edit, progress.md edit, GPU/platform/cloud/SSH operation, raw analysis run or profiling package was performed. Other-session files and the independent Cause-B rebuild were not changed or restarted.

| Owned path | Contract change |
| --- | --- |
| `tests/integration/step5_pd/moe_curve_analysis.py` | Use the shared row-specific statistic for all six duration fields, preserve the raw verdict and statistics, retain the priced frame/facts, and train/query with their declaration. |
| `tests/integration/step5_pd/moe_qualified_models.py` | Re-admit the priced frame, preserve returned target/features/identity, check receipt policy, validate both duration/count target identities, and reconstruct the actual source live feature. |
| `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py` | Use the declared role and priced facts; record features, duration target, source statistic mapping and full selected/raw quality records. |
| `tests/unit/test_step5_moe_curve_analysis.py` | Retain R2 cases with explicit context; add selected/raw quality, missing/nonfinite/count/range checks and actual shared-fit tests with independent physical/live keys. |
| `tests/unit/test_step5_moe_qualified_models.py` | Retain existing width/native/identity rejection cases; add priced fitting/query/consumer and receipt/stale-target regression cases. |

`observation_quality` now requires `context` and `measurement_type`. It invokes `step5_moe_duration_statistic` rather than duplicating the pricing decision. The same `_duration_quality` implementation evaluates selected and raw fields. Original `kernel_count` remains the count owner. Selected device observations require the fixed producer contract of 20 samples; expected sample count cannot be lowered for this branch. Missing selected statistics raise before fitting; nonfinite/range/count failures remain explicit quality reasons.

Outputs retain `raw_*` statistics, CV, admission branch and rejection reasons separately from pricing quality. Row-specific `duration_statistic`, declared `duration_target`, `source_duration_statistics`, `feature_columns`, and the producer's `device_activity_receipt` when present preserve provenance. Summary partitions carry the same declaration and measurement identity; top-level analysis counts distinguish raw and pricing admissions. Raw event columns are not overwritten or reinterpreted as device measurements.

Both analysis and qualified fitting prepare their selected statistics before model fitting. The returned bound frame/facts/context determine the target and features. An affected gate uses `num_tokens` and `live_routing_token_count`; heldout reconstruction uses the actual source's live rows. Original and candidate duration/count targets and full identities are checked. Idle PREFILL CUDA_EVENT queries reject an old event-target or incompatible source-statistic declaration. Existing unaffected KERNEL_ONLY receipts remain usable with their explicit raw identities; there is no device-statistic fallback.

`load_case` rejects missing receipt policy, policy different from its analysis generation, different generation policies, and an explicit manifest policy different from the receipt. `fit_case` also checks the receipt policy before creating output.

## Environment

- Workdir: `/data/ycfeng/Frontier/.worktrees/step5-preview`.
- Interpreter: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`.
- Python 3.10.6, GCC 11.3.0; NumPy 2.2.6, pandas 2.3.3, sklearn 1.7.2, pytest 9.1.1.
- Virtual-memory soft limit: 31,457,280 KiB; `-B`; one OPENBLAS/OMP thread.
- Temp, test artifacts, logs and pytest cache: `/data/ycfeng/tmp/d31_causea_qualification_20261101_01`.

## Exact commands and observed results

Each pytest invocation used this exact setup from the workdir above:

```bash
ulimit -Sv 31457280
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR=/data/ycfeng/tmp/d31_causea_qualification_20261101_01 FRONTIER_TMP_ROOT=/data/ycfeng/tmp/d31_causea_qualification_20261101_01
```

Initial combined command:

```bash
timeout 900s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest -q tests/unit/test_step5_moe_curve_analysis.py tests/unit/test_step5_moe_qualified_models.py tests/unit/test_step5_moe_device_pricing.py tests/unit/test_step5_moe_curves_runtime.py --basetemp=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest01 -o cache_dir=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest_cache > /data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest01.log 2>&1
```

Expected: all requested cases pass. Observed: **FAIL**, exit 1; **2 failed, 121 passed in 110.42s**. Both new `_idle_source_rows` consumers failed with `ValueError: MoE opposite-frame/inapplicable target must be absent, not zero` at `frontier/moe_routing_runtime.py:148`. The CPU fixture filled quantize median/count fields even on groups whose `typed_operator_contracts` excluded that operator. It was corrected to fill only applicable raw/device statistics. No core validation was relaxed.

Targeted hypothesis verification:

```bash
timeout 900s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest -q tests/unit/test_step5_moe_curve_analysis.py tests/unit/test_step5_moe_qualified_models.py -k 'priced_shared_fit_keeps_live_gate_keys_and_device_heldout_actuals or consumer_records_priced_schema_and_raw_event_verdicts' --basetemp=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest02 -o cache_dir=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest_cache > /data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest02.log 2>&1
```

Expected: fixing applicability clears both failures without a bypass. Observed: **PASS**, exit 0; **3 passed, 93 deselected in 12.40s**.

Final combined command on the final five-file bytes:

```bash
timeout 900s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest -q tests/unit/test_step5_moe_curve_analysis.py tests/unit/test_step5_moe_qualified_models.py tests/unit/test_step5_moe_device_pricing.py tests/unit/test_step5_moe_curves_runtime.py --basetemp=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest03 -o cache_dir=/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest_cache > /data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest03.log 2>&1
```

Expected: all original R2, new integration and requested core-interface cases pass. Observed: **PASS**, exit 0; **123 passed in 112.58s**. No failures or skips. The two owned unit files collect 96 cases, retaining the original R2 test names and boundary cases; the additional requested interface files bring the combined total to 123.

Observed synthetic CPU acceptance values:

- Idle event median 0.2 ms / std 0.06 ms remains raw-rejected while stable selected device statistics admit; the R2 single-kernel branch uses selected device median/std.
- Actual shared fit keeps `(physical=1, live=0)` at **0.006 ms** and `(physical=1, live=1)` at **0.030 ms**, not their average. The paired count model predicts **3** on the idle key and has the same measurement identity.
- Heldout idle device actual **0.008 ms** vs prediction **0.006 ms** yields absolute error **0.002 ms**, relative error **0.25**. Raw event actual **0.2 ms** remains separately recorded; actual/predicted count remains **3/3**.
- Consumer records the two-feature gate schema, `source_pricing_median`, idle/live mapping, selected samples **20**, and raw rejection verdicts.
- Missing fields, nonfinite fields, device sample count/range failures, old targets, receipt/manifest/generation policy mismatches and existing physical/native/count conflicts are rejected by the covered paths.

The dedicated grep search over `tests/`, include `*.py`, pattern `moe_curve_analysis|moe_qualified_models`, found no other importing unit-test file.

```bash
git diff --check -- tests/integration/step5_pd/moe_curve_analysis.py tests/integration/step5_pd/moe_qualified_models.py tests/unit/test_step5_moe_curve_analysis.py tests/unit/test_step5_moe_qualified_models.py task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py
```

Observed: **PASS**, exit 0, no output. Exact owned-code diff stat:

```text
 .../verify_consumer01.py                           |  11 +-
 tests/integration/step5_pd/moe_curve_analysis.py   | 192 ++++++++++++--------
 tests/integration/step5_pd/moe_qualified_models.py | 138 +++++++++-----
 tests/unit/test_step5_moe_curve_analysis.py        | 198 ++++++++++++++++++++-
 tests/unit/test_step5_moe_qualified_models.py      | 192 ++++++++++++++++++--
 5 files changed, 582 insertions(+), 149 deletions(-)
```

## Handoff and limits

No unresolved core interface request was identified by these checks. Existing core review and clean-source provenance acceptance remain owned by the parent. This validates synthetic CPU behavior against the current dirty core; it is not native device timing, completed package qualification, real runtime coverage, or G/E acceptance. The consumer fixture's native wire label is synthetic and must not be cited as measured latency evidence.

The parent must regenerate complete Cause-A CUDA_EVENT analyses/exports/receipts with all selected device statistics and consistent policy after accepting the core/integration source. Do not reuse event-target idle models or restart the independent clean-`fb55acce` Cause-B rebuild. A clean-source provenance check remains outside this subagent's no-commit scope.

Checkpoint: `evidence/d31_causea_qualification_20261101_01/check_progress01.md`. Both new task documents are ignored by the existing `task_memory/*` Git rule and require explicit parent staging if committed. All raw test logs remain at the scratch paths above; no shared progress file was edited.

## Primary actual native-KO consumer validation

This is a consumer-only check on the already completed D31.11b PREFILL exports, not a new raw analysis, fit, device price, source admission or runtime. The one-off script copies each compressed CSV and receipt into a distinct output directory and changes only the copied receipt's target path. Original payload and receipt SHA256 are checked before and after. The existing verifier is executed without bypassing its production CSV reader, frame/identity, quality or selected-statistic checks.

Workdir and Python are unchanged. Exact command:

```bash
ulimit -Sv 31457280
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/data/ycfeng/tmp/d31_causea_qualification_20261101_01 PYTHONDONTWRITEBYTECODE=1
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_causea_qualification_20261101_01/consumer_actual01.py
```

Per-case subprocess command: the same Python `-B`, `evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py`, and `/data/ycfeng/tmp/d31_causea_qualification_20261101_01/consumer_actual01/<case>/moe_kernel_only.csv.gz`. Logs, command arrays, source hashes, original receipt hashes and timestamps are retained in that directory's `result.json`, `<case>/consumer.log` and `<case>/moe_kernel_only.csv.consumer.json`.

Expected: 36/72 complete frames and 42/84 applicable observations; all target statistics remain raw `.median`; selected/raw admission is identical; original input/receipt hashes are unchanged; zero heldout promotion, refit or publication.

| Case | Expected / actual frames | Expected / actual observations | R2 std-branch rows | Exact std range (µs) | Median range (µs) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| H20032 PREFILL KO | 36 / 36 | 42 / 42 | 3 | 0.287883831–0.401947941 | 3.072–3.104 | PASS, exit 0 |
| H20064 PREFILL KO | 72 / 72 | 84 / 84 | 3 | 0.213514964–0.391819713 | 3.104–3.1195 | PASS, exit 0 |

All six std-branch rows have kernel count 1 and 20 samples. Their exact CV values exceed 5% (H20032 9.087242%–12.326099%; H20064 6.749541%–12.146624%), while median < 10 µs and std <= 1 µs. Both source CSVs and both original receipts retain identical SHA256. No source file, old consumer result or active rebuild artifact is overwritten.

Observed case execution times: H20032 2026-11-01T07:57:50.893232Z–07:57:53.612443Z; H20064 07:57:53.638246Z–07:57:56.308605Z. This confirms unaffected native-KO consumption with the current qualification code. It does not establish new native CUDA_EVENT device timing, all 19 cause-B keys, full position coverage, clean-source provenance, or G/E. Core source is still uncommitted at this check.

## Review correction: D31.11a-qualification-review01-P1

The Standards reviewer found that `heldout_query` used `get_moe_profiling_operators()` without native applicability context to find an already-qualified operator. That selector excludes legal FP8 `moe_input_quantize` when context is None, and its `next(...)` raises uncaught `StopIteration` for both CUDA_EVENT and KERNEL_ONLY. The original 123-test suite did not exercise this quantize evaluation seam.

The correction changes only the import and lookup in `tests/integration/step5_pd/moe_qualified_models.py` to the existing `get_moe_family_operator_by_profiling_name(row['operator'])`. No custom name map, applicability override, fallback or exception catch was added. The only other code edit is the two-family regression in `tests/unit/test_step5_moe_qualified_models.py:529`.

The regression uses existing source metadata/registry fixtures, asserts legal FP8 preparation, runs the real scope filter, priced binder, shared duration/count fitting and original cache loading, then calls the real `evaluate_heldout`/`heldout_query`/`query_model`. It mocks none of those paths. Heldout input IDs are separate from training input IDs.

| Verification | Observed result |
| --- | --- |
| Real quantize RED, before lookup correction | Expected FAIL: 2 failed, 37 deselected in 9.80s; CE and KO both raise `StopIteration` at line 291. |
| Same quantize test after correction | PASS: 2 passed, 37 deselected in 9.40s. |
| Existing 96 integration cases plus two new cases | PASS: 98 passed in 36.69s; no failure or skip. |
| Two-path `git diff --check` | PASS, exit 0, no output. |

Both families return all six heldout rows. Duration predictions are 0.030 ms for active physical1/live1; idle physical1/live0 is 0.006 ms under CUDA_EVENT device pricing and 0.200 ms under raw KERNEL_ONLY pricing. Each query returns the original kernel count 3, with zero duration/count error against the synthetic fixture actual. Targets remain `.source_pricing_median` for CE, `.median` for KO and `.kernel_count` for both count models.

Exact commands, the selected RED stack, diff counts relative to the immutable reviewed snapshot, and limits are recorded in `evidence/d31_causea_qualification_20261101_01/review01_p1.md`. Checkpoint: `evidence/d31_causea_qualification_20261101_01/review01_p1_check_progress.md`.

This follow-up did not edit core, other integration files, parent progress or the candidate worktree, and did not rerun core/fidelity, inspect the independent collective_sim_core environment issue, run GPU/platform/cloud/SSH operations, delegate or commit. The parent's pending Spec review and clean-candidate acceptance remain separate; this CPU correction does not authorize source promotion.
