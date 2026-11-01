# Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Review P2: role bindings and cold/warm requested boundaries pass; affected run's one missing-role fixture is corrected and all 21 checks of that file pass. |
| 2026-11-01 | Primary reproduced review P1 and added a production-caller rejection/regression; P2 role isolation remains under analyzer investigation. |
| 2026-11-01 | Recorded the scoped Cause-A implementation, validation commands, and profiling-package handoff. |

# D31.11a idle-source device-activity pricing

## Scope and observed implementation

This change implements D31.11a and its analyzer-confirmed interpretation. It does not publish prices, submit jobs, use cloud/SSH/platform access, commit changes, or edit the five files owned by the concurrent consumer/admission subagent. The pre-existing changes under `task_2026-10-22_step5_position_routing` remain untouched.

`MoEWrapper._profile_cell_callable` records `moe_iteration/0` through `moe_iteration/19` around the native callable in its existing paired RECORD_FUNCTION pass. L2 eviction and per-iteration prefill_hot preparation remain outside each root. `parse_device_activity` associates the operator annotation with that iteration and sums kernels plus device copies. Per-iteration kernel counts must equal the existing paired count owner; they still exclude copies. Both event and paired passes require 20 samples. Exceptions restore the original profiling method and clear timer state.

Every position CUDA_EVENT cell now has additional `time_stats.<operator>.device_activity_{min,max,mean,median,std,count}` fields. Existing event columns retain their original values. Durations are in milliseconds and std is population std, matching existing timing statistics. The `device_activity_receipt` JSON column maps the exact serialized cell to a trace path relative to the MoE output directory, ordinal/root annotation, operator annotation, per-iteration times/counts, and skipped-activity counts. Retain those trace files with the CSV for GPU-free reparsing.

The shared rule is `frontier/execution_time_predictor/step5_moe_pricing.py:step5_moe_duration_statistic`. Only PREFILL + CUDA_EVENT + ep_agnostic + live rows 0 chooses `device_activity_median`; all other rows choose `median`. Training materializes `time_stats.<operator>.source_pricing_median` without changing the raw input frame. This derived fit column is not a new raw producer statistic. Missing, nonfinite or nonpositive selected device coverage raises clearly before fitting. The duration target and idle/live statistic mapping enter the existing measurement/cache identity. Duration/count models use the same identity and feature keys; the predictor validates the declared target and rejects an old event-priced idle model.

An affected source gate includes `live_routing_token_count` in its declared feature identity. This is necessary when active and idle observations share physical rows: the two target classes must not be averaged. Unaffected roles/families retain their original feature schema and target/cache contract. Curve lookup still selects one exact same-width native binding; there is no second duration model selector, cross-family lookup, fallback price, or diagnostic price. Kernel-gap, host launch/drain and lane-max accounting are unchanged.

## Verification environment and commands

Workdir: `/data/ycfeng/Frontier/.worktrees/step5-preview`. Interpreter: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python 3.10.6, NumPy 2.2.6, pandas 2.3.3, sklearn 1.7.2, pytest 9.1.1. All commands use `ulimit -Sv 31457280`, `-B`, `PYTHONPATH=$PWD`, one OPENBLAS/OMP thread, timeouts and scratch under `/data/ycfeng/tmp/d31_causea_impl_20261101_01`.

```bash
ulimit -Sv 31457280
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
ROOT=/data/ycfeng/tmp/d31_causea_impl_20261101_01
timeout 900s "$PY" -B -m pytest tests/unit/test_step5_moe_device_pricing.py tests/unit/test_step5_device_activity.py tests/unit/test_step5_moe_profiling.py tests/unit/test_step5_gating_physical_features.py tests/unit/test_step5_moe_curves_runtime.py tests/unit/test_step5_measured_ffn.py tests/integration/test_step5_measured_main.py -q --basetemp="$ROOT/pytest_affected03"
timeout 900s "$PY" -B -m pytest tests/unit/test_step5_moe_device_pricing.py tests/unit/test_step5_device_activity.py tests/unit/test_step5_moe_profiling.py tests/unit/test_step5_gating_physical_features.py tests/unit/test_step5_moe_curves_runtime.py tests/unit/test_step5_measured_ffn.py tests/unit/test_step5_measured_training.py tests/unit/test_moe_prediction_coverage.py tests/unit/test_moe_grouped_gemm_padded_features.py tests/integration/test_step5_measured_main.py tests/integration/test_pr33_nondummy_acceptance.py -q --basetemp="$ROOT/pytest_final07"
timeout 180s "$PY" -B -m pytest tests/unit/test_step5_moe_device_pricing.py -k independent_trainer -q --basetemp="$ROOT/pytest_independent06"
```

| Check | Expectation | Observed | Status |
| --- | --- | --- | --- |
| Initial affected02 | No failures | 150 passed, 36 skipped, 3 failures caused by an undeclared live feature on unaffected gate models | FAIL, corrected at prediction boundary |
| Final affected03 | No failures | 157 passed, 36 skipped in 209.07s | PASS |
| Training04 | No failures | 99 passed, 2 fixture failures: __new__ omitted the constructor's cluster role; fixed with explicit MONOLITHIC | FAIL, corrected fixtures |
| Training05 | No failures | 101 passed, 1 new fixture failure: independent trainer correctly rejects operator_curves; replaced with its supported physical_point fixture | FAIL, corrected fixture |
| Independent06 | Same source pricing in the independent physical_point trainer | 1 passed, 23 deselected in 5.68s | PASS |
| Combined final07 | No failures on the final sources and fixtures | 236 passed, 36 skipped in 288.80s | PASS |
| Synthetic topk | 12 kernels + 2 copies = 16.2 us, 20 associations; priming/L2 excluded | All synthetic trace/callable cases pass in affected03 | PASS |
| Barrier / lane max | max(600,21)=600 us; max(10,21)=21 us | Both examples pass in affected03 | PASS |
| First default fidelity | 77/77 identical; 519/519 identical cache names | 77 identical, zero mismatches/failures/missing evidence; 519 files each, zero name differences; comparator exit 1 only for the expected dirty-source provenance finding | PASS numerical/cache; not clean provenance |
| Final-core default fidelity02 | Repeat on the exact final core SHA256 snapshot | 77/77 identical; 519/519 equal cache names; zero mismatches/failures/missing evidence; all eight final core SHA256 values match; comparator exit 1 only for the expected dirty-source provenance finding | PASS numerical/cache; not clean provenance |

Raw logs are retained as `pytest_affected02.log`, `pytest_affected03.log`, `pytest_training04.log`, `pytest_training05.log`, `pytest_independent06.log`, `pytest_final07.log`, and fidelity logs under the scratch root. The runtime environment lacks torch, so tests requiring the real imported GPU profiling module are skipped; the production callable is also executed directly from its AST with a synthetic trace transport. This does not establish native GPU timing or admission. Independent operator_curves remain unsupported and still require the shared manager; no compatibility path was added.

Selected final evidence is retained locally in `evidence/d31_idle_source_device_activity_20261101_01/`: `pytest_final07.log`, `fidelity_compare02.log`, `comparison.json`, `fidelity_source_receipt02.json`, and `validation_receipt01.json`. `git diff --check` passes. The scoped tracked-code diff is 13 files, 127 insertions and 27 deletions; the 38-line pricing module and 276-line unit test are untracked and deliberately unstaged. Task records are ignored by the existing `.gitignore:171`; no ignore rule or Git index was changed.

The saved default fidelity command is `evidence/d31_scheduler_geometry_20261101_01/run_fidelity01.sh`. It compares a complete fresh clean-cache candidate against `/data/ycfeng/tmp/d31_gate_physical_fidelity_20261031_01/candidate01`. To avoid deleting the current repository's active cache and to respect the no-commit instruction, local fidelity uses an isolated shared clone with the changed source files copied in and a SHA256 receipt. Its uncommitted source is honestly reported by the provenance gate; numerical and cache-name equality must not be described as clean-source provenance.

Exact final-core fidelity commands, run from `/data/ycfeng/tmp/d31_causea_impl_20261101_01/fidelity_source` with the same interpreter and limits, plus `TMPDIR=$ROOT`, `PYTHONDONTWRITEBYTECODE=1`, one MKL thread, `WANDB_DISABLED=true` and `VIDUR_DISABLE_WANDB=1`:

```bash
timeout 1800s "$PY" -u -B tests/e2e/refactor_fidelity/run_matrix.py run --repo-root "$PWD" --label candidate02 --output-root "$ROOT/fidelity02" --python-bin "$PY" --clean-cache
timeout 300s "$PY" -u -B tests/e2e/refactor_fidelity/run_matrix.py compare --output-root "$ROOT/fidelity02" --baseline-label /data/ycfeng/tmp/d31_gate_physical_fidelity_20261031_01/candidate01 --candidate-label candidate02
```

## Concurrent-owner handoff

- `tests/integration/step5_pd/moe_curve_analysis.py`: use the shared row-specific statistic rule for all six duration quality fields, and held-out `actual_ms`; keep kernel_count from the existing field. Retain raw event observations alongside the selected pricing statistic. Preserve the frame and bound facts returned by `step5_operator_training_rows`; do not discard the derived target or declared source feature identity. Train/query using that declaration. Missing required device statistics must fail clearly.
- `tests/integration/step5_pd/moe_qualified_models.py`: qualification and held-out errors use the same rule. Derive candidate identity, declared target and source feature schema from the pricing context, not a fixed gate schema. Query the actual source frame's live rows when the model declares that feature; keep complete width/native-source/duration-count pairing. Models with old target identities must not be reused for idle prices.
- `tests/unit/test_step5_moe_curve_analysis.py`: add idle event-high-CV/device-stable admission, active/unaffected event quality, missing-device rejection, held-out device actuals and raw-event preservation.
- `tests/unit/test_step5_moe_qualified_models.py`: cover derived target/identity, affected gate live feature, old-target rejection, actual source query reconstruction and paired count owner; retain existing exact-width/native-source rejection tests.
- `task_memory/.../verify_consumer01.py`: apply row-specific quality selection and record `context['operator_facts']['feature_columns']` plus the declared target/mapping instead of pre-pricing features. Verify 20 device samples on affected rows and preserve whole-cell/source pairing. Do not reinterpret old event medians as device activity.

## GPU-package handoff: local evidence only

The original ready receipts are `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/ready_packages01.json` and `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/ready_packages01.json`. Both use `tests/integration/step5_pd/moe_curve_stage.py build --case <case> --role PREFILL --methods cuda_event --train-inputs <frozen train> --heldout-inputs <frozen heldout> --profile-plan <plan> --image-publication <native receipt> --dependency-site <offline site> --run-id <fresh generation> --output-dir <fresh stage>`, followed by its existing `verify` command. Stage creation requires a committed clean source; the parent must finalize that source rather than reuse an old stage archive.

| Original package | Existing stage | Train / held-out cells | EP / gathered width |
| --- | --- | --- | --- |
| `item2b_h20032_prefill_cuda_event_20261030_01` | `/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_cuda_event/stage` | 36 / 72 = 108 | 16 / 6129 |
| `item2b_h20064_prefill_cuda_event_source_followup_20261031_01` | `/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01/stages/h20064_prefill_cuda_event_source_followup_20261031_01/stage` | 72 / 144 = 216 | 32 / 6131 |

Their manifest producer entry point is `python -B -m frontier.profiling.moe.main --disable_ray --num_gpus 1 --models stepfun-ai/Step-5-Preview --num_tensor_parallel_workers 1 --expert_parallel_sizes <16 or 32> --num_tokens_list <6129 or 6131> --max_tokens <same> --precision BF16 --profile_method cuda_event --device h200 --load_distributions balanced --num_samples_per_distribution 1 --routing_runtime_path position_cyclic --routing_input_file profile_artifacts/moe_inputs_<train or heldout>.json --output_dir <fresh generation>/<split>/moe --yes --source_revision <new clean producer revision> --model_config_revision <declared model revision>`.

Each replacement package must contain the complete frozen train/held-out inventory and native source receipts, new CUDA_EVENT CSVs with unchanged event columns plus all six device-activity statistics, paired kernel counts, one cell/sample/trace receipt per CSV cell, all referenced raw Kineto traces, producer/source/config revisions and source pins, worker logs and terminal/lifecycle evidence. The existing source widths and binding identities must remain exact. No separate KERNEL_ONLY package or standalone diagnostic is a substitute for the paired device statistic. Complete inventory, device sample count/quality, held-out accuracy and actual runtime coverage remain to be verified on GPU by the parent session; no GPU package was created or run here.

## Open limits

Actual device-activity CV may still exceed the existing admission threshold. The implementation intentionally does not fall back to event/KERNEL_ONLY/diagnostic prices. New raw measurements, consumer qualification, runtime coverage, routing review and clean G/E remain outside this subagent's completed CPU scope. The dirty-source default comparison must be followed by a clean-source provenance check after the parent commits the accepted change.

## Primary review P1 regression

Environment and interpreter are unchanged (Python 3.10.6). Workdir: `/data/ycfeng/Frontier/.worktrees/step5-preview`; scratch: `/data/ycfeng/tmp/d31_causea_orphan_copy_20261101_01`.

The primary ran the synthetic topk fixture through the real parser after removing CPU copy launch correlation 12 while retaining its GPU copy. Before repair, the parser returned 0.0154 ms instead of 0.0162 ms for iteration 0, with 12 kernels and `skipped_uncorrelated_activity_count=1`. This reproduces the incomplete-price path. The parser's existing exclusion contract is retained; only the production pricing caller now rejects unassociated activity before emitting statistics.

```bash
ulimit -Sv 31457280
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" TMPDIR=/data/ycfeng/tmp
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest -q tests/unit/test_step5_moe_device_pricing.py tests/unit/test_step5_device_activity.py --basetemp=/data/ycfeng/tmp/d31_causea_orphan_copy_20261101_01/pytest01
```

Expected: missing-copy-launch activity fails in the production caller; normal 12-kernel/2-copy sample remains 0.0162 ms, 20 samples retain original event statistics, proven preparation remains excluded and original method is restored after failure. Observed: **59 passed in 20.86 s, exit 0**. Raw evidence: `result.json`, `missing_copy_launch.json`, `pytest01.log` in the scratch root. No GPU was used. Review P2 and qualification integration remain open, so this is not complete source admission.

The primary also inspected only the four retained `results04/traces/group_*_traced.json` files from the existing same-pass diagnostic. Device records (kernel/gpu_memcpy) total 364, 364, 344 and 344; all have a non-null correlation present in a CUDA runtime/driver record, with **zero unlinked activities in each trace**. Receipt: `/data/ycfeng/tmp/d31_causea_orphan_copy_20261101_01/native_link_check01.json`. This is limited evidence that the new strict check is compatible with those real trace transports; it does not prove the new paired producer's ownership, timing or qualification and supplies no prices.

## Review P2: shared physical_point role isolation

### Request, cause and scoped correction

[Original Request] D31.11a-review01-P2 requires native-position CUDA_EVENT physical_point models to reuse the existing `prediction_cluster_type` binding mechanism. Keep strict context/source/width/count identities; leave generic registry/hash algorithms, non-position and KERNEL_ONLY identities unchanged. Do not commit, run GPU/platform/cloud/SSH, duplicate the old reproducer, edit concurrent-owner files or redo dirty-clone fidelity.

Before-fix evidence is preserved by analyzer `ses_e69f6d709ffeKcnlt8Me5ExZ7x` under `/data/ycfeng/tmp/d31_causea_role_repro_20261101_01/{reproducer.py,original_command.sh,observed_output.txt,evidence.md}`. Its exact retained output shows only the first role fitting: P->D selects `source_pricing_median` and D rejects it; D->P selects `median` and P rejects it. P idle is 0.007 ms; D idle is 0.0101 ms. This command was not rerun. Its predictor boundary was injected, so it did not test requested-binding construction or warm disk-cache behavior.

`step5_moe_role_bound` centralizes the existing curves condition plus native-position CUDA_EVENT physical_point. FFN signatures, duration/count selected metadata, requested binding and both candidate selectors use it. The registry's nested metadata comparison is exact, so affected event bindings record the effective `moe_prediction_coverage=physical_point` for both absent and explicit declarations. Raw CSV declarations are unchanged. Existing curves keep their already-declared value; physical_point KERNEL_ONLY and non-position identities are untouched. This adds no configuration, measurement family, generic registry/hash change, alternative price selector or fallback.

Source feature projection uses the selected model's declared feature names. Configured cluster role selects the pricing policy; the actual source frame supplies live rows. Equal physical widths keep P active event and P idle device keys distinct, while D retains its event target and original gate schema.

Changed source: `step5_moe_pricing.py` (shared role predicate), `prediction_family_trainers.py` (dedup signature), `step5.py` (paired role metadata), `sklearn_moe_execution_time_predictor.py` (requested binding/schema projection), `step5_moe_curves.py` and `moe_routing_workload.py` (role-filtered candidates). New regression: `tests/unit/test_step5_moe_role_binding.py`. `tests/unit/test_moe_grouped_gemm_padded_features.py` adds the configured MONOLITHIC role to one direct training-row fixture, matching that test's existing shared/independent contexts. P1's producer guard and missing-copy test remain intact; neither file was edited during P2.

### Regression command and observed results

Workdir/interpreter/limits are the same as above. Scratch root: `/data/ycfeng/tmp/d31_causea_impl_20261101_01/review01_p2`.

```bash
ulimit -Sv 31457280
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
ROOT=/data/ycfeng/tmp/d31_causea_impl_20261101_01/review01_p2
timeout 300s "$PY" -B -m pytest tests/unit/test_step5_moe_role_binding.py -q --basetemp="$ROOT/pytest_p2_03" > "$ROOT/pytest_p2_03.log" 2>&1
timeout 900s "$PY" -B -m pytest tests/unit/test_step5_moe_role_binding.py tests/unit/test_step5_moe_device_pricing.py tests/unit/test_step5_device_activity.py tests/unit/test_step5_moe_profiling.py tests/unit/test_step5_gating_physical_features.py tests/unit/test_step5_moe_curves_runtime.py tests/unit/test_step5_measured_ffn.py tests/unit/test_step5_measured_training.py tests/unit/test_moe_prediction_coverage.py tests/unit/test_moe_grouped_gemm_padded_features.py tests/integration/test_step5_measured_main.py tests/integration/test_pr33_nondummy_acceptance.py -q --basetemp="$ROOT/pytest_affected04" > "$ROOT/pytest_affected04.log" 2>&1
timeout 300s "$PY" -B -m pytest tests/unit/test_moe_grouped_gemm_padded_features.py -q --basetemp="$ROOT/pytest_fixture05" > "$ROOT/pytest_fixture05.log" 2>&1
```

| Check | Expected | Observed | Status |
| --- | --- | --- | --- |
| P2_01 collection | Executable test | Invalid import of a nonexistent fixture converter; replaced with existing immutable source constructors | FAIL, test setup corrected |
| P2_02 first real execution | Both orders/declarations and warm cache pass | Real dedup/cache/candidate paths advanced; test decoded selected metadata incorrectly, and explicit coverage exposed exact requested-binding mismatch | FAIL, fixture decoding and affected binding corrected |
| P2_03 | Both orders, absent/explicit coverage, real loader/fitting/disk cache/registry/requested binding and candidate selectors | 10 passed in 71.21 s; exit 0 | PASS |
| Affected04 including P1 | No failures on the affected core/fixtures | 246 passed, 36 skipped, 1 failed in 353.17 s; the direct prefill_hot fixture omitted cluster_type | FAIL, fixture corrected |
| Fixture05 | Rerun the changed file, including the exact failing test | 21 passed in 8.58 s, exit 0 | PASS; all previously passing affected checks remain unchanged |
| Scoped whitespace check | No diff whitespace errors | `git diff --check` exit 0 | PASS |

The four role scenarios share one real `ExecutionTimePredictionModelManager` instance and signature set within each order; every scenario creates a cold and warm manager over one real disk cache. The real loader, FFN trainer, selected-operator fitting, registry, `_step5_ffn_model` request construction, physical-point candidate lookup and collective-plan lookup execute. Warm estimator construction is forbidden by the test, proving no refits. Tests retain both role hashes, paired count identities/targets/keys (count 3), P idle 0.007 ms, P active 0.0101 ms and D active/idle 0.0101 ms. Source physical rows are 1 for both live 1 and live 0. Wrong role, installed-source receipt, source layout width and unmeasured physical width reject. Six predicate cases cover absent/explicit point, non-position and existing KERNEL_ONLY/curves behavior.

Limits: synthetic CPU timings and counts, narrow FFN initialization seam rather than full manager constructor/CLI/Simulator, no native GPU association/quality/admission or full request execution. Final committed-source 77-case fidelity is deliberately left to the primary after all integration corrections land. P2 does not close the separate qualification/integration work or G/E acceptance.

Final evidence: `evidence/d31_idle_source_device_activity_20261101_01/review01_p2/{change.diff,manifest.json,validation_receipt.json,pytest_p2_03.log,pytest_affected04.log,pytest_fixture05.log,check_progress_2026-11-01_p2.md}`. The incremental P2 delta is compared to the immutable `review01/snapshot`, not to unrelated current work. P1's exact remaining delta and SHA256 are retained separately as `moe_wrapper_p1.diff` and `test_step5_moe_device_pricing_p1.diff`. The affected suite's sole failure is resolved by a test-only configured-role field; no core change occurred after Affected04. Across Affected04 and the changed-file rerun, all 247 unique affected checks pass; 36 remain skipped. This is a combined result, not a fresh single-run 247/36 result.
