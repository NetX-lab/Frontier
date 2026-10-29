# D31 Item4 measurement-family regression tests — 2026-10-29

Scope: bounded test worker. The lead owns core changes, DES, fidelity, and task records.

## Changed files

- `/data/ycfeng/Frontier/.worktrees/step5-preview/tests/unit/test_step5_prefill_measurement_family.py` — new selector regression file.
- `/data/ycfeng/Frontier/.worktrees/step5-preview/tests/unit/test_step5_measured_manager.py` — revised existing manager regression file.

No core files, deferred tests, task records, or Git state were edited by this worker.

## Results

| Run | Source state | Result | Evidence |
| --- | --- | --- | --- |
| Selector target red | HEAD `26cc28eaf8abaf2eb41743e6faa5962036b81ca2`, before core correction | 9 failed, 18 passed, 0 errors, 0 skipped; 1.65 s | `selector_red2.log`, `selector_red2.xml` |
| Selector green | Same HEAD plus lead-owned core correction | 27 passed, 0 failed | selector cases in `family_tests1.xml` |
| Initial joint run | Same HEAD plus lead-owned core correction | 51 passed, 1 failed; 74.58 s | `family_tests1.log`, `family_tests1.xml` |
| Final manager run | Same lead-owned core correction | 25 passed, 0 failed, 0 errors, 0 skipped; 63.99 s | `manager_final.log`, `manager_final.xml` |

The final files therefore have 52 passing cases across the selector and manager runs. This is not a claim that one final combined invocation ran all 52 cases.

The nine target reds are ordinary assertions that CUDA_EVENT was returned where KERNEL_ONLY was required. They cover FULL/PIECEWISE dummy forwards, populated and empty EP source lanes, a mixed PIECEWISE cohort, and a one-token PREFILL extension with context. Actual `bind_forward_start`, `DummyForwardBatch`, `EPBatchGroup`, and the production graph-mode reader are used. Base initialization computes the measured-Step capability. Final selector fixtures use explicit `kv_cache_dtype="bfloat16"`. Graph activation and eager two-stream operator/step-family behavior are checked through existing activation methods.

The initial `selector_red.log` has 26 fixture failures and 1 pass; it is retained but is not target-red evidence. The two fixture causes were missing explicit Step cache dtype and the incorrect expectation that dummy bookkeeping tokens were empty. `selector_red2.log` is the corrected target red. The initial joint run's only failure was an unsupported full Step PD-AF manager setup; that case was replaced with a declaration-only scope check. Its failed log is retained unchanged.

## Manager initialization evidence

Supported complete initialization uses only a PREFILL provider with TP8/DP4/EP32 and distinct CUDA_EVENT/KERNEL_ONLY input files generated as labelled, unadmitted CPU fixtures. No category fitting/publication spy is used in the complete-bundle test. Graph policies `full_decode_only`, `piecewise`, and `full_and_piecewise` all initialize and publish complete generic compute families independently of DECODE.

At 16 input tokens, the selected PREFILL physical contracts return KERNEL_ONLY norm/dense/shared values of 0.16 ms, routed FP8 MoE 0.32 ms, and routed BF16 MoE 0.48 ms. Eager fixtures independently encode 10 times those values. Both family queries must return their own values and kernel count 7. The views also require input/final boundaries, post-attention norm, dense and shared projections/activation, MoE, and FFN merge; bundle registrations retain BF16/FP8/FP32 precision coverage.

The `none` case passes with absent kernel-only linear/MoE input paths and keeps generic compute eager. Synthetic mode trains/publishes no models. PD-AF is tested at declaration/selector scope only. Native per-step prices are not predictor inputs or test oracle values here.

## Environment and exact commands

CWD: `/data/ycfeng/Frontier/.worktrees/step5-preview`

Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python 3.10.6.

All runs used `ulimit -v 31457280`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/data/ycfeng/tmp`, `FRONTIER_TMP_ROOT=/data/ycfeng/tmp`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview:/data/ycfeng/Frontier/.worktrees/step5-preview/tests/unit`.

Target red, subprocess timeout 60 s (outer command timeout 90 s):

```sh
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m pytest tests/unit/test_step5_prefill_measurement_family.py -q -p no:cacheprovider -p no:logging --basetemp /data/ycfeng/tmp/d31_item4_20261029/family_fix/selector_red2_tmp --tb=short --junitxml /data/ycfeng/tmp/d31_item4_20261029/family_fix/selector_red2.xml
```

Initial joint run, subprocess timeout 180 s (outer command timeout 210 s):

```sh
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m pytest tests/unit/test_step5_prefill_measurement_family.py tests/unit/test_step5_measured_manager.py -q -p no:cacheprovider -p no:logging --basetemp /data/ycfeng/tmp/d31_item4_20261029/family_fix/family_tests1_tmp --tb=short --junitxml /data/ycfeng/tmp/d31_item4_20261029/family_fix/family_tests1.xml
```

Final manager run, subprocess timeout 180 s (outer command timeout 210 s):

```sh
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m pytest tests/unit/test_step5_measured_manager.py -q -p no:cacheprovider -p no:logging --basetemp /data/ycfeng/tmp/d31_item4_20261029/family_fix/manager_final_tmp --tb=short --junitxml /data/ycfeng/tmp/d31_item4_20261029/family_fix/manager_final.xml
```

The corresponding `*_run.json` files preserve start/end timestamps, exit status, runtime version, cwd, commands, and limits. Final run environment variables are also recorded in `manager_final_run.json`.

## Limits and handoff

These are CPU selector/initialization regressions, not native measurements, DES equality, E2E accuracy, or the 77-case fidelity gate. Those validations remain with the lead. No GPU, platform, cloud, or Git operation was performed. No additional manager baseline run was needed after the lead's correction; manager regression evidence is green on the corrected shared workspace, while the selector target red is retained from the uncorrected HEAD.
