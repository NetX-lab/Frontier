# D31 Item2b numerical analysis entry

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | Implement the measured-cell numerical analysis entry and verify seven CPU cases; native execution remains pending. |

## Scope and result

CPU checks PASS (7/7). The new `tests/integration/step5_pd/moe_curve_analysis.py`
reads the four train/held-out CSVs against the frozen input inventories. It reuses
`position_moe_operator_facts`, `filter_moe_operator_rows`, selected feature checks,
shared-manager `_train_single_model`, and each model's `MoEOperatorCurveSupport`.
The input files and production predictor options are read-only. It writes only
analysis-local observations, admitted partition CSVs, fitted caches and held-out
prediction/error records. These files are not published prediction inputs.

Admission checks retain sample counts, CV and paired duration/counts. Rejected
training observations cannot enter fitting or ordered-count support. Native
source/runtime identity must match between train and held-out. Kernel-count
conflicts between methods stop fitting. Empty-local and all-dummy queries use
their separate existing exact keys; out-of-domain queries retain their reasons.
No per-operator error threshold, whole-step input or canonical coverage claim is
introduced. The output describes numerical evidence, not an E2E runtime replay.

## Commands and observed checks

Working directory: `/data/ycfeng/Frontier/.worktrees/step5-preview`.
Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (3.10.6).
Environment: PYTHONDONTWRITEBYTECODE=1, PYTHONPATH=$PWD,
OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1;
ulimit -v31457280. All temporary files remain under /data/ycfeng/tmp.

```bash
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python tests/integration/step5_pd/moe_curve_analysis.py --help
timeout 90s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m pytest tests/unit/test_step5_moe_curve_analysis.py -q --basetemp /data/ycfeng/tmp/d31_pytest/item2b_analysis02 -p no:cacheprovider -p no:logging
```

The actual CLI help exits0. The first pytest invocation had4PASS/1FAIL because
the new CPU fixture used lowercase `cuda_event` instead of MeasurementType's
actual value; corrected the fixture to the enum value. No product behavior
changed. The second invocation, after adding the shared-fit exclusion case,
passes6/6 in7.57s. It covers the exact CV boundary, invalid statistics/counts,
undefined relative error for actual zero, ordered-count feature aliases, empty
launch kinds, inventory completeness, CPU-evidence rejection and actual shared
fitting without rejected/held-out rows. CPU fixtures remain labeled cpu_fixture.
A direct pandas probe confirms source keys with a missing EP rank align with
paired gathered keys after reordering.

The review found one P2 reporting omission: the held-out order/source-allocation
pairs were not compared explicitly. The correction adds declared --heldout-pair
inputs, validates that global live positions match, and writes heldout_pairs.csv
with actual/predicted durations/counts, differences and both quality/domain
verdicts. It adds no threshold. The affected final suite passes7/7 in8.10s using
basetemp item2b_analysis03; raw output is retained in
evidence/d31_item2b_curve_analysis_20261029/pytest03.log. Reviewer confirmation
closes the P2 with no remaining finding (review_2026-10-29_item2b_curve_analysis.md). Actual complete native CLI execution awaits the original stage04 job's four CSVs. No existing simulator code
changed, so the already verified77/77 and519/519 cache evidence remains applicable;
the matrix is not repeated for this analysis-only addition.

## First native CSV, preliminary only

The first864/864 training CUDA_EVENT cells are saved. A read-only copy from the
exact task cloud path is at /data/ycfeng/tmp/d31_item2b_analysis_20261029/first_train/moe.csv
(454235477 bytes). On clean source16d83e79, actual frozen input inventory, native
operator facts, source validation and feature reconstruction pass. FP8 selects
DeepGemmExperts; BF16 selects TritonExperts. No fit or price was produced here.

A scoped pandas read of timing columns finds20 samples for every operator row.
Within-run CV<=5%: gating linear0/48 and routing0/48 for each layer group;
FP8 input quantize6/48; FP8 grouped GEMM0/384; BF16 grouped GEMM354/384.
Raw kernel counts are respectively1,12,1,11 and6. These are first-file checks;
paired KERNEL_ONLY, held-out, terminal and complete admission remain pending.
The selected JSON summaries are under evidence/d31_item2b_curve_analysis_20261029/.
No healthy worker is stopped for this auxiliary quality verdict.
