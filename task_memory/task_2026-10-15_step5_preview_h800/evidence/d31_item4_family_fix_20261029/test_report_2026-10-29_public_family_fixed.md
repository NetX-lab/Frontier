# D31 Item4 public predictor fixture correction — 2026-10-29

## Scope and changes

Only `tests/unit/test_step5_measured_public_predictor.py` was edited in this follow-up.

The existing `_tables` fixture now generates separate KERNEL_ONLY linear/MoE input files, with explicit stage boundaries, before the existing CUDA_EVENT-labelled generation context. The predictor configuration binds both new files explicitly. Existing numerical, operator proof, boundary, stage ledger, and trace assertions remain in place.

Actual `bind_forward_start` results are checked: the real 16-token PREFILL is NONE and uses CUDA_EVENT for the step and FFN operators; the dummy forward is FULL and uses KERNEL_ONLY for its step and FFN operators. Its inclusive attention root independently remains CUDA_EVENT. The real NONE attention root remains KERNEL_ONLY. No graph-mode reader or predictor behavior was replaced.

## Validation

PASS: all three requested cases, 3 passed / 0 failed / 0 errors / 0 skipped, 52.59 seconds.

Cases:

- `test_normal_public_constructor_and_dense_ffn_stage[first]`
- `test_normal_public_constructor_and_dense_ffn_stage[last]`
- `test_normal_public_constructor_and_dense_ffn_stage[dummy_first]`

The parent reported the original negative evidence: the affected-candidate run had 10 failures and 179 passes, comprising 7 deferred failures and these 3 missing-kernel-input fixture failures. That retained parent log was not changed or rerun here. This follow-up only validates the three requested corrected cases; it does not claim a rerun of the parent suite.

## Exact environment and command

CWD: `/data/ycfeng/Frontier/.worktrees/step5-preview`

Python: `3.10.6 (main, Nov 14 2022, 16:10:14) [GCC 11.3.0]`

Limits: `ulimit -v 31457280`; outer `timeout 240s`; subprocess timeout 210 seconds.

Environment:

```text
PYTHONDONTWRITEBYTECODE=1
PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview:/data/ycfeng/Frontier/.worktrees/step5-preview/tests/unit
TMPDIR=/data/ycfeng/tmp
FRONTIER_TMP_ROOT=/data/ycfeng/tmp
OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1
```

Command:

```sh
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m pytest tests/unit/test_step5_measured_public_predictor.py::test_normal_public_constructor_and_dense_ffn_stage -q -p no:cacheprovider -p no:logging --basetemp /data/ycfeng/tmp/d31_pytest/public_family_fixed --tb=short --junitxml /data/ycfeng/tmp/d31_pytest/public_family_fixed.xml
```

Start: 2026-10-29T14:02:49.775234+00:00
End: 2026-10-29T14:03:42.905418+00:00
Exit code: 0

Evidence:

- Full command/result log: `/data/ycfeng/tmp/d31_pytest/public_family_fixed.log`
- Command metadata: `/data/ycfeng/tmp/d31_pytest/public_family_fixed_command.json`
- Result metadata: `/data/ycfeng/tmp/d31_pytest/public_family_fixed_result.json`
- JUnit results: `/data/ycfeng/tmp/d31_pytest/public_family_fixed.xml`
- Requested basetemp: `/data/ycfeng/tmp/d31_pytest/public_family_fixed`
- Reviewable test-only patch: `/data/ycfeng/tmp/d31_item4_20261029/family_fix/public_family_fixed.patch`

## Limits

These are labelled CPU fixtures and public-constructor regressions, not native timing evidence. No core edits, deferred-test edits, Git operations, GPU operations, or broader test runs were performed. Lead retains DES/fidelity/E2E ownership.
