# D31 Item 2b L2 producer verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Record L2 source/CPU verification, clean fidelity, ordinary review and pending H200 timing admission. |

## Result and scope

The producer code reuses one device-local byte buffer sized to twice the actual
L2 capacity. Linear observations evict inside the existing internal repeat loop.
MoE observations evict after tracer entry/prime and before the hot prefix or
CUDA start event. Physical-cell traces contain 20 real observations. Existing
outer embedding/residual setup and MTP invocation counts are preserved.

This is a source/CPU deliverable. No H200 profile was collected by this step,
no existing profiling table was changed, and no new timing row was admitted.
Real timing/count scope, CV <=5%, and subsequent calibration remain pending.
The completed E duplicate-shuffle correction was reused without rerunning its
checks or DES diagnostic. The original G w02 continues from its frozen source.

## Source and environment

- Development base: `3f34d6c01b573046b4f5c6ee9a40480faba96f21`.
- Clean candidate: `c08f1d48cedee3083895449a4e7f8cf8bf27df84`, worktree
  `/data/ycfeng/Frontier/.worktrees/step5-d31-l2-candidate-20261030`.
- CPU tests: `/data/ycfeng/envs/oneshot-opd-py312/bin/python` (Python 3.12.13, Torch 2.13.0, pytest 9.1.1, NumPy 2.3.5).
  The runtime/fidelity Python 3.10 environments lack Torch. The test-only
  `run_pytest.py` binds the repository's namespace `tests` package because an
  installed regular package of that name otherwise shadows it.
- Fidelity: `/data/ycfeng/envs/frontier-py310/bin/python` (Python 3.10.6, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2).
- Scratch: `/data/ycfeng/tmp/d31_item2b_l2_20261030`.
- Test evidence: `evidence/d31_item2b_l2_20261030/`.
- Heavy commands use `ulimit -v 31457280`, `timeout`,
  `TMPDIR=/data/ycfeng/tmp`, and OMP/OpenBLAS/MKL thread counts of one.

## CPU observations

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| Device buffer reuse, collector order, hot-prefix order | Reuse per device; eviction outside operator timing and before prefix | 5 passed, `scope02.log` | PASS |
| Affected producer/timer regression | Existing behavior and repeated physical-cell observations | 62 passed; one exact-zero fixture assertion failed, `regression03.log` | Initial fixture failure |
| Corrected physical-cell replay assertions | 20 actual samples; original timer restored on success and failure | 6 passed, `physical04.log` | PASS |
| Ordinary implementation review | No outstanding Standards or Spec findings | 0 / 0, `review_2026-10-30_item2b_l2.md` | PASS |

There are 68 distinct passing checks after the targeted correction. The six
physical-cell checks overlap the regression selection; totals are not added
as if they were distinct. Twenty identical 0.3 ms fixture values produced a
population standard deviation of `5.551115123125783e-17`. Only the test assertion
changed to `pytest.approx(0, abs=1e-15)`; timing code and observations did not.
`regression01.log` preserves the initial namespace collection error. No product
failure remains from either issue. Torch deprecation warnings remain recorded.

Reproducible focused commands (the first invocation is reconstructed from its retained scope/log; the targeted rerun is retained):

```bash
timeout 180s /data/ycfeng/envs/oneshot-opd-py312/bin/python -B \
  /data/ycfeng/tmp/d31_item2b_l2_20261030/run_pytest.py \
  tests/unit/test_profiling_l2_eviction.py -q \
  --basetemp /data/ycfeng/tmp/d31_pytest/item2b_l2_02 \
  -p no:cacheprovider -p no:logging

timeout 180s /data/ycfeng/envs/oneshot-opd-py312/bin/python -B \
  /data/ycfeng/tmp/d31_item2b_l2_20261030/run_pytest.py \
  tests/unit/test_step5_moe_profiling.py::test_real_device_timer_annotations_parser_replay_and_event_preservation \
  -q --basetemp /data/ycfeng/tmp/d31_pytest/item2b_l2_04 \
  -p no:cacheprovider -p no:logging
```

The full argument list of the 63-check regression invocation was not retained
in its output log across handoff. Its result and the failing node are retained;
this report does not infer or recreate that argument list. Already passing
checks were not repeated solely to reconstruct command history.

## Clean fidelity

The baseline is the completed E Candidate02 (`34a370eb62a05b108a8078a46ce6851568799033`),
label `candidate02`. It was not rerun. The L2 candidate changes only the five
profiling source files from the verified E implementation. The execution command:

```bash
timeout 1200s /data/ycfeng/envs/frontier-py310/bin/python -B \
  tests/e2e/refactor_fidelity/run_matrix.py run \
  --repo-root /data/ycfeng/Frontier/.worktrees/step5-d31-l2-candidate-20261030 \
  --label l2_candidate \
  --output-root /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030 \
  --python-bin /data/ycfeng/envs/frontier-py310/bin/python --clean-cache
```

Comparison writes into a fresh directory and passes the absolute existing label
paths. This preserves both the original run roots used by path normalization
and the earlier E comparison JSON. `PYTHONPATH=$PWD` is required by the CLI:

```bash
timeout 120s /data/ycfeng/envs/frontier-py310/bin/python -B \
  tests/e2e/refactor_fidelity/run_matrix.py compare \
  --output-root /data/ycfeng/tmp/d31_item2b_l2_20261030/fidelity_compare03 \
  --baseline-label /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/candidate02 \
  --candidate-label /data/ycfeng/tmp/d31_item2b_e_fidelity_20261030/l2_candidate
```

Fidelity result: **PASS, 77/77 identical, comparator exit 0**. Both clean-cache
inventories agree; no provenance, definition or evidence findings. The first compare invocation
failed import because PYTHONPATH was omitted. The second used symlink label
roots, which the comparator does not resolve before normalizing config paths:
all 77 reported differences were path substitutions. `compare.log` and
`compare02.log` retain these invocation errors. The final invocation passes
the original absolute label paths, without modifying the harness or results.

## Verification limits and next work

Ordinary gating/shuffle/loop RECORD_FUNCTION paths preserve their previous
single observation. Their single-sample zero standard deviation cannot
establish D31.5 stability. Generic fused event collection still removes the
sample count and has no measured kernel count; this change invents neither.
Repeated physical-cell traces retain actual sample counts and pair their
scope counts with event durations as before.

Continue the reviewed A3/D producer/identity and covered-inference work, then
collect new H200 operator rows and held-out queries before changing routing
or rerunning G/E. D31.10 excludes whole-step timing tables from prediction.
