# Test report: Item 5 queue-matched b16 BF16 dispatch diagnostic

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Record design acceptance and CPU preparation; GPU execution pending. |

## Scope and acceptance

Selected tuple: TP8/DP4/EP32, graph_decode_b16,
moe_dispatch_all_gatherv_bf16. D31.10 prohibits whole-step prediction tables.
This check produces diagnostic observations only; it admits no price and changes
no simulator input. Original native timeline and stage04 measurements are reused.

Expected fresh run: one non-preemptible step_main allocation of 32 H200 GPUs;
three numeric phases before5/single1/after5, each three passes of 30 repeats,
all before profiler initialization; nine numeric records. Nine diagnostic records
hold 32 rank observations and three samples each. Raw queue failures and observer
errors remain explicit. Same prepared graph and recorded per-group sleep budget
must reach unmodified gpu_repeat in every diagnostic call.

## CPU preparation

Runtime Python: /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
(Python 3.10.6); PYTHONPATH points to this repository, PYTHONDONTWRITEBYTECODE=1;
TMPDIR=/data/ycfeng/tmp. Bare python is absent; python3 is available.

A direct call to existing scenarios_from_grid/forward_collectives with the
selected scenario and native_call_names returns exactly one CollectiveCall:
all_gatherv/dp, columns (4096,8,8), dtypes (bfloat16,float32,int32), 16 rows on all
32 ranks, captured=True. PASS: native three-tensor payload is retained.

The preparation script is
/data/ycfeng/tmp/d31_item5_queue_20261029/prepare_queued.py.
Python compile(source, path, "exec") passes; actual fresh-stage execution,
source verification, worker CLI and inert dry-run remain pending.

## Review and limits

Godel's no-price and design reviews are archived in
review_2026-10-29_item5_collective_scope.md. Design Proceed; implementation review
pending. Report event total, kernel busy, kernel envelope, internal gaps and
combined outer residual separately. Head/tail cannot be inferred from CPU graph
launch. No calibrated inter-rank GPU clock exists. GPU behavior is not established
by these CPU checks. G/E accuracy and prior 77/77 fidelity remain unchanged.

## Direct analysis checks

Command (repository root, Python 3.10.6, PYTHONDONTWRITEBYTECODE=1):

```bash
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_item5_queue_20261029/check_analysis.py
```

PASS, five direct checks: busy/envelope/internal/outer decomposition; negative
closure retained; wrong kernel count retained; skipped sample retained; raw max-rank
and max-over-groups/min-within-group statistics. The explicit five-kernel example
has total 60 us, busy 50 us, envelope 54 us, internal gaps 4 us and combined outer
residual 6 us. A total of 53 us retains residual -1 us and marks the observation
unverified. Queue=False is never filtered. These are synthetic checks, not GPU
observations. Receipt: /data/ycfeng/tmp/d31_item5_queue_20261029/analysis_checks.json.

## Integrated CPU validation

Primary command, repository root:

```bash
ulimit -v 31457280
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/tests/unit
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m pytest tests/unit/test_step5_queued_replay_diagnostic.py tests/unit/test_collective_benchmark_helpers.py tests/unit/test_vllm_forward_collectives.py --basetemp /data/ycfeng/tmp/d31_pytest/queued_diag_lead -p no:cacheprovider -p no:logging -q
```

Expected: all selected new and reused collective tests pass. Actual: **246 passed
in 5.37s**, exit 0. Worker-only new test count: 25 passed in 4.31s. Tests exercise
actual CLI with a shadow tests package, graph/count and queue-budget reuse,
9+9 output rows, peer observer initialization failures, soft errors, and propagation
of a native gpu_repeat failure. Evidence: `evidence/d31_item5_queue01/pytest.log`.
No simulator source or predictor input changed, so prior 77/77 fidelity is retained.

## Review correction

Godel approved the producer and identified one P2 in the analyzer: partial event
fields could raise KeyError. Parent corrected the attribution step to mark a sample
unverified when any retained event lacks usable time fields, without discarding
raw events. The same direct-check command now passes six checks, including missing
end, null scope time and empty event rows. Evidence versions r1 preserve this
verification separately; earlier five-check evidence remains. Parent closes P2.
No numerical/simulator change resulted. All source is ready for a fresh clean stage.

## Fresh stage acceptance and Pi dispatch

Committed source: 8134b796. Clean detached worktree:
/data/ycfeng/Frontier/.worktrees/step5-d31-queue-8134b79.
Fresh stage: task_memory/step5_comm/d31_item5_queue01.
Preparation and verification commands:

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_item5_queue_20261029/prepare_queued.py /data/ycfeng/Frontier/.worktrees/step5-d31-queue-8134b79
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_item5_queue_20261029/verify_stage.py
```

PASS: eight checks, 210 prepared source files and
12 frozen stage files. Actual worker command selects the
new diagnostic script with 4 nodes and 8 local ranks; no native-layer probe executes.
The actual worker CLI and diagnostic --list-cases succeed with a shadow tests
package. Inert dry-run uses 32 non-preemptible H200, step_main, pinned routing
image and current-machine source mount. No CUDA/platform operations occurred in
these CPU commands.

Pi dispatch: d31-dp4-queue-submit-1029f, session
12c8ad9c-f8ff-4b70-951c-6eaff8cd3c29, supervisor PID3967407. Assignment authorizes
one new allocation and terminal observation/download only. Platform submission
and runtime results are pending; this dispatch is not a job-success claim.
Exact prompt: /data/ycfeng/tmp/ds4_runs/prompts/d31-dp4-queue-submit-1029f.md.
Cloud output: /mnt/codesign-exp/ycfeng/frontier/step5_comm/d31_h200_dp4_queue_b16_20261029a.
