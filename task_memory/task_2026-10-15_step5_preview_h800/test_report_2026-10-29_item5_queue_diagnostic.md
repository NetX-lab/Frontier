# Test report: Item 5 queue-matched b16 BF16 dispatch diagnostic

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Complete the single allocation, correct the observed sleep-kernel selector, and reject new price admission. |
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

## Completed queue diagnostic and disposition

Pi g (`d31-dp4-queue-submit-1029g`, session
5752421f-b43e-4cd0-8170-28a8d5be4c76) submitted the sole job
`exp-1029-211126-168000` at 13:11:26 UTC. It finished **Succeeded at
2026-10-29 13:14:04 UTC**, all four replicas Succeeded. Creator i-fengyicheng,
32 H200, non-preemptible step_main, pinned image and clean source 8134b796 match.
Each worker reports Python 3.12.3, Torch 2.13.0+cu130, vLLM
0.1.dev22912+g8224bb82f, NCCL 2.29.7 and driver 570.124.06. All four source/image
checks and collective exit codes pass. Pi exited 0 and settled without abort.
The GPU launcher logged FINAL_STATUS succeeded and exited; its separate numeric
exit code was not captured. An initial direct exec hit Permission denied on the
0644 shell wrapper before any submission; invoking the same script with bash
created the only submission marker and job. No GPU retry occurred.

Expected versus actual: **9/9 numeric rows**, **9/9 diagnostic rows**, **864/864
profiler samples**, **4/4 zero node exits**. All 8,640 numeric rank samples are
present, with **zero numeric queue failures**. Profiler samples retain **six
queue failures** (2 before5, 0 single1, 4 after5), zero skips and zero producer
observer errors. The original transport parser remains UNVERIFIED; Pi's bounded
raw-log read reports NET/Stepfun-IB/GDRDMA on rails 0–7 and no Socket data channels.
The parser is unchanged.

Local raw artifacts:
`/data/ycfeng/tmp/d31_item5_queue_20261029/scratch/artifacts/`.
Cloud root:
`/mnt/codesign-exp/ycfeng/frontier/step5_comm/d31_h200_dp4_queue_b16_20261029a`.
The 165,665,647-byte queued_diagnostics.jsonl and 288 Chrome traces remain outside
Git; selected measurements, decomposed samples, compact runtime/terminal receipts
and the analysis are retained in `evidence/d31_item5_queue_results01/`.

### Analysis verification

The initial analyzer found the expected NCCL kernels in all 864 samples, but
marked every sleep landmark missing. Inspection of the actual preceding device
events shows `at::cuda::(anonymous namespace)::spin_kernel(long)`, consistent with
the queued torch.cuda._sleep call in gpu_repeat. Its exact name is now recognized.
This changes only the diagnostic landmark selector; timings and simulator inputs
are unchanged. All 864 samples now have one preceding landmark and zero attribution
errors. The six failed queue checks remain explicit.

Commands from the repository root, Python 3.10.6, TMPDIR=/data/ycfeng/tmp,
PYTHONDONTWRITEBYTECODE=1 and ulimit -v 31457280:

```bash
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_item5_queue_20261029/check_analysis.py
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python tests/integration/step5_comm/analyze_queued_replay.py --directory /data/ycfeng/tmp/d31_item5_queue_20261029/scratch/artifacts/collectives --output /data/ycfeng/tmp/d31_item5_queue_20261029/analysis02
```

PASS: six synthetic arithmetic/failure-retention checks. PASS: actual analysis
exits 0 and retains all samples. Direct JSON comparison of analysis01 and analysis02
asserts identical numeric rows and every pre-existing duration field, exactly one
landmark per sample, zero attribution errors, and all six queue failures retained.
The separate runtime/count assertions pass and are recorded in
`evidence/d31_item5_queue_results01/lead_verification.json`. The analysis command's
stdout is `analysis02_stdout.json` under the scratch root. No simulator or price
changed, so the prior 77/77 fidelity result is retained without repeating that run.

### Numeric outcome and causal limit

All values below are microseconds per native call. Statistics use the same 30
repeats per pass, retaining every rank. Group-min means max over the eight groups
of min over each group's four ranks; it remains a diagnostic statistic.

| Phase | Max-rank pass medians | Group-min pass medians | Max-rank CV failures | Group-min CV failures |
| --- | --- | --- | --- | --- |
| before5 | 146.346 / 143.251 / 143.616 | 141.904 / 139.194 / 139.610 | 1/3 | 0/3 |
| single1 | 207.888 / 206.896 / 207.280 | 190.640 / 180.880 / 182.880 | 2/3 | 3/3 |
| after5 | 142.752 / 147.658 / 143.571 | 138.880 / 141.741 / 139.603 | 1/3 | 0/3 |

The unprofiled increment reproduces on this allocation under both statistics;
before/after five-call numeric baselines are close. This establishes a repeat-count
effect on event timing, not intrinsic collective cost or an admissible new table.

For descriptive pooling of all profiled rank samples, mean event time decomposes
as follows. Means close arithmetically; medians of separate components are not summed.

| Phase | Event per call | Kernel busy per call | Internal gaps per call | Combined outer residual per call | Combined outer residual per replay |
| --- | --- | --- | --- | --- | --- |
| before5 | 154.854 | 139.516 | 1.678 | 13.660 | 68.298 |
| single1 | 262.741 | 194.621 | 0 | 68.119 | 68.119 |
| after5 | 195.276 | 179.774 | 1.682 | 13.821 | 69.103 |

The profiled outer residual is approximately constant **per replay**; its per-call
amortization changes with the call count. This is an observation of the profiled
path only. It does not locate exact GPU graph head/tail and cannot be copied into
an operator price. The sleep-to-first-kernel landmark includes event overhead.

Same-statistic comparison also shows strong diagnostic drift: profiled group-min
pass medians are 148.627/149.267/158.886 (before5),
231.328/235.936/282.976 (single1), and 228.365/185.798/182.835 (after5).
These differ materially from their unprofiled counterparts; the after5 profiler
baseline no longer agrees with before5. The experiment cannot separate profiler
perturbation from later-phase drift, so its kernel/outer split cannot explain the
unprofiled increment quantitatively. Kernel busy time may still contain peer-entry
or proxy waits. No inter-rank profiler timestamp subtraction is used.

**Disposition: no price admitted.** Single1 fails the applicable variability checks
in most passes, and the instrumented timing does not establish an unprofiled
operator cause. Per the predeclared stop condition, this diagnostic branch ends
without another campaign. Item 5's device-body residual and correction/G rerun
remain unresolved; current G w01_q2 still fails 6/14 at 10%, E is exploratory.
Continue the next requested Item 4 step 4 with retained evidence, then remaining
Item 2b; any shared operator correction must be applied only once.

Archive formatting follow-up: git diff --check flagged the generated CSV CRLF endings.
The archived file and analyzer writer now use LF; csv.DictReader equality verifies all
864 sample rows are unchanged. The subsequent diff check passes. No timing reanalysis
or GPU run is needed for this output-format correction.
