# Test report: Item 5 collective experiment preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Record failed native-probe startup after control timing; CPU reproduction and all original control rows retained. |
| 2026-10-29 | Record source/topology/shell verification and successful sequence dry-run. |
| 2026-10-29 | Verify profiler observation fields and record environment limits before the GPU experiment. |

## Change and expected result

Retain per-rank kernel and graph-launch start/end times from the existing untimed profiler
pass. New evidence faults must remain nonblocking. Into-output calls retain their actual
native branch even without a full profile manifest. Timed replay, simulator pricing and
existing kernel fields remain unchanged. Experiment design review: Hypatia, Proceed; implementation review: No findings.

## Environment and commands

Main worktree, baseline `00ac4064`; `PYTHONPATH=$PWD`, `PYTHONDONTWRITEBYTECODE=1`,
`TMPDIR=/data/ycfeng/tmp`, `ulimit -v 31457280`; commands use `timeout 60s`.
Main interpreter: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, 3.10.6.

```bash
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m pytest tests/unit/test_collective_benchmark_helpers.py tests/unit/test_vllm_forward_collectives.py --basetemp /data/ycfeng/tmp/d31_pytest/item5_collective_focused01 -p no:cacheprovider -p no:logging -q
```

Expected: the existing capture is reused; no timing method is called in the profiler pass;
inactive ranks gather empty evidence; absent time-range fields are retained as an auxiliary
error; selected into-output API observes its branch without changing timed replay.
Actual: **221 passed in 0.81 s**. PASS.

An initial broader command included `tests/unit/test_collectives_increment11.py`: 225 passed,
two failed because the runtime environment has no Torch. The same extra tests cannot run in
`frontier-py310` (also no Torch). The existing `distillm-py310` has Torch but lacks pandas,
so that file fails collection there. No dependency was installed or environment modified.
These unrelated existing dtype/byte-accounting checks are unavailable in the selected local
environments; they do not establish a regression in the changed profiler code.

A direct FunctionEvent API check using `/data/ycfeng/envs/distillm-py310/bin/python`
(Python 3.10.20, Torch 2.1.2+cu121) constructed a CUDA event with `start_us=15.0`,
`end_us=22.0` and observed exactly those `time_range` fields. PASS for this local API only;
the pinned image's Torch 2.13 native API is verified by the forthcoming run, with auxiliary
failure isolation. Logs: `/data/ycfeng/tmp/d31_item5_20261029/pytest_collective_{timeline01,timeline02,torch01,focused01}.log`.

## Limits and next step

No simulation module or prediction input changed; no G/E rerun yet. The simulator fidelity
matrix is not repeated for this profiler-only observation change; previous 77/77 remains the
latest simulator evidence. Prepare fresh four-job stages in a clean checkout, verify sources
and dry-run the same-allocation command, then submit through Pi. Native timing, CV and the
burst hypothesis are unverified.

## Frozen sequence verification — 11:32 UTC

Clean checkout `/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9`, commit
`dde68f925577fed3755217c6b96cd5177f34ea5a`, Python 3.10.6. The inline verification used
`timeout 60s` and `ulimit -v 31457280`, invoked existing `worker.verify_sources(job)` and
`worker.validate_topology(job)` for each of the four configs, and `bash -n` on
`run_sequence.sh`, `submit_with_env.sh`, and `tests/integration/step5_comm/run_on_worker.sh`.
All 208 source bindings per job and all shell checks pass. The selected-API configs are equal
except `calls_per_repeat` and `output_dir`. All cloud targets are under the personal root;
4×8 H200, `step_main`, `preemptible=false`, expected 30/36/36/36 rows.

Exact dry-run command (PASS, exit 0; no client constructed or submission marker written):

```bash
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective01/submit_sequence.py --dry-run
```

Receipt: `evidence/d31_item5_collective_20261029/verify_sequence.json`; complete command and
resource output: `dry_run.json` beside it. Pi submission assignment is
`/data/ycfeng/tmp/ds4_runs/prompts/d31-dp4-collective-submit-1029a.md`. Native results remain pending.

## Actual first allocation and failure — 11:46 UTC

Pi `d31-dp4-collective-submit-1029a` submitted exactly one job,
`exp-1029-193456-740626`. All four nodes passed ten image source bindings and local source
integrity. The four nodes had eight H200 GPUs each, driver 570.124.06, with the authorized
non-preemptible `step_main` identity and local NFS source. All collective subprocesses
returned 0. The subsequent native-layer probe failed on all 32 ranks at CLI parsing:

```text
Bound position probe requires explicit input file/IDs, not a legacy token vector
```

Observed counts: measurements **30/0/0/0**, kernel records **10/0/0/0**, against expected
30/36/36/36 and 10/12/12/12. Before5/single1/after5 output directories do not exist. The
platform finished Failed at 11:46:54 UTC; the launcher exited afterward and its 11:46:55
Job Stop is cleanup. Container exit codes were inaccessible (HTTP403), while torchrun
recorded rank exits 2 and worker native-probe exits 1. Exact-job RCA returned no live or
historical Events, no DeepScan flow and no initiating manual-stop evidence; those limited
negative observations do not establish absence of all external causes. The parser error
and matching generated arguments directly establish this workload failure.

CPU reproduction (Python 3.10.6, timeout 60s, `ulimit -v 31457280`): generated
`worker.probe_command` from the submitted control5 job and passed its exact probe arguments
to `step5_dispatch_probe.parse_args`, with the recorded position strategy and no profile
manifest. Expected exit 0; actual exit **2**, same message. FAIL reproduced without GPU
or native imports. Exact command/arguments/stderr: `evidence/d31_item5_collective_20261029/probe_parser_repro.json`.

The original control's 30 rows are positive and finite; all ten independent kernel timeline
records are present without observation errors. Of 27 device rows, **2** have a queue-hold
failure. Across all 30 rows, including 3 host/Gloo rows, **24** fail 5% CV under max-rank,
and **7** fail under group-minimum. No row is admitted. The analysis initially assumed every
row had a device queue array; the three host rows correctly use null. It now reports the
host timing domain and a non-applicable queue check, keeping every row. It completed on
all 30 real rows after that correction. Raw selected files remain at
`/data/ycfeng/tmp/ds4_runs/d31-dp4-collective-submit-1029a/scratch/artifacts/control5/`;
analysis: `evidence/d31_item5_collective_20261029/failed_control_analysis.json`.

The completed control alone cannot test burst length. Recovery design is in the final
section of `design_2026-10-29_item5_collective.md`; no new allocation or price is yet accepted.
Original cloud logs remain under
`/mnt/codesign-exp/ycfeng/frontier/step5_comm/d31_h200_dp4_burst_control5_20261029a/`.
Creation-to-finish time includes queuing and is not reported as measured GPU utilization.

## Recovery review and retained-evidence verification

Banach reviewed the final recovery design: **Proceed**, with explicit installed-image identity,
outer timeout/native exit propagation, and 16 node-exit requirements. Full review:
`review_2026-10-29_item5_collective_recovery.md`. The kernel-count review is separately archived
in `review_2026-10-29_item5_kernel_counts.md`; it does not admit new latency inputs.

Local `python3` JSON assertions checked the retained `pi_failure_facts.json`,
`probe_parser_repro.json` and `failed_control_analysis.json`: expected/actual measurement counts
30/0/0/0, kernel records 10/0/0/0, parser exit 2, all 30 rows finite/positive, 2 failed device
queue checks and 3 host-only queue-null rows, 24 max-rank CV failures and 7 group-minimum CV
failures. **PASS** against the explicitly recorded expectations. `git diff --check`: **PASS**.
This check rereads local artifacts only; it does not repeat a completed run or establish runtime
acceptance. Pi `d31-dp4-collective-recovery-1029b` is preparing the new stage and actual CPU
command/coordination checks. New GPU execution, new prices and G/E reruns are **NOT RUN**.
