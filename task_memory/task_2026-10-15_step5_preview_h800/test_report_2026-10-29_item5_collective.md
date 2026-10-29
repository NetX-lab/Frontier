# Test report: Item 5 collective experiment preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Accept exact-file import recovery04 after 39 CPU checks and independent actual-entry verification. |
| 2026-10-29 | Record stage03 exact startup import failure, zero measurements, RCA and exited launcher. |
| 2026-10-29 | Verify fresh collective03 with production output layout, 16 exits and actual shell sequencing. |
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

## Collective03 recovery preparation and verification

The lead rejected `d31_item5_collective02` before submission. Its CPU fixture placed node zero
at the common output root even though `worker.prepare_output` places every node, including node
zero, under `node_<rank>` for this four-node job. A fixture-driven source change then moved the
common job/result/transport artifacts under node zero and constructed incorrect nested log paths.
Earlier check-script errors also omitted the repo import path/master address and sorted the
16 expected exits incorrectly. Pi was stopped at this CPU checkpoint (`exit 130`); no GPU was
submitted. The prior stage remains intact and is not admitted by its last synthetic PASS result.

The lead made a small direct correction to avoid another execution handoff: restore the existing
common-root ownership, clone the prepared job with a scratch-only output path in the CPU test,
and call the real `worker.prepare_output` on all four threads. The new check explicitly verifies
node-zero placement and common result ownership. A recording Bash environment executes the actual
`run_sequence.sh`: successful commands reach all four phases despite image-evidence failure;
a simulated before5 exit 7 reaches only control5/before5 and returns 7. Actual collective native
failures are separately injected into real `worker.run_phase` across four node threads.

New stage (the sole next submission candidate):
`/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective03`.
Source remains clean `dde68f925577fed3755217c6b96cd5177f34ea5a`. Four outputs end
`_20261029c`. Scope, 4×8 non-preemptible H200/step_main, image, benchmark grid, calls/repeats,
NCCL environment and 1800 s outer timeout retain the reviewed design. New task code is 117 lines
plus its shell wrapper and existing preparation/submission mechanism; no shared source changed.

Exact preparation/check commands (main-worktree cwd; Python 3.10.6; no conda activation):

```bash
ulimit -v 31457280
timeout 60s env PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_item5_collective_recovery03/prepare_recovery.py /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9
timeout 60s env PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_item5_collective_recovery03/check_recovery.py > /data/ycfeng/tmp/d31_item5_collective_recovery03/check.log 2>&1
```

Expected and actual: **38/38 PASS**, exit 0. Included: four actual benchmark `--list-cases`
commands, expected measurement rows 30/36/36/36 and kernel rows 10/12/12/12; each job's source
and topology; identical selected configs except calls/output; driver 570/580 recipes with
inherited NCCL variables; 16 successful collective exits in the real node-directory layout;
node failure propagation; both actual-shell cases; source/runtime/transport/image auxiliary
faults nonblocking; dry-run with StepMind imports blocked; no stage runtime/submission/cache
markers. Full per-check commands and results: `evidence/d31_item5_collective_recovery03/check_recovery_report_20261029c.json`.
The check invokes the exact `submit_sequence.py --dry-run` and compares its JSON with the
prepared plan. All 24 frozen files are archived alongside it under `stage/`.

Lead source review: common versus per-node ownership, subprocess scope, output confinement,
image receipts, driver ordering, native exits and outer timeout match the accepted design.
No remaining source finding in the next submission candidate. These are CPU checks; actual
GPU identity, kernel timelines, CV and all four business outcomes still need the one new run.
No predictor input changed, no G/E rerun; the prior 77/77 fidelity evidence remains current for
unchanged simulator code and was not rerun for task-only launcher changes.

## Stage03 runtime import failure and exact-job RCA

The 38 CPU checks did not cover the real command in an environment with a regular package
named `tests`. Job `exp-1029-201214-534695` was created at 12:12:14 UTC and Failed at
12:12:36 UTC (20:12:36 HKT), on 4×8 non-preemptible H200/step_main. Two replicas logged:

```text
collective_worker.py:19: from tests.integration.step5_comm import worker
ModuleNotFoundError: No module named 'tests.integration'
ExitCode= 1
```

This occurred before output preparation or any benchmark. Expected measurements
30/36/36/36; actual **0/0/0/0**. Expected kernel rows 10/12/12/12; actual **0/0/0/0**.
Expected node exits 16; actual **0**. FAIL. Pi verified all four cloud output paths absent
through the personal read-only mapping. Only two of four installed-source receipts were
written; both pass. Launcher PID 3005138 has exited. Its 12:12:38.590 UTC Stop log follows
the platform failure and is cleanup. The two remaining replicas were closed by the failure
policy. No resubmission or explicit stop was issued in recovery.

Exact-job RCA queried object/owner bindings, replica logs, live/historical events,
all-operation audits and existing DeepScan records. The decisive evidence is the two
matching import tracebacks before `Some critical tasks failed.`. Pod container-state reads
were forbidden (HTTP403); retain the explicit worker ExitCode 1 separately. The returned
coverage contains no positive OOM, preemption or eviction evidence, which does not prove
those events absent from every system log. The exact regular `tests` package origin in the
image remains UNKNOWN. Pi's synthetic regular-package probe reproduces the import failure;
it establishes the namespace mechanism, not the package's installed identity.

Evidence: `evidence/d31_item5_collective_recovery03/pi_{terminal_status,preflight,failure_facts,replica_logs_first,replica_logs_final}.json`.
Raw RCA remains `/data/ycfeng/tmp/ds4_runs/d31-dp4-collective-submit-1029c/scratch/rca_evidence/`.
The lead's local JSON assertions verify the exact job/Failed state, exited launcher, zero
measurements/exits and both error-bearing replicas: **PASS**. Pi exit 0 means its task
settled, not a successful measurement. Its accidental local log copy at
`/data/ycfeng/steptron/replica_logs_final.json` is left untouched and unstaged; deletion is
outside this repair. The duplicate is already retained in scratch.

Chosen bounded repair: the new task-local stage loads the existing source-bound worker by
accurate file path. CPU verification must run the actual old/new `--help` subprocess with a
regular shadow `tests` package, verify the loaded worker path and its `transport` dependency,
and rerun the existing accepted checks/dry-run. The failed stage is immutable. This changes
neither shared worker behavior nor dependencies. GPU resubmission waits for the verified new
stage04, using fresh output names. G/E and profiling prices remain unchanged.

## Stage04 exact-import correction and CPU acceptance

The only runtime code change loads `tests/integration/step5_comm/worker.py` through
`importlib.util.spec_from_file_location`, with its exact path derived from the existing stage
layout. Its functions, dependencies, output ownership, command construction and failure
handling are unchanged. The shell wrapper is byte-identical. New stage `d31_item5_collective04`
and cloud suffix `_20261029d` preserve every failed/prior stage. Source remains clean
`dde68f925577fed3755217c6b96cd5177f34ea5a`. No new packages or image change.

Exact CPU commands, executed from the clean repo with Python 3.10.6,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/data/ycfeng/tmp`, `PYTHONPATH=$PWD` and
`ulimit -v 31457280`:

```bash
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_item5_collective_recovery04/reproduce_stage03_import.py
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_item5_collective_recovery04/prepare_recovery.py /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_item5_collective_recovery04/check_recovery.py
```

Expected and actual old-launcher failure: both the runtime interpreter and `/usr/bin/python3`
return **1** on the real stage03 `--help` command with `ModuleNotFoundError` for
`tests.integration`, when a scratch regular `tests` package follows the repo in PYTHONPATH.
The resolved package origin is the scratch package. PASS for reproducing the failure.

New stage04: **39/39 PASS**. The original 38 checks are retained. The added entry check runs
both interpreters with and without that regular package, verifies actual `--help`, loads the
unmodified worker from its exact source path and invokes its actual `local_module("transport")`.
No Torch import or cloud access occurs in these checks. Existing real output/16-exit coordination,
error propagation, shell sequencing and advisory checks pass. Dry-run reports 4×8 H200,
step_main, non-preemptible, 30/36/36/36 measurement rows and 16 exits; it imports no StepMind
client and writes no submission marker. The checker was rerun once to include explicit old-stage
CLI assertions in its combined receipt; the stage source did not change between these runs.

Lead independently inspected the exact import-only source diff, verified both old/new frozen
file lists, ran the new real `--help` command under the shadow package, and ran the exact
`submit_sequence.py --dry-run`: **PASS**. The comparison/readback and command outputs are in
`evidence/d31_item5_collective_recovery04/lead_verify.json`. Stage04's 24 frozen files plus its
index, reproduction and check scripts, and detailed check receipts are archived beside it.
Pi CPU session: `d31-dp4-collective-import-1029d`, session
`1dbc6a22-4750-428f-8a92-491184f345e5`.

The tested change fixes the observed startup failure. Runtime GPU identity, all four measurements
and price admission remain unverified until the new allocation. No simulator change, no G/E
rerun, and no repeat of the previously passing 77/77 default simulator matrix.
