# Test report: Item 4 clean G/E w02 wave reruns

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Record original w02 processes still active at 23:34 HKT; retain the existing waiter and unchanged acceptance dependency. |
| 2026-10-29 | Retain startup configuration checks and exact w01 acceptance reference values. |
| 2026-10-29 | Record clean source, exact launch commands and pending G/E acceptance. |

## Scope and expected result

Run the frozen full workload with the reviewed PREFILL family correction in
`c6526b391c0d9911858570efebf12af2cdb12a37`. Keep queue=2, merged04 operator tables,
measured collectives and existing options05 host-wave profiles. No whole-step
measurement is used as a price (D31.10). Only the full formal request results
may decide the comparison; the prior 32.232165 ms dummy diagnostic cannot.

Acceptance: G TTFT absolute relative error improves over w01_q2 (-8.0% mean),
and every E comparison row stays within 5.4%. Report all 14 rows at 30% and 10%;
E remains exploratory because DP2 host-probe acceptance is deferred.
The exact G reference error is -0.07988164158741655 (1085.6276318205762 ms
versus 1179.878242722528 ms); improvement means a smaller absolute relative
error. E's retained maximum is 0.05359891368782368 at TTFT p95; the stated
continuation acceptance band remains 0.054 on all 14 rows.

## Exact commands and environment

Clean source worktree: `/data/ycfeng/Frontier/.worktrees/step5-d31-family-c6526b3`.
Empty Git status and the full commit above were checked immediately before launch.
CPU only; no GPU allocation. Both commands started at 2026-10-29T14:11:20Z.

```bash
bash /data/ycfeng/tmp/d31_e06_run/run_w02.sh /data/ycfeng/Frontier/.worktrees/step5-d31-family-c6526b3 h200_64 wave
bash /data/ycfeng/tmp/d31_e06_run/run_w02.sh /data/ycfeng/Frontier/.worktrees/step5-d31-family-c6526b3 h200_32 wave
```

The retained runner is `evidence/d31_item4_w02_20261029/run_w02.sh`.
Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, 3.10.6.
TMPDIR=/data/ycfeng/tmp; PYTHONDONTWRITEBYTECODE=1; PYTHONPATH is the clean checkout;
OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1. Each run sets
`ulimit -v 31457280` and `timeout 36000s`. Each output directory has its own cache.
Options: `/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_<case>_host_wave.json`.
Native references: `evidence/d31_h200_64_sweep02_native_metrics.json` (G) and
`evidence/d31_h200_32_sweep03_native_metrics.json` (E).

The wrapper invokes `frontier_workload.py run --case <case> --measured-collectives
--predictor-options <options> --output-dir <output>`, then `compare --frontier
<output>/frontier_summary.json --native <reference> --gate <0.3|0.1> --output
<output>/compare_gate_<gate>.json`. It preserves compare return codes independently
of its process exit. The output records the simulator command, source revision,
request metrics and timing. Diagnostic ledgers and traces are disabled.

## Observed status and evidence

| Case | Wrapper PID | Output path | Status |
| --- | ---: | --- | --- |
| G | 978135 | /data/ycfeng/tmp/d31_e06_run/h200_64_w02_wave | RUNNING; no metrics verdict yet |
| E | 978137 | /data/ycfeng/tmp/d31_e06_run/h200_32_w02_wave | RUNNING; no metrics verdict yet |

Launch JSON and runner are archived in `evidence/d31_item4_w02_20261029/`.
`startup_verification.json` confirms eight configuration conditions per case
at 14:17:58 UTC: measured backend, balanced routing, P/D queue=2, measured
compute, diagnostics off, independent cache and the original cadence profile.
Original simulator PIDs are 978278 (G) and 978280 (E).
Scratch root also holds `<case>_w02_wave.wrapper.log`, `.pid`, and later `.exit`.
The experimental-architecture warning appeared at startup on both sides. No new
failure or final result has been observed at this checkpoint.

### Continuation observation — 2026-10-29 23:34 HKT

The original simulator PIDs 978278/978280 are still active after 1h23m08s,
with CPU time 1h18m44s/1h18m43s and CPU utilization 94.7%/94.6%. Both original
wrapper PIDs remain alive and both `.exit` markers are absent. At 23:26 HKT,
the clean checkout still had empty Git status at c6526b39, and neither side
had request metrics, a final summary or either comparison output.
`evidence/d31_item4_w02_20261029/continuation_status_20261029.json` retains both
observations. The existing read-only waiter is session 48512. No source,
input, cadence decision, GPU job or new test result changed in this continuation.
The result remains **PENDING**, not a timing or accuracy failure.

Inspection used Python 3 standard-library Path/JSON reads, `git rev-parse HEAD`,
`git status --porcelain` in the clean source worktree, and
`ps -p 978135,978137,978278,978280 -o pid,ppid,etime,time,%cpu,rss,stat,comm`.
The combined evidence collection was limited by `ulimit -v 31457280` and
`timeout 60s`. No process control or simulator instrumentation was used.

## Limitations

The earlier 77/77 numerical fidelity result is reused: no core code changed after
its verification. Its official clean-cache flag remains UNVERIFIED; this run does
not relabel that prior result. Item 5 device residual remains unresolved. Neither
cadence nor E's host profile is newly accepted until the applicable evidence is read.
