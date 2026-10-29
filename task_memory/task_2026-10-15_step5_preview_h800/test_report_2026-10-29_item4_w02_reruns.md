# Test report: Item 4 clean G/E w02 wave reruns

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Verify original G w02: 128 requests, exact summary/compare rebuild, 13/14 at 10%; joint cadence remains rejected by E. |
| 2026-10-30 | Verify E w02 formal results; reject cadence on its E acceptance condition and continue reviewed Item 2b while original G finishes. |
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
| G | 978135 (exited) | /data/ycfeng/tmp/d31_e06_run/h200_64_w02_wave | Completed; 14/14 at 30%, 13/14 at 10% |
| E | 978137 (exited) | /data/ycfeng/tmp/d31_e06_run/h200_32_w02_wave | Completed; cadence accuracy FAIL |

Launch JSON and runner are archived in `evidence/d31_item4_w02_20261029/`.
`startup_verification.json` confirms eight configuration conditions per case
at 14:17:58 UTC: measured backend, balanced routing, P/D queue=2, measured
compute, diagnostics off, independent cache and the original cadence profile.
Original simulator PIDs are 978278 (G) and 978280 (E).
Scratch root also holds `<case>_w02_wave.wrapper.log`, `.pid`, and later `.exit`.
The experimental-architecture warning appeared at startup on both sides. Final verification for both cases is recorded below.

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

## E formal result — 2026-10-30

Verification command (Python3.10.6):

```bash
ulimit -v 31457280
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python /data/ycfeng/tmp/d31_item2b_e_20261030/verify_w02.py h200_32
```

The 128 requests have exact IDs0–127 and all 6144/1024 token counts. Finite time
fields and `0 <= ttft <= client_ttft <= request_e2e_time` pass, as do ordered
transfer endpoints. Existing `frontier_workload.summarize` reproduces every
stored metric exactly; both compare outputs and return codes reproduce exactly.
Simulator/wrapper exit0; wall11612.526515s. Execution PASS, accuracy FAIL.
Archived CSV/summary/commands/comparisons/receipt:
`evidence/d31_item4_w02_20261029/h200_32_results_20261030/`.

| Metric | Frontier | Native | Signed difference | Relative error | 10% | 30% |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| ttft_ms.mean | 1086.095021 | 912.238963 | +173.856058 | +19.0582% | FAIL | PASS |
| ttft_ms.p50 | 1069.087189 | 918.345676 | +150.741513 | +16.4145% | FAIL | PASS |
| ttft_ms.p90 | 1264.431584 | 949.969314 | +314.462270 | +33.1024% | FAIL | FAIL |
| ttft_ms.p95 | 1292.229542 | 957.382142 | +334.847400 | +34.9753% | FAIL | FAIL |
| tpot_ms.mean | 51.453295 | 53.302554 | -1.849259 | -3.4694% | PASS | PASS |
| tpot_ms.p50 | 52.300673 | 54.815201 | -2.514528 | -4.5873% | PASS | PASS |
| tpot_ms.p90 | 53.469596 | 55.232692 | -1.763096 | -3.1921% | PASS | PASS |
| tpot_ms.p95 | 53.519026 | 55.261502 | -1.742476 | -3.1531% | PASS | PASS |
| e2e_ms.mean | 53722.815674 | 55440.751425 | -1717.935750 | -3.0987% | PASS | PASS |
| e2e_ms.p50 | 54513.786855 | 56990.025180 | -2476.238325 | -4.3450% | PASS | PASS |
| e2e_ms.p90 | 55786.356931 | 57432.651097 | -1646.294166 | -2.8665% | PASS | PASS |
| e2e_ms.p95 | 55886.573938 | 57455.466412 | -1568.892474 | -2.7306% | PASS | PASS |
| total_thpt_tokens_s | 5251.094077 | 5219.819138 | +31.274940 | +0.5992% | PASS | PASS |
| output_thpt_tokens_s | 750.156297 | 745.688448 | +4.467849 | +0.5992% | PASS | PASS |

All latency values/differences above are milliseconds; throughput is tokens/s.
All native denominators are nonzero. There are12/14 passing rows at30% and
10/14 at10%; both compare return1. E exceeds the required5.4% band, so the
joint cadence acceptance is **FAIL / not admitted**, regardless of G's final
result. G completed later; its verified result is recorded below. E remains exploratory (DP2 host profile).

## G formal result — 2026-10-30 (HKT)

The original run completed without a restart. The existing waiter observed
wrapper exit 0 at 2026-10-29T18:29:48Z. Verification at 18:34:26Z (October 30
02:34 HKT) used Python 3.10.6 and the already retained verifier:

```bash
ulimit -v 31457280
export TMPDIR=/data/ycfeng/tmp PYTHONPATH=$PWD
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B \
  task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item4_w02_20261029/verify_w02.py h200_64
```

All 128 IDs, 6144/1024 token counts, finite and ordered times pass. The summary,
both comparisons and their return codes rebuild exactly. Simulator and wrapper
exit 0; wall time 15478.111694 s. The source remains c6526b39. Archived artifacts:
`evidence/d31_item4_w02_20261029/h200_64_results_20261030/`.

| Metric | Frontier | Native | Signed difference | Relative error | 10% | 30% |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| ttft_ms.mean | 1229.384324 | 1179.878243 | +49.506081 | +4.1959% | PASS | PASS |
| ttft_ms.p50 | 1238.732254 | 1184.369651 | +54.362603 | +4.5900% | PASS | PASS |
| ttft_ms.p90 | 1428.027347 | 1341.272462 | +86.754885 | +6.4681% | PASS | PASS |
| ttft_ms.p95 | 1442.061231 | 1366.968993 | +75.092237 | +5.4933% | PASS | PASS |
| tpot_ms.mean | 55.142269 | 61.258205 | -6.115936 | -9.9839% | PASS | PASS |
| tpot_ms.p50 | 56.715002 | 62.442784 | -5.727783 | -9.1728% | PASS | PASS |
| tpot_ms.p90 | 57.158727 | 63.481683 | -6.322956 | -9.9603% | PASS | PASS |
| tpot_ms.p95 | 57.176348 | 63.750440 | -6.574093 | -10.3122% | FAIL | PASS |
| e2e_ms.mean | 57639.925256 | 63847.021702 | -6207.096446 | -9.7218% | PASS | PASS |
| e2e_ms.p50 | 59259.977881 | 65074.752852 | -5814.774971 | -8.9355% | PASS | PASS |
| e2e_ms.p90 | 59803.994156 | 66161.652815 | -6357.658659 | -9.6093% | PASS | PASS |
| e2e_ms.p95 | 59829.603043 | 66354.582207 | -6524.979164 | -9.8335% | PASS | PASS |
| total_thpt_tokens_s | 5159.325974 | 4994.472745 | +164.853229 | +3.3007% | PASS | PASS |
| output_thpt_tokens_s | 737.046568 | 713.496106 | +23.550461 | +3.3007% | PASS | PASS |

Latencies are milliseconds and throughput is tokens/s; all denominators are
nonzero. G has 14/14 passing rows at 30% (return 0) and 13/14 at 10% (return 1).
Only TPOT p95 fails, at -10.3122%. TTFT mean absolute relative error improves
from w01_q2's 7.9882% to 4.1959%, satisfying the G part of the cadence condition.
E's previously verified 34.9753% maximum error fails its required 5.4% band,
so the joint result is **FAIL / cadence not admitted**. The accepted G baseline
remains w01_q2. Neither original simulator nor its waiter needs further work.

## Limitations

The earlier 77/77 numerical fidelity result is reused: no core code changed after
its verification. Its official clean-cache flag remains UNVERIFIED; this run does
not relabel that prior result. Item 5 device residual remains unresolved. Cadence is rejected by E; E's host profile remains exploratory.
The remaining Item 2b corrections, new operator measurements and final 10% accuracy remain pending.
