# Wave probe join verification — 2026-10-29

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Archive independently reproduced 16/16 joins and invariant dummy outputs. |

Scope: Item 4 step 4 real-batch join prerequisite. Curie implemented the new
`tests/integration/step5_pd/summarize_wave_probe.py` (224 lines); the lead inspected
the code and independently reran all three commands below with the same results.
Selected outputs are archived in `evidence/d31_item4_join_20261029/`. No simulator
or predictor input changed; no Frontier or GPU run was needed. The previous
77/77 fidelity remains the latest result, not a new execution.

## Inputs and source contract

- Working directory: `/data/ycfeng/Frontier/.worktrees/step5-preview`.
- Environment: `/usr/bin/python3`, Python 3.10.6, standard library only; `-B`
  prevents bytecode writes. The shell's `python` command was unavailable.
- `run_probe.sh` in `/data/ycfeng/tmp/d31_diag/wave_frontier2` supplies
  `/data/ycfeng/tmp/d31_diag/wave_frontier/trace16.csv`; both retained
  `h200_64_{q2,wave}/metrics/stepfun_ai_step_5_preview/online_serving/h200_64/config.json`
  files independently confirm this path, one PREFILL replica and one stage.
- `BaseReplicaScheduler._assign_lane_identity` initializes the issue ordinal;
  `ForwardSyncState.resolve_step` mutates `_forward_cohort_id`. The old script's
  real ordinal join matches 0/16 in each log despite 16 issues and 16 completions.
- `BatchStage.on_stage_end` verifies end = scheduled_at + execution_time;
  `prefill_collective` preserves the original start in stage finalization.
  Recover start as `t - exec_s`. The elapsed duration includes waits inside the
  stage, including synchronization; it is not isolated GPU compute.

## Exact verification commands

Run from the working directory above:

```bash
python3 -B tests/integration/step5_pd/summarize_wave_probe.py /data/ycfeng/tmp/d31_diag/wave_frontier2/h200_64_q2.jsonl /data/ycfeng/tmp/d31_diag/wave_frontier/trace16.csv /data/ycfeng/tmp/d31_item4_20261029/join/h200_64_q2_summary.txt
python3 -B tests/integration/step5_pd/summarize_wave_probe.py /data/ycfeng/tmp/d31_diag/wave_frontier2/h200_64_wave.jsonl /data/ycfeng/tmp/d31_diag/wave_frontier/trace16.csv /data/ycfeng/tmp/d31_item4_20261029/join/h200_64_wave_summary.txt
python3 -B /data/ycfeng/tmp/d31_item4_20261029/join/verify_join.py
```

All commands exited 0. The first two commands write their summaries without
stdout. `verify_join.py` runs the original summarizer into scratch and confirms
its output matches the archived summary before comparing the dummy fields.
Its complete output is in `verification.txt` in this directory.

## Observed results

| Check / metric | q2 | wave |
| --- | --- | --- |
| Real issue/completion matches | 16/16 PASS | 16/16 PASS |
| Unique request coverage | 16/16 PASS | 16/16 PASS |
| Valid issue <= stage start <= stage end | 16/16 PASS | 16/16 PASS |
| Dummy matches | 240/240 PASS | 304/304 PASS |
| Unchanged dummy summary lines | 17/17 byte-identical | 17/17 byte-identical |
| Backlog mean / median / min / max (ms) | 0.0 / 0.0 / 0.0 / 0.0 | 293.0 / 0.6 / 0.0 / 1374.8 |
| Prefill mean / median / min / max (ms) | 740.7 / 740.4 / 689.7 / 796.5 | 1344.2 / 1343.8 / 689.7 / 2127.3 |
| Dummy elapsed span median / mean (ms) | 112.34 / 227.70 | 112.34 / 198.28 |

Header, row counts, ten per-request columns, request output order, arrival
windows, dummy counts, dummy end offsets and dummy span formatting are retained.
No real issue/completion, dummy issue/completion or request is discarded.
The recovered real metrics previously had no valid baseline; the old output
reported sixteen missing stage ends and omitted every per-request result.
This is a join/format verification, not a simulator-versus-native comparison;
no prediction error or calibration acceptance is asserted.

The direct counterexample checks all eight numeric per-request fields exactly
for three requests. It uses shuffled records, two lanes, queued real issues,
unrelated issue/completion ordinals (7 -> 101, 9 -> 808, 7 -> 400), and a dummy
whose stable ordinal collides with a real creation ordinal. PASS: 3/3 exact rows.
Eight malformed variants correctly raise ValueError: missing/extra real ends,
tied real issues, overlapping stages, stage start before issue, duplicate/missing
request coverage, missing dummy end, duplicate dummy end. The invalid CLI check
returns exit 2 with an explicit unmatched-record message and no output file.

## Limits and remaining work

FIFO recovery is conditional on the documented retained-log scope: one replica,
one stage, one real batch per request, and serial FIFO execution per lane.
Tied timestamps within a lane, incomplete traces and overlapping stage spans
are rejected. Logs omit replica/stage identity, so the script cannot establish
that external precondition or recover arbitrary reordering, chunked requests,
or retries. It performs no ordinal multiplier, identity fallback or timing
clamping. `exec_ms` and dummy device span retain historical labels but explicitly
include time waiting inside the stage. Native bounds, priced-work/wait
attribution, graph mode and new diagnostic runs belong to follow-up work.
