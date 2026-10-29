# Test report: item 4 G/E reruns and DP4 diagnostics (D31)

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | First version: G/E w01 reruns, Frontier wave probe, Frontier DP4 step curve, native DP4/DP2 decode decomposition. |

## 1. Scope

Item 4 step 3 (`plan.md`, D31 current plan): rerun G (h200_64) and E (h200_32) with the item 4
code (`d5b11f63`) in two variants, and judge whether each variant is admitted. Diagnostic runs
explain the result and the remaining G TPOT gap. Whole-step tables in this report are
diagnostic only (D31.10); no prediction uses them.

## 2. Environment

- Source: clean worktree `/data/ycfeng/Frontier/.worktrees/step5-d31-wave-d5b11f6`, detached at
  `d5b11f63`.
- Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (Python 3.10.6),
  CPU only, `ulimit -v 31457280` (30 GiB) for the reruns.
- Predictor options: `/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/`
  - `predictor_options_<case>_host.json`: merged04 tables, measured H200 collectives, KV host
    profile (`evidence/d31_h200_{64,32}_kv_block_zeroing_host_20261027.json`).
  - `predictor_options_<case>_host_wave.json`: the same plus `dp_dummy_step_host_profile`
    (`evidence/d31_h200_{64,32}_dp_dummy_step_host_20261027.json`; DP4 6.014 ms admitted,
    DP2 4.464 ms exploratory).
- The harness at `d5b11f63` passes a PREFILL batch queue of two in both variants, so `w01_q2`
  differs from the `m04_host` runs only by the queue, and `w01_wave` adds the cadence.
- Native references: `evidence/d31_h200_64_sweep02_native_metrics.json` (G),
  `evidence/d31_h200_32_sweep03_native_metrics.json` (E).

## 3. Commands

```bash
# Reruns (started 2026-10-27 18:57 UTC; script /data/ycfeng/tmp/d31_e05_run/run_w01.sh)
python tests/integration/step5_pd/frontier_workload.py run --case <h200_64|h200_32> \
  --measured-collectives --predictor-options <options05 file> \
  --output-dir /data/ycfeng/tmp/d31_e05_run/<case>_w01_<q2|wave>

# Comparison (from the step5-preview repo root, same python, PYTHONPATH=$PWD)
python tests/integration/step5_pd/frontier_workload.py compare \
  --frontier <run dir>/frontier_summary.json --native <native metrics json> \
  --gate 0.3 --output <run dir>/compare_gate30.json
```

Diagnostics (scripts copied to `evidence/d31_diag_scripts_20261029/`):

- Frontier wave probe: `run_probe.sh h200_64 <wave|q2>` runs `wave_probe2.py` (monkeypatches
  the replica scheduler and `BatchStageEndEvent` to log dummy issues, real issues, host ticks and
  PREFILL stage ends) on the 16-request trace `/data/ycfeng/tmp/d31_diag/wave_frontier/trace16.csv`;
  `summarize.py <log.jsonl> <trace.csv> <out.txt>`.
- Frontier DP4 step curve: `build_curve.py curve 30` clones the G `_host` command, uses an
  84-request trace at 0.2 s spacing, enables the stage-batch ledger and a 30 s time limit;
  `run_curve.sh curve`; `analyze_window.py <metrics run dir>`.
- Native decode decomposition: `native_decode_steps.py <host-probe evidence dir> <out>` on
  `h200_64_hostprobe01` (DP4) and `h200_32_hostprobe03` (DP2).

## 4. Rerun results

All four runs returned 0. Wall time: E q2 13,384 s, E wave 13,386 s, G q2 18,090 s, G wave
18,403 s. Relative error = (Frontier − native) / native.

| Metric | G native | G `m04_host` | G `w01_q2` | G `w01_wave` |
| --- | --- | --- | --- | --- |
| TTFT mean (ms) | 1,179.9 | 1,027.4 (−12.9%) | 1,085.6 (−8.0%) | 1,709.9 (+44.9%) |
| TTFT p95 (ms) | 1,367.0 | 1,086.2 (−20.5%) | 1,173.4 (−14.2%) | 2,492.0 (+82.3%) |
| TPOT mean (ms) | 61.3 | 55.4 (−9.6%) | 55.0 (−10.2%) | 55.2 (−9.9%) |
| TPOT p95 (ms) | 63.8 | 57.2 (−10.2%) | 57.2 (−10.2%) | 56.9 (−10.7%) |
| E2E mean (ms) | 63,847.0 | 57,659.8 (−9.7%) | 57,385.5 (−10.1%) | 58,185.2 (−8.9%) |
| Total throughput (tok/s) | 4,994.5 | 5,137.4 (+2.9%) | 5,180.0 (+3.7%) | 5,118.0 (+2.5%) |

| Metric | E native | E `m04_host` | E `w01_q2` | E `w01_wave` |
| --- | --- | --- | --- | --- |
| TTFT mean (ms) | 912.2 | 902.8 (−1.0%) | 940.8 (+3.1%) | 1,506.2 (+65.1%) |
| TTFT p95 (ms) | 957.4 | 940.4 (−1.8%) | 1,008.7 (+5.4%) | 2,379.1 (+148.5%) |
| TPOT mean (ms) | 53.3 | 51.6 (−3.3%) | 52.0 (−2.5%) | 51.7 (−3.1%) |
| TPOT p95 (ms) | 55.3 | 53.5 (−3.1%) | 53.7 (−2.9%) | 53.5 (−3.2%) |
| E2E mean (ms) | 55,440.8 | 53,646.4 (−3.2%) | 54,127.1 (−2.4%) | 54,368.3 (−1.9%) |
| Total throughput (tok/s) | 5,219.8 | 5,253.4 (+0.6%) | 5,217.0 (−0.1%) | 5,205.7 (−0.3%) |

Full 14-row comparisons: `evidence/d31_h200_64_w01_{q2,wave}_compare_sweep02.json`,
`evidence/d31_h200_32_w01_{q2,wave}_compare_sweep03.json`.

Judgment against the expectation in `progress.md` (G TTFT error shrinks toward zero with
`wave`; E stays within its band):

- `w01_q2`: G TTFT error shrinks (−12.9% → −8.0%); E stays within 5.4%. PASS; kept. At the
  final 10% gate G fails 6 of 14 rows (TTFT p90 −13.3%, TTFT p95 −14.2%, TPOT mean −10.2%,
  TPOT p95 −10.2%, E2E mean −10.1%, E2E p95 −10.1%); E passes all 14 (exploratory, because the
  DP2 host profile is not accepted).
- `w01_wave`: TTFT overshoots at both scales (G +44.9%, E +65.1%). FAIL; not admitted. The
  cadence stays opt-in and off by default.

## 5. Why the cadence overshoots (Frontier wave probe, h200_64)

Evidence: `evidence/d31_h200_64_frontier_wave_probe_{wave,q2}_20261029.txt`.

| Quantity | `wave` | `q2` | Native |
| --- | --- | --- | --- |
| Dummy passes issued per lane in a window that starts a 16-step wave | 12–16 | 2–4 | — |
| Last dummy device end after the arrival (ms) | 1,962–3,021 | 898–1,530 | backlog mean about 180 |
| Dummy device span median / mean (ms) | 112.3 / 198.3 | 112.3 / 227.7 | about 32 per dummy step |

Inference, not verified: Frontier lets the host issue paced dummies without a limit on how far
it runs ahead of the device, and a Frontier dummy pass occupies the device about 3.5 times as
long as a native dummy step (possibly EP-synchronization waits behind peer lanes' prefill).
Limitation: `summarize.py` failed to join the 16 real batches to their stage-end rows
("missing stage end"), so the per-request backlog columns are empty.

## 6. DP4 decode decomposition (diagnostic)

Native (host-probe stamps, TP rank 0, pure decode steps; period = start-to-start, span =
forward start to forward end; `evidence/d31_h200_{64,32}_native_decode_steps_20261027.txt`):

| Requests per engine | DP4 period p50 | DP4 span p50 | DP2 span p50 |
| --- | --- | --- | --- |
| 9 | 61.71 | 57.82 | 43.23 |
| 12 | 63.89 | 59.06 | 43.65 |
| 15 | 65.22 | 59.43 | 43.19 |
| 16 | 61.42 | 56.79 | 43.94 |

Frontier DP4 step curve (`evidence/d31_h200_64_frontier_step_curve_20261029.txt`; FULL steps,
medians; the step runs from stage `scheduled_at` to stage end):

| Requests per engine | Step (ms) | EP phases (ms) | Stage part (ms) | KV host term (ms) |
| --- | --- | --- | --- | --- |
| 8 | 50.63 | 44.80 | 5.75 | none in the median step |
| 9–15 | 56.47–56.72 | 44.80 | 5.75–5.99 | 5.96 |
| 16–21 | 55.83–55.85 | 43.59 | 6.24–6.33 | 5.96 |

- Frontier's DP4 device body (about 50 ms) is 7–9 ms below the native DP4 span at 9–16
  requests per engine. The older DP2 curve (no host term, `/data/ycfeng/tmp/d31_diag/step_curve/`)
  gives 43.1 ms at 9–11 requests, within about 1 ms of the native DP2 span.
- From DP2 to DP4 the native span grows about 15 ms, the Frontier body about 7.5 ms (dispatch
  plus combine +12.7 ms, routed compute −5.5 ms).
- Frontier step plus host term (55.8–56.7 ms) is 5–9 ms below the native period, which matches
  the G TPOT error (about −5.9 ms per token).
- Limitation: the native split by phase at DP4 is not available; a native h200_64 decode device
  timeline is needed to attribute the gap.

## 7. Verification limits

- One Frontier run per variant; Frontier is deterministic for a fixed input, so no repeat
  spread is reported.
- The E results stay exploratory until the DP2 host profile is accepted (probe on/off).
- Native comparison values are means over three repeats of the clean references.
