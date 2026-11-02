# Test report: D31.13 P1 decode-sequence GPU runs and admission

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-02 | Created: P1 DP4/DP2 GPU runs, admission A1–A7 (not admitted), unheld-replay diagnostic, diagnostic price table and step sums. |

## Result

**NOT ADMITTED.** A1, A2, A4 and A5 fail; A3, A6 and A7 pass. The result is the same when the queue-held input condition is lifted for the three affected replays. Per the predeclared rule (design §4, D31.13), no candidate table was written, the measured prices are unchanged, and the G/E CPU reruns (`evidence/d31_13_p1_decode_sequence/ge09/run_ge09.sh`) were not run.

## GPU runs (observed)

| Item | DP4 | DP2 |
| --- | --- | --- |
| Job | `exp-1102-223420-184191` | `exp-1102-223431-071319` |
| Allocation | 4 × 8 H200, non-preemptible, `step_main` | 2 × 8 H200, non-preemptible, `step_main` |
| Running → Succeeded (UTC) | 14:38:08 → 14:43:53 | 14:38:04 → 14:43:04 |
| Image (job spec) | `hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d958…51ee` | same |
| Node exits | all 0 | all 0 |
| `sequence_checks.json["errors"]` | `[]` | `[]` |
| Replays / summary rows / profiled replays / control measurements | 2,970 / 99 / 35 / 210 | same counts |

- Stages: `/data/ycfeng/Frontier/.worktrees/step5-d31-13-p1-6a4bcaee/task_memory/step5_comm/d31_13_p1_dp{4,2}` (HEAD `6a4bcaee`).
- Submission and monitoring: Pi via ds4-exec, label `d31-13-p1-submit-1102a`, prompts `/data/ycfeng/tmp/ds4_runs/prompts/d31-13-p1-submit-1102a{,.2}.md`. Preflight `status: PASS`; image receipts `image_receipt_dp{4,2}.json`.
- Cloud outputs: `/mnt/codesign-exp/ycfeng/frontier/step5_comm/d31_13_p1_dp{4,2}_20261102a`.
- Download: `/data/ycfeng/tmp/d31_13_p1_20261102/downloads/`; `download_check.json` PASS (DP4 37 files 659,061,009 bytes, DP2 25 files 330,097,487 bytes, path + size + SHA-256, 0 mismatches).
- Pi deviation: Pi ran the environment script under `bash -x` with a `sed` redaction filter. Its events log contains no credential assignment lines, and the output stayed local.

## Admission analysis

Environment: local `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (Python 3.10.6), cwd `/data/ycfeng/Frontier/.worktrees/step5-preview`, `ulimit -v 31457280`, `timeout 3000s`. Workers ran Python 3.12.3.

```bash
python -B -m tests.integration.step5_pd.decode_sequence_admission analyze \
  --job dp4=$D/d31_13_p1_dp4_20261102a/collectives --job dp2=$D/d31_13_p1_dp2_20261102a/collectives \
  --runtime-reference $E/item5_runtime_reference.json \
  --image-receipt dp4=$S/image_receipt_dp4.json --image-receipt dp2=$S/image_receipt_dp2.json \
  --base-summary dp4=data/profiling/network/h200_dgx/step5_tp8_dp4/summary.csv \
  --base-summary dp2=data/profiling/network/h200_dgx/step5_tp8_dp2/summary.csv \
  --model-config data/config/models/stepfun-ai__Step-5-Preview.json \
  --template $E/decode_sequence_template_dp4_b16.json --output-dir <fresh>
```

`D=/data/ycfeng/tmp/d31_13_p1_20261102/downloads`, `E=evidence/d31_13_p1_decode_sequence`, `S=/data/ycfeng/tmp/ds4_runs/d31-13-p1-submit-1102a/scratch`.

### Analyzer input errors

1. `admission01`: `Analyzer sequence cases differ from measured plan`. Only `gap_total_us` differed: 19979.470000000005 (local Python 3.10 `sum`) vs 19979.47 (worker Python 3.12.3, whose `sum` uses compensated float summation). Every other field was equal. Fix: `SequenceCase.describe()` uses `math.fsum`, which is exactly rounded on every Python version; it reproduces all 22 recorded case values. Seven suites (`test_decode_sequence.py`, `test_decode_sequence_admission.py`, `test_step5_comm_package.py`, `test_collective_benchmark_helpers.py`, `test_collective_timing.py`, `test_vllm_forward_collectives.py`, `test_measured_cc_backend.py`): `422 passed in 58.12s` (`/data/ycfeng/tmp/p1_review/fsum02.log`).
2. `admission02` (`run_20261102a/admission02.json`): `Raw replay not queued or has invalid total` → `admitted: false`. Three of 5,940 measured replays (2 variants × 2,970) have one rank whose graph launch was not held behind the GPU sleep, so that rank's events are not on the queued timeline the design requires. The rule was not changed; changing it is an admission-rule decision.

| Run | Case | Variant | Pass / replay | Rank | Rank enqueue (µs) | GPU sleep (µs) | Median enqueue of the other ranks (µs) | Outer time rank among 30 replays |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DP4 | b16 spin 1 expert 2 | timed | 1 / 25 | 24 | 8,984 | 8,708 | 2,312 | 18 |
| DP2 | b1 baseline | plain | 1 / 23 | 1 | 3,341 | 2,750 | 716 | 11 |
| DP2 | b2 baseline | timed | 1 / 28 | 1 | 7,403 | 6,906 | 2,431 | 12 |

Observation: each affected rank spent 3–5 times the median time enqueuing (host jitter), and each replay's outer time and call prices lie inside the range of the other 29 replays.

### Gates with the queue-held condition lifted (diagnostic only)

Script `evidence/d31_13_p1_decode_sequence/unheld_replay_diagnostic.py` marks the three replays as held in memory and calls `admission.analyze_jobs` directly; it writes no candidate table. Output `run_20261102a/unheld_diagnostic.json` (`admitted_if_lifted: false`).

| Gate | Limit | Expected | Actual | Verdict |
| --- | --- | --- | --- | --- |
| A1 replay CV | ≤ 5% per call row | 126/126 rows | 43/126 rows above 5% (DP4 14, DP2 29; BF16 dispatch, 3 layers per step, is the noisiest) | FAIL |
| A2 graph perturbation | ≤ 2% | timed and profiled within 2% of plain | timed/plain 3.9–11.5% (66/66 fail, +2.2 to +4.0 ms per replay); profiled/plain 3.2–9.9% (14/14 fail, +1.2 to +3.8 ms) | FAIL |
| A3 kernel identity | exact | 89 AllGather RING_LL, 88 ReduceScatter RING_LL, 273 one-shot FlashInfer | matches | PASS |
| A4 runtime, image, preflight | equal / pass | all three pass | runtime policy and image match on all ranks (DP2 inference confirmed); preflight fails on 27/32 DP4 and 16/16 DP2 ranks | FAIL |
| A5 per-call attribution, timed vs profiled | ≤ 3% | 42/42 | 35/42 fail, up to 49.6% (DP2 b1 combine 28.5 vs 19.0 µs); timed is about 6–10 µs above profiled per call | FAIL |
| A6 P1 vs native critical-rank rule (profiled) | ≤ 2% | 42/42 | max 0.7% | PASS |
| A7 sensitivity | ≤ 5% | 24/24 | max 1.9% | PASS |

Interpretation of the failures (inferences from the recorded values):

- A2 and A5: the timed variant places 6 CUDA events in the graph per MoE layer (528 per replay). They add about 3 ms per replay and about 6–10 µs to each bracketed call, so the timed per-call values are not event-free prices. Kineto profiling adds 1.2–3.8 ms per replay as well.
- A4: the preflight compares the shift of the captured offset with each delay step; the tolerance is 1% of the step + 5 µs. 39 of the 43 failing ranks (DP4 24, DP2 15) fail the first step (200 → 500 µs), by 0.8–23.1 µs over the tolerance. The other 4 ranks fail one later step by 0.1–3.0 µs. The captured sleep interval reads 503.7–504.3 µs on every rank (within 1% of 500 µs). Inference: at a 200 µs delay the CPU has not finished enqueuing the graph when the GPU sleep ends, so the first reading is not delay-controlled; the later misses are within a few µs of the fixed 5 µs allowance. This points to the preflight's delay set and allowance, not to a broken event timing domain.
- A1: noise is largest where few calls are averaged (BF16, 3 per step) and at DP2.

## Diagnostic price table (not admitted; not used)

Script `evidence/d31_13_p1_decode_sequence/price_table.py` → `run_20261102a/price_table.json`. Values are µs per call. `profiled` is the event-free Kineto value under the P1 critical-rank rule; `base` is the current measured table (median of its rows at that width).

| Geometry, width | FP8 dispatch base / timed / profiled | BF16 dispatch base / timed / profiled | Combine base / timed / profiled |
| --- | --- | --- | --- |
| DP4 b8 | 170.1 / 177.1 / 173.6 | 137.9 / 134.9 / 127.9 | 82.9 / 94.5 / 88.1 |
| DP4 b16 | 172.9 / 185.4 / 183.0 | 141.9 / 141.0 / 134.6 | 143.2 / 164.9 / 161.4 |
| DP4 b32 | 181.3 / 188.6 / 182.2 | 188.8 / 185.7 / 179.4 | 85.1 / 91.2 / 81.4 |
| DP2 b16 | 104.9 / 103.4 / 97.2 | 88.9 / 81.9 / 72.7 | 66.4 / 64.7 / 54.1 |
| DP2 b32 | 110.6 / 110.4 / 99.5 | 113.9 / 104.9 / 95.4 | 69.6 / 69.5 / 60.1 |

Native Item 5 (DP4, b16, Kineto, native rule): FP8 219.9, BF16 146.0, combine 178.0.

### DP collective time per decode step (85 FP8 + 3 BF16 + 88 combine), ms

| Width | DP4 base | DP4 profiled | Δ | DP2 base | DP2 profiled | Δ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 13.31 | 12.57 | −0.74 | 8.75 | 6.46 | −2.30 |
| 2 | 13.87 | 13.05 | −0.82 | 8.78 | 7.01 | −1.76 |
| 4 | 17.09 | 17.30 | +0.22 | 9.21 | 6.90 | −2.31 |
| 8 | 22.16 | 22.90 | +0.74 | 12.08 | 9.49 | −2.59 |
| 16 | 27.73 | 30.16 | +2.44 | 15.02 | 13.24 | −1.78 |
| 32 | 23.46 | 23.19 | −0.28 | 15.87 | 14.04 | −1.83 |

Width 24 has no base row (the backend interpolates it); profiled DP4 22.58, DP2 15.38 ms.

Closure check: plain whole-sequence collective time minus the profiled DP sum is 0.7–3.4 ms at every width and geometry. This remainder covers the 273 TP all-reduces and the logits gather, so it is positive and of plausible size.

Native reference at DP4 b16 (Item 5): DP sum ≈ 34.8 ms per step. P1 profiled 30.2 ms; base 27.7 ms. P1 accounts for about 2.4 ms of the 7.1 ms gap between base and native; G's TPOT gap is 7.0 ms (Frontier 54.2 vs native 61.3 ms).

Inferences (not tested here):

- A decode-shaped collective sequence without real compute reproduces only about a third of the native DP excess at DP4 b16. The remaining two thirds likely come from effects that exist only in the native run: real compute between collectives, the host step-start skew of about 1 ms per step, and expert load.
- The DP2 profiled values are 1.8–2.6 ms per step below base. Using them would lower E's TPOT, which is already 4.4% below native.
- The DP4 drop from b16 to b24/b32 (combine 161 → 74/81 µs) is also present in the base table. All three widths use RING_LL (A3); the cause was not investigated.

## Verification limits

- The admission ran on the downloaded copies; their identity to the cloud outputs is established by the SHA-256 manifest comparison.
- The unheld-replay diagnostic and the price table are diagnostics outside the admission contract. Their values were not used to change any table.
- G/E CPU reruns were not run because no candidate was admitted. `ge09/run_candidate.py` was checked only for path substitution (DP4 substituted, DP2 rejected, frozen source `604385e0` clean; `/data/ycfeng/tmp/p1_ge09_check/wrapper_check.log`).

## Evidence files

- `evidence/d31_13_p1_decode_sequence/run_20261102a/`: `admission02.json`, `unheld_diagnostic.json`, `price_table.json`, `download_check.json`, `preflight.json`, `image_receipt_dp{4,2}.json`, `dp{4,2}_result.json`, `dp{4,2}_sequence_{totals.csv,summary.csv,checks.json}`.
- Raw logs: `/data/ycfeng/tmp/d31_13_p1_20261102/` (`admission01.log`, `admission02.log`, `case_diff.log`, `case_fsum.log`, `queue_check.log`, `unheld_diagnostic.log`, `price_table.log`).
