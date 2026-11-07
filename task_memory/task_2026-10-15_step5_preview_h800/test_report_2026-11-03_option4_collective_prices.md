# Test report: option 4, last-entry collective prices (D31.13)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-03 | CPU checks: regenerated summaries, old-vs-new price table, unit suite, fidelity matrix. |
| 2026-11-03 | Unit results with the graph-mode fixture fix; fidelity 77/77 identical. |
| 2026-11-03 | Section 5: ge09 coverage gap and the per-group-payload summary rows. |
| 2026-11-03 | Section 6: ge10 G/E results against ge08 and native. |
| 2026-11-07 | Section 6 reading replaced with the audited post-option-4 device-body budget (review finding F001); limits bullet updated. |

## Scope

YC adopted option 4 (Q&A 3 in `requirements.md`):

- Every measured collective is priced from `last_entry_median_us`. For each repeat and each collective group, the benchmark takes the duration of the shortest participating rank, which is the rank that entered last and did not wait for peers. Only groups at the largest per-group row count (`max(shard_rows)`) are pooled, then the median is taken over repeats. Section 5 replaces this restriction: each group payload now gets its own summary row.
- `median_us` (first entry to last exit over all ranks) stays in the summary as a diagnostic.
- Non-DP all-reduce curves are keyed by graph mode. The other non-DP operations keep one curve.
- `predict_allreduce(..., *, cuda_graph)` is part of every CC backend's interface. The predictor passes the batch's decode graph mode.

Environment: host `brainpp`, `/data/ycfeng/envs/frontier-py310/bin/python` (Python 3.10.6) for tests and price dumps; `/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python` for the summary regeneration (under Python 3.10, `statistics.pstdev` differs by one unit in the last place in 204 `std_us` cells of the H200 DP4 summary and 190 of the H800 DP2 summary; 3.12 reproduces the committed columns exactly). Source: worktree `feat/step5-preview` at `f1b67cc3` plus the uncommitted option-4 files.

## 1. Regenerated summaries

Command (per case):

```bash
PYTHONPATH=$PWD /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python \
  -m frontier.profiling.collectives.vllm_collective_benchmark --resummarize /data/ycfeng/tmp/d31_13_option4/resummarize/<case>
```

Raw inputs, copied unchanged (`measurements.jsonl`, `kernels.jsonl`, `plan.json`):

| Case | Raw source |
| --- | --- |
| h200_dp4 | `/data/ycfeng/tmp/step5_d31_comm_20261026/downloads/d31_h200_s1_20261026_01/artifacts/collectives` |
| h200_dp2 | `/data/ycfeng/tmp/step5_d31_comm_20261026/downloads/d31_h200_s2_20261026_01/artifacts/collectives` |
| h800_dp4 | `task_memory/task_2026-10-15_step5_preview_h800/step5_comm_20261020/s1_20261020_01/collectives` |
| h800_dp2 | `task_memory/task_2026-10-15_step5_preview_h800/step5_comm_20261020/s2_20261020_01/collectives` |

Expected: every old column byte-identical, plus the new column. Actual (`evidence/d31_13_option4/outputs/resummarize_verify.txt`): PASS for all four. Old columns identical in 1620 / 1440 / 1500 / 1380 rows; `forward_totals.csv` identical; `all_reduce.csv` identical except its median column.

| Summary | sha256 before | sha256 after |
| --- | --- | --- |
| `h200_dgx/step5_tp8_dp4` | `9df50758…324875` | `d298b759e64d5382b1adb9b25860c155a6b0528020c457a57f0a1176451735a1` |
| `h200_dgx/step5_tp8_dp2` | `96d5d282…4e57d` | `eb761fd62317a5937a2ade5b18549d9668b4413b918d29df3afee664a58fe164` |
| `h800_dgx/step5_tp8_dp4` | `307e735e…2c36c1` | `2fcea29d73ad0993a8bd4ed0280b0cc1a42e437fdd07cf6f49b8ac4396608a4c` |
| `h800_dgx/step5_tp8_dp2` | `f1294d0e…996846` | `c46b9ec995243b301175dd5df867c0b9fbf2142f86281e1eba91b3b916596df7` |

Ratio of last-entry to critical-path median (H200 DP4, same file): TP all-reduce graph median 0.758 (range 0.498–0.902), eager equal-payload 0.859; DP dispatch graph 0.956; DP combine graph 0.920. The TP ratio is far from 1 because the one-shot all-reduce kernel waits on the GPU for every peer, so the longest of the 8 kernels contains the benchmark's launch skew.

Defect found and fixed during the change: in eager TP rows with uneven per-rank payloads, groups that carry fewer rows finish early. Pooling them with the full groups pulled the price down (H200 DP4: 345 measurement records have groups with different row counts). The summary now pools only groups at `max(shard_rows)`.

## 2. Old-vs-new prices

Script: `evidence/d31_13_option4/compare_prices.py`. `dump` loads `MeasuredCCBackend` curves from one source tree: old = HEAD export `/data/ycfeng/tmp/d31_13_option4/head_src` with the HEAD summary (`median_us`, TP graph and eager pooled), new = worktree. `compare` joins the curves by key and size; each new TP graph-mode curve compares with the old pooled curve. Outputs: `evidence/d31_13_option4/compare_h200_dp{4,2}.json`, dumps and CV tables in `evidence/d31_13_option4/outputs/`. All points matched (0 unmatched).

TP all-reduce, 8 ranks, H200 (bytes = tokens × 8192):

| Size | Tokens | DP4 old µs | DP4 new graph | DP4 new eager | DP2 old | DP2 new graph | DP2 new eager |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8,192 | 1 | 8.41 | 4.63 (−45.0%) | n/a | 7.92 | 4.60 (−41.8%) | n/a |
| 32,768 | 4 | 9.17 | 5.30 (−42.2%) | n/a | 8.65 | 5.29 (−38.9%) | n/a |
| 131,072 | 16 | 12.21 | 7.62 (−37.6%) | 8.01 (−34.4%) | 11.55 | 7.62 (−34.1%) | 8.02 (−30.6%) |
| 524,288 | 64 | 21.38 | 17.46 (−18.3%) | 17.83 (−16.6%) | 20.82 | 17.43 (−16.3%) | 17.78 (−14.6%) |
| 1,048,576 | 128 | 20.43 | 14.10 (−31.0%) | 16.67 (−18.4%) | 19.11 | 14.14 (−26.0%) | 16.55 (−13.4%) |
| 4,194,304 | 512 | 31.82 | 27.61 (−13.2%) | 30.34 (−4.7%) | 31.42 | 27.69 (−11.9%) | 30.31 (−3.5%) |
| 67,108,864 | 8192 | 331.02 | n/a | 325.52 (−1.7%) | 330.55 | n/a | 325.68 (−1.5%) |

The eager curve starts at 131,072 bytes (16 tokens), because the benchmark measured eager rows only from 16 tokens. An eager TP all-reduce below 16 tokens is outside the curve and raises `MeasuredCCOutOfRangeError`; the G/E reruns check whether any such call occurs.

DP collectives, H200, change of the new price against the old (same key, graph mode as in the key):

| Curve | DP4 min / median / max | DP2 min / median / max |
| --- | --- | --- |
| dispatch `all_gatherv` graph, 4288 B/row (FP8) | −10.0% / −5.1% / −2.5% | −11.4% / −6.6% / −3.6% |
| dispatch `all_gatherv` graph, 8256 B/row (BF16) | −10.1% / −5.8% / −2.5% | −9.8% / −6.9% / −2.2% |
| combine `reduce_scatterv` graph, 8192 B/row | −13.0% / −9.8% / −3.2% | −20.4% / −11.1% / −2.8% |
| dispatch eager, equal payload (FP8 / BF16) | median −2.7% / −2.6% | median −2.5% / −2.6% |
| dispatch eager, unequal payload (FP8 / BF16) | median −2.1% / −1.2% | median −1.5% / −1.0% |
| combine eager, equal / unequal | median −4.0% / −5.8% | median −3.3% / −6.3% |

Stability across call sites and passes: the summary has one row per (pass, model call site) for each operation and size, for example 5 TP graph all-reduce call sites (attention, routed expert, shared expert, dense down projection, embedding) in each of 2 passes. The table gives, per operation, the median over sizes of the coefficient of variation (standard deviation divided by mean) of those rows:

| Operation | DP4 critical path | DP4 last entry | DP2 critical path | DP2 last entry |
| --- | --- | --- | --- | --- |
| TP all-reduce, graph | 2.9% | 0.3% | 5.1% | 0.3% |
| TP all-reduce, eager | 0.8% | 0.1% | 1.1% | 0.2% |
| TP all-gather, eager | 0.8% | 0.1% | 1.3% | 0.1% |
| DP dispatch, graph | 0.8% | 0.5% | 2.7% | 0.6% |
| DP combine, graph | 4.2% | 2.4% | 2.4% | 1.9% |

Observation: the same payload measured at different call sites and passes gives nearly the same last-entry value, while the critical-path values spread more. This is consistent with the spread being launch skew, not transfer time, and with YC's principle that the same payload has the same cost.

## 3. Unit tests

Command (worktree with the option-4 files; the same command in a `git archive HEAD` export at `/data/ycfeng/tmp/d31_13_option4/head_src`, with `data/` linked and `examples/`, `docs/`, `environment.yml`, `AGENTS.md` extracted):

```bash
PYTHONPATH=$PWD /data/ycfeng/envs/frontier-py310/bin/python -B -m pytest tests/unit -q -p no:cacheprovider \
  -o log_cli=false --continue-on-collection-errors
```

`--continue-on-collection-errors` is needed on both trees: 15 test files import `torch`, `matplotlib`, or `aiohttp`, which this environment lacks.

| Tree | Failed | Passed | Skipped | Errors | Log |
| --- | --- | --- | --- | --- | --- |
| Option 4 (worktree) | 328 | 8654 | 275 | 32 | `/data/ycfeng/tmp/d31_13_option4/unit/full_new.txt` |
| HEAD `f1b67cc3` (export) | 578 | 8386 | 289 | 32 | `/data/ycfeng/tmp/d31_13_option4/unit/full_head.txt` |

Expected: no test fails on the option-4 tree that passes on HEAD. Comparison of the failed and errored test IDs:

- Failing only on the option-4 tree: 2, both `tests/unit/test_step5_moe_curves_runtime.py::test_actual_shared_pd_constructors_and_both_results_use_unseen_curves[2]` and `[4]`. Cause: the test's collective fixture wrote only eager TP all-reduce rows. Under the old pooled key, the PREFILL predictor's piecewise-graph batch found that pooled curve; under the graph-mode key it correctly asks for the graph curve and raised `MeasuredCCOutOfRangeError: key=('all_reduce', 'tp', 8, True), covered_range=None`. Fix: the fixture now writes each TP row in both graph modes (test file only, no source change). Rerun:
  `pytest tests/unit/test_step5_moe_curves_runtime.py tests/unit/test_measured_cc_backend.py tests/unit/test_comm_operator_families.py tests/unit/test_collective_benchmark_helpers.py -q` → 184 passed. PASS.
- Failing only on the HEAD export: 252 (for example 90 in `test_decode_sequence*`, 41 in `test_collective_sim_cc_backend.py`). The export lacks the collective-sim binary, git metadata, and task-memory files that these tests read; they pass in the worktree and are not option-4 effects.
- Failing on both: the remaining 326 failures and 32 errors, including the 4 known `test_moe_predictor_layer_id_semantics` failures. They are not caused by this change.

Result: PASS after the fixture fix (no new failing test).

## 4. Fidelity matrix

Command (`evidence/d31_13_option4/fidelity/run.sh`; baseline = `git archive` of HEAD `f1b67cc3`, candidate = the same export plus the 22 option-4 files in `fidelity/overlay_files.txt`):

```bash
bash run.sh base; bash run.sh cand   # run_matrix.py run --jobs 8 --clean-cache, one output root
PYTHONPATH=$PWD python tests/e2e/refactor_fidelity/run_matrix.py compare \
  --output-root /data/ycfeng/tmp/d31_13_option4/fid/out --baseline-label base --candidate-label cand
```

Expected: every case byte-identical in metrics and key intermediate outputs, because the matrix cases do not price collectives from measured summaries. Actual (`fidelity/compare.log`, `fidelity/comparison.json`): 77 of 77 compared, 77 identical, 0 mismatched, 0 failures on either side, predictor cache file names identical, `complete_comparison: true`. PASS.

The fidelity run used the option-4 files before the test-fixture fix in section 3. The fix touches only a unit-test file that the matrix does not execute.

## 5. ge09 coverage gap and per-group-payload summary rows

ge09 (G and E on frozen commit `f01277cf`, launched 10:46 UTC) stopped after about 7 minutes in both cases, before any metric. Both `/data/ycfeng/tmp/d31_ge09/<case>/run.log` end with:

```text
MeasuredCCOutOfRangeError: no measured coverage: key=('all_reduce', 'tp', 8, False), requested_bytes=8192, covered_range=(131072, 67117056)
```

The request comes from `dp_dummy_forward.start_dummy_forward`: an idle PREFILL engine runs a one-token dummy step, and native vLLM runs it eager because one eager DP rank makes every rank eager (`vllm/v1/worker/gpu/dp_utils.py:156-171`). The simulated step is correct. The balanced eager TP measurements start at 16 tokens; before option 4 the pooled curve held graph one-token points, so keying by graph mode exposed the gap.

Fix with the existing raw measurements (no GPU run). A TP group lies inside one DP rank, so in uneven eager scenarios the TP groups of a one-token DP rank all carry one row. Each group payload is a sample at its own size:

- `summarize` returns one row per group payload, with new column `group_rows`; timings, participating ranks, group list and last-entry median use only that payload's groups; byte columns scale linearly from the largest rank and raise `ValueError` otherwise. `forward_totals` counts the slowest payload of a call.
- `MeasuredCCBackend` keeps uneven TP rows as samples; uneven EP rows stay holdouts; DP keys are unchanged.

Commands:

```bash
# per case, raw inputs copied unchanged into resummarize_payload/<case>
PYTHONPATH=$PWD /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python \
  -m frontier.profiling.collectives.vllm_collective_benchmark --resummarize /data/ycfeng/tmp/d31_13_option4/resummarize_payload/<case>
# curve dumps: evidence/d31_13_option4/compare_prices.py dump, then a direct point diff (resummarize_payload/curve_diff.txt)
PYTHONPATH=$PWD /data/ycfeng/envs/frontier-py310/bin/python -B -m pytest -q -p no:cacheprovider \
  tests/unit/test_collective_benchmark_helpers.py tests/unit/test_measured_cc_backend.py \
  tests/unit/test_step5_moe_curves_runtime.py tests/unit/test_comm_operator_families.py
```

Evidence (all under `/data/ycfeng/tmp/d31_13_option4/resummarize_payload/`):

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| One-row eager TP8 groups, last-entry median | close to graph one token (4.63 µs) and below eager 16 tokens (8.01 µs) | H200 DP4 4.89 µs (510 samples, per-row 4.80–4.95), DP2 4.89 µs (75); H800 5.32 / 5.31 µs | PASS |
| Uneven largest groups vs balanced rows at the same size | equal under "same payload, same cost" | within 0.35% (DP4) and 0.15% (DP2) | PASS |
| H200 curve diff (`curve_diff.txt`) | only the eager TP curve changes | only `('all_reduce','tp',8,False)`: new point 8192 B = 4.8896 µs; nine existing points move by at most 0.35% (DP4) and 0.12% (DP2); graph TP, DP and all_gather curves unchanged | PASS |
| Lookup at 1/2/8/16 tokens, eager TP8 (`lookup_check.txt`) | no out-of-range error, increasing | DP4 4.89 / 5.532 / 7.082 / 8.013 µs; DP2 4.89 / 5.533 / 7.086 / 8.019 µs | PASS |
| `forward_totals.csv` (diagnostic, `forward_totals_diff.txt`) | balanced scenarios unchanged | balanced unchanged; uneven scenarios lower by at most 0.07% (H200), 0.51% (H800 DP2) | PASS |
| Unit, the four files in the command above (after the final docstring edit) | all pass | 186 passed (`unit_related_final.log`) | PASS |
| Unit, files that read summaries or the measured backend | no failures | 435 passed, 142 skipped for missing `torch` (`unit_consumers.log`) | PASS |

Static coverage for the rerun: capture sizes 1–256 give graph TP requests of at most 2 MiB, inside the graph curve (8192, 4194304); eager requests reach 8192 tokens (67108864 bytes), inside (8192, 67117056); DP curve ranges are those ge08 ran with.

| Summary | sha256 (payload rows) |
| --- | --- |
| `h200_dgx/step5_tp8_dp4` | `89eaf12eb443ac26ccf4f822e1d9886d2bd869bd677163864d071f0a76f7bf62` |
| `h200_dgx/step5_tp8_dp2` | `a26b27439865790c2ea50482816ad4f1edd1723fe9d65109a751387564f7552e` |
| `h800_dgx/step5_tp8_dp4` | `2f991b26ad7cd68e2bbe07a0e14df4243bcf23b0c24dc1263809e68f18e2b607` |
| `h800_dgx/step5_tp8_dp2` | `9f8bd4b103445463b82993c289b8b78a457b41833e6663eadcd0b81f2d1a0295` |

The 77-case fidelity matrix was not rerun: none of its cases selects the measured backend, and section 4 showed it identical for option 4.

## 6. ge10 G/E reruns

Source: frozen detached worktree `/data/ycfeng/Frontier/.worktrees/step5-d31-13-payload` at `e7544abe` (clean). Script `evidence/d31_13_option4/run_ge10.sh`, launched 2026-11-03 11:21 UTC, CPU only, no automatic retry. Inputs as ge08: `options05/predictor_options_<case>_host.json`, merged04 MoE inputs, balanced routing, measured collectives. Python `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`. The runtime source differs from ge08's `604385e0` only by option 4 and the payload rows.

| Case | Exit | Wall time | `MeasuredCCOutOfRangeError` | Metrics within 0.3 | Metrics within 0.1 | ge08 within 0.1 |
| --- | --- | --- | --- | --- | --- | --- |
| E `h200_32` | 0 | 16018 s (ge08 14297 s) | none | 14/14 | 12/14 | 14/14 |
| G `h200_64` | 0 | 20107 s (ge08 19436 s) | none | 14/14 | 2/14 | 2/14 |

Expected direction (plan): TPOT decreases, because TP graph and DP collective prices fell. Actual: TPOT mean falls 2.73 ms (E) and 2.99 ms (G), larger than the Q&A 2 estimate for G (1.2–1.8 ms), as the plan anticipated from the DP4 rows. Because Frontier was already below native, the relative errors grow: E TPOT mean −4.4% → −9.5%, G −11.5% → −16.4%. E now fails TPOT p50 (−10.5%) and E2E p50 (−10.3%) at 0.1.

Comparison tables (`evidence/d31_13_option4/compare_ge.py`; copies of the gate JSONs and summaries in `evidence/d31_13_option4/ge10/`):

E `h200_32`, native `d31_h200_32_sweep03_native_metrics.json`:

| Metric | Native | Old Frontier | Old rel. error | New Frontier | New rel. error | New - old (Frontier) | New <= 0.1 | New <= 0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ttft_ms.mean | 912.239 | 906.321 | -0.0065 | 917.727 | +0.0060 | +11.406 | PASS | PASS |
| ttft_ms.p50 | 918.346 | 906.513 | -0.0129 | 926.224 | +0.0086 | +19.711 | PASS | PASS |
| ttft_ms.p90 | 949.969 | 942.207 | -0.0082 | 949.037 | -0.0010 | +6.830 | PASS | PASS |
| ttft_ms.p95 | 957.382 | 950.306 | -0.0074 | 954.097 | -0.0034 | +3.792 | PASS | PASS |
| tpot_ms.mean | 53.303 | 50.964 | -0.0439 | 48.235 | -0.0951 | -2.729 | PASS | PASS |
| tpot_ms.p50 | 54.815 | 51.912 | -0.0530 | 49.070 | -0.1048 | -2.842 | FAIL | PASS |
| tpot_ms.p90 | 55.233 | 52.749 | -0.0450 | 50.009 | -0.0946 | -2.740 | PASS | PASS |
| tpot_ms.p95 | 55.262 | 52.751 | -0.0454 | 50.028 | -0.0947 | -2.724 | PASS | PASS |
| e2e_ms.mean | 55440.751 | 53042.309 | -0.0433 | 50261.832 | -0.0934 | -2780.477 | PASS | PASS |
| e2e_ms.p50 | 56990.025 | 54017.520 | -0.0522 | 51138.253 | -0.1027 | -2879.267 | FAIL | PASS |
| e2e_ms.p90 | 57432.651 | 54856.027 | -0.0449 | 52091.289 | -0.0930 | -2764.738 | PASS | PASS |
| e2e_ms.p95 | 57455.466 | 54872.379 | -0.0450 | 52103.325 | -0.0932 | -2769.054 | PASS | PASS |
| total_thpt_tokens_s | 5219.819 | 5245.374 | +0.0049 | 5325.596 | +0.0203 | +80.222 | PASS | PASS |
| output_thpt_tokens_s | 745.688 | 749.339 | +0.0049 | 760.799 | +0.0203 | +11.460 | PASS | PASS |

New: 12/14 metrics within 0.1, 14/14 within 0.3.

G `h200_64`, native `d31_h200_64_sweep02_native_metrics.json`:

| Metric | Native | Old Frontier | Old rel. error | New Frontier | New rel. error | New - old (Frontier) | New <= 0.1 | New <= 0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ttft_ms.mean | 1179.878 | 1036.101 | -0.1219 | 1021.910 | -0.1339 | -14.190 | FAIL | PASS |
| ttft_ms.p50 | 1184.370 | 1049.872 | -0.1136 | 1037.172 | -0.1243 | -12.700 | FAIL | PASS |
| ttft_ms.p90 | 1341.272 | 1078.938 | -0.1956 | 1068.044 | -0.2037 | -10.894 | FAIL | PASS |
| ttft_ms.p95 | 1366.969 | 1083.292 | -0.2075 | 1077.479 | -0.2118 | -5.813 | FAIL | PASS |
| tpot_ms.mean | 61.258 | 54.211 | -0.1150 | 51.225 | -0.1638 | -2.986 | FAIL | PASS |
| tpot_ms.p50 | 62.443 | 55.702 | -0.1080 | 52.871 | -0.1533 | -2.831 | FAIL | PASS |
| tpot_ms.p90 | 63.482 | 56.337 | -0.1126 | 53.158 | -0.1626 | -3.179 | FAIL | PASS |
| tpot_ms.p95 | 63.750 | 56.346 | -0.1161 | 53.160 | -0.1661 | -3.186 | FAIL | PASS |
| e2e_ms.mean | 63847.022 | 56493.914 | -0.1152 | 53424.705 | -0.1632 | -3069.209 | FAIL | PASS |
| e2e_ms.p50 | 65074.753 | 58056.594 | -0.1078 | 55121.898 | -0.1529 | -2934.696 | FAIL | PASS |
| e2e_ms.p90 | 66161.653 | 58685.829 | -0.1130 | 55421.653 | -0.1623 | -3264.176 | FAIL | PASS |
| e2e_ms.p95 | 66354.582 | 58706.786 | -0.1153 | 55436.972 | -0.1645 | -3269.813 | FAIL | PASS |
| total_thpt_tokens_s | 4994.473 | 5190.738 | +0.0393 | 5266.441 | +0.0545 | +75.703 | PASS | PASS |
| output_thpt_tokens_s | 713.496 | 741.534 | +0.0393 | 752.349 | +0.0545 | +10.815 | PASS | PASS |

New: 2/14 metrics within 0.1, 14/14 within 0.3.

Reading (rewritten after review `codex-review-5e55d340-…` finding F001; the budget comes from `test_report_2026-11-03_post_option4_budget.md`, sections 3–7). The earlier reading added the follow-up-3 dispatch residuals, the follow-up-2 non-MoE gap and the price decrease as separate terms. Those intervals overlap: the follow-up-3 split lies inside the dispatch block, and the price decrease is already part of the current-price budget. That reading also left out the expert-plus-combine block. It is replaced by one partition per decode step that does not overlap.

Observation: at the fixed padded-16 decode footprint, option 4 lowers the collective prices of one G decode step by 3.311616 ms (TP all-reduce −1.248154, dispatch −0.665318, combine −1.398144). The ge10 decode curve reproduces each term within 7.09e-9 ms. G's full-workload TPOT mean fell by 2.986 ms. The two numbers measure different things (one fixed step versus the workload mean), and no causal split between them is claimed.

Device-body budget at current prices, ms per decode step, native minus Frontier (positive means Frontier is shorter), for the two traced native G windows:

| Block | t036 vs Frontier 9 requests | t048 vs Frontier 13 requests |
| --- | --- | --- |
| Non-MoE classes | +2.842891 | +2.737585 |
| Dispatch block, including the idle before it | +5.362151 | +6.369530 |
| Expert phase plus combine (one block) | +2.664083 | +3.551979 |
| Native tail after the last collective | +0.106127 | +0.103647 |
| Frontier stage terms with no native match | −0.004692 | −0.004692 |
| Total | +10.970560 | +12.758048 |

Each item of that budget is assigned to exactly one category:

| Category | t036/9 | t048/13 |
| --- | --- | --- |
| (a) Residual under YC's principle: TP exit skew, layer-0 pause, dispatch rare stalls, rail/peer wait, layer-0 arrival and preceding idle, combine critical-rail excess | +6.192106 | +7.497712 |
| (b) Native benchmark difference: position routing kernels (+0.724218) and their kernel gaps (+0.416117) | +1.140335 | +1.140335 |
| (c) Confirmed payload- or configuration-determined price error | 0 | 0 |
| Unresolved: dispatch and combine transport, attention timing basis, FP8 dispatch quantization ownership, small non-MoE operators, routing class beyond the position-routing allocation, gap proxy, logits/embedding/tail ownership, expert remainder, matched TP reductions, unmatched Frontier stage terms | +3.638119 | +4.120001 |

Inference: no item has an established price error, so the current evidence supports no price change. The expert-phase peer wait (2.49/3.23 ms) is not added, because Frontier's routed maximum already covers slow expert lanes. The FP8 dispatch quantization (0.20 ms) is not a confirmed omission, because the grouped-MoE profile includes local quantization. The two-window body budget is not forced to equal the workload-wide G TPOT gap (10.034 ms); the full workload also covers host, input, output and scheduling intervals at other loads. No DP4 window gap is transferred to E (DP2). E's TPOT mean (−9.5%) passes; E fails TPOT p50 and E2E p50.

The formal gates are unchanged: E 12/14 and G 2/14 within 0.1. TTFT moves by +11 ms (E) and −14 ms (G); the G TTFT gap is the PREFILL device backlog recorded in D31.13 and is not addressed by this change.

## Verification limits

- The price table compares curve points, not simulated steps. The step-level effect is measured by the G/E reruns in section 6.
- H800 summaries were regenerated with the same rule and hash-checked, but no H800 price table or H800 E2E rerun was made.
- Section 5 ran only the unit files that use the changed functions or summaries, not the full unit suite.
- Section 6 compares one Frontier run per case with the recorded native readings. Its budget covers two traced native G windows and the Frontier decode curve at 9 and 13 requests; it is not a workload-wide decomposition of the G TPOT gap, and its category assignment is an inference from source ownership, not a new measurement.
