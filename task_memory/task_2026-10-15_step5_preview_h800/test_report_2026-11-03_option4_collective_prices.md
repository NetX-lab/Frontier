# Test report: option 4, last-entry collective prices (D31.13)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-03 | CPU checks: regenerated summaries, old-vs-new price table, unit suite, fidelity matrix. |
| 2026-11-03 | Unit results with the graph-mode fixture fix; fidelity 77/77 identical. |

## Scope

YC adopted option 4 (Q&A 3 in `requirements.md`):

- Every measured collective is priced from `last_entry_median_us`. For each repeat and each collective group, the benchmark takes the duration of the shortest participating rank, which is the rank that entered last and did not wait for peers. Only groups at the largest per-group row count (`max(shard_rows)`) are pooled, then the median is taken over repeats.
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

## Verification limits

- The price table compares curve points, not simulated steps. The step-level effect is measured by the G/E reruns, recorded in a later section of this report.
- H800 summaries were regenerated with the same rule and hash-checked, but no H800 price table or H800 E2E rerun was made.
