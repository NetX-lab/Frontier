# Test report: option 4, last-entry collective prices (D31.13)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-03 | CPU checks: regenerated summaries, old-vs-new price table, unit suite, fidelity matrix. |
| 2026-11-03 | Unit results with the graph-mode fixture fix; fidelity 77/77 identical. |
| 2026-11-03 | Section 5: ge09 coverage gap and the per-group-payload summary rows. |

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

## Verification limits

- The price table compares curve points, not simulated steps. The step-level effect is measured by the G/E reruns, recorded in a later section of this report.
- H800 summaries were regenerated with the same rule and hash-checked, but no H800 price table or H800 E2E rerun was made.
- Section 5 ran only the unit files that use the changed functions or summaries, not the full unit suite.
