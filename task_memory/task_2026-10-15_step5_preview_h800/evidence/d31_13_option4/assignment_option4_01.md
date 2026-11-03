# Task: price measured collectives from the last rank to enter, and key TP all-reduce prices by CUDA graph mode

## Goal

Frontier's measured collective backend (`frontier/cc_backend/backends/measured_cc_backend.py`) prices collectives from `summary.csv` rows written by `frontier/profiling/collectives/vllm_collective_benchmark.py`. Two defects make the price depend on the benchmark rather than on the payload:

1. **Statistic.** `summarize()` takes `median_us` over repeats of `critical_path()`, the longest rank of each repeat. The one-shot all-reduce kernel waits on the GPU until every peer has arrived, so the longest rank's time is the transfer plus the entry difference between the benchmark's processes. On the raw H200 DP2 data, for every TP all-reduce size from b1 to b512, the longest rank is 1.8–3.8 µs above the shortest (b16: 11.35 vs 7.67 µs). The difference does not grow with data size, so it comes from the benchmark's launch skew. For DP dispatch and combine it is about 1–4 µs per call. The shortest rank in a collective group is the last one to enter, and it does not wait for peers.
2. **Graph mode.** Non-DP curves are keyed by `(op, group, group_size)`, so eager and CUDA-graph TP all-reduce rows are pooled into one median. DP curves are already keyed by `cuda_graph`.

Expected behavior after the change:

- The benchmark summary has a new column, proposed name `last_entry_median_us`. It is computed per repeat: for each collective group in `group_ranks`, take the shortest participating rank's per-call time, which is the last rank to enter. Then take the median over all (group, repeat) samples. Every group is an equal sample of the same payload. Do not take the maximum over groups; that would reintroduce the slowest-of-N effect we chose not to model. Keep `median_us` and the other critical-path columns unchanged as diagnostics.
- The two checked-in H200 summaries are regenerated from their raw runs with this column added:
  - `data/profiling/network/h200_dgx/step5_tp8_dp2/summary.csv`
  - `data/profiling/network/h200_dgx/step5_tp8_dp4/summary.csv`
  Every pre-existing column of every row must stay string-identical to the committed file, in the same row order.
- `MeasuredCCBackend` prices every curve, DP and non-DP, from the new column. A summary without the column fails with a clear message that names the missing column. The old `median_us` path is removed, not kept as an alternative.
- Non-DP curves are keyed by CUDA graph mode as well, so TP all-reduce graph rows price graph batches and eager rows price eager batches.
- `predict_allreduce` on `BaseCCBackend` and every backend takes the batch's graph mode, proposed as a required keyword `cuda_graph: bool`. Backends without graph-specific data accept it and keep their current prices. Every caller passes the batch's actual graph mode from the decision Frontier already makes for that batch. Do not add a second graph decision. Candidate sources: `batch.dp_forward_shape.cuda_graph` (used by the DP dispatch at `frontier/execution_time_predictor/moe_operator_times.py:363-402`), `batch.get_decode_cuda_graph_runtime_mode()`, and `_get_decode_cuda_graph_runtime_mode()` in `sklearn_execution_time_predictor.py`. Known callers: `sklearn_execution_time_predictor.py` around lines 6199 and 8116 (`predict_allreduce_time`, whose own callers then need the mode), and `moe_operator_times.py:704`. Find the rest yourself, including docstring examples (`frontier/cc_backend/__init__.py`, `frontier/profiling/README.md`).
- The benchmark's Vidur-format `all_reduce.csv` writer prices from the new statistic as well, so all price outputs of the benchmark use one statistic. `forward_totals.csv` may stay on the critical path as a diagnostic.

## Approach and decisions already made

- The user approved this scheme on 2026-11-03: the new summary column, `cuda_graph` on `predict_allreduce`, and TP curves keyed by graph mode. No skew term or correction factor is added anywhere. Background: `task_memory/task_2026-10-15_step5_preview_h800/requirements.md` (last two follow-ups) and `progress.md` (section "Q&A 2 after follow-up 3").
- Modeling principle from the user: collectives with the same payload cost the same on every rank. Do not add per-rank, per-rail or per-engine terms.
- Raw inputs, read only. Each run has `measurements.jsonl`, `kernels.jsonl`, `summary.csv` and `plan.json` under `artifacts/collectives/`:
  - DP2: `/data/ycfeng/tmp/step5_d31_comm_20261026/downloads/d31_h200_s2_20261026_01/artifacts/collectives/`
  - DP4: `/data/ycfeng/tmp/step5_d31_comm_20261026/downloads/d31_h200_s1_20261026_01/artifacts/collectives/`
  The downloaded `summary.csv` files have the same sha256 as the committed ones (DP2 `96d5d282…`, DP4 `9df50758…`).
- Regenerate through the benchmark module's own summary code (`summarize()` plus whatever merges kernel names). If the module has no way to rebuild summaries from an existing output directory, add the smallest entry point that reuses that code. Do not write a separate re-implementation.
- Only two non-DP device ops appear in these summaries: TP `all_reduce` (both graph modes) and `logits_all_gather` (already skipped by the loader). Do not widen the other `predict_*` signatures. State how non-DP rows of other ops are keyed and looked up after your change.
- `sklearn_execution_time_predictor.py` is far above the 2,000-line guideline. Make only the edits the parameter needs there.
- Diagnostic reference, not an acceptance value. An earlier script took, per repeat, the maximum over groups of the in-group shortest rank. It gave TP all-reduce graph b8 9.48 → 6.01 µs and b16 11.35 → 7.67 µs on DP2. The pooled median should be at or slightly below those.

## Scope and context

- Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`, branch `feat/step5-preview`, HEAD `f1b67cc3`.
- Writable paths: `frontier/cc_backend/`, `frontier/execution_time_predictor/`, `frontier/profiling/`, `data/profiling/network/h200_dgx/step5_tp8_dp2/`, `data/profiling/network/h200_dgx/step5_tp8_dp4/`, `tests/unit/`, `tests/integration/`, `docs/`, and `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_13_option4/` (for your check outputs).
- Preserve existing work: the untracked `tests/integration/step5_pd/attention_census.py`, `.pi/`, `.cortexkit/` and the modified files under `task_memory/task_2026-10-22_step5_position_routing/` are not yours. Leave them unchanged. Leave Git (staging and commits), `requirements.md`, `plan.md` and `progress.md` to the lead.
- Not authorized: GPU or cloud operations, package installs, and deleting or moving files outside the writable paths.
- Environment: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` with `PYTHONPATH=$PWD` and `PYTHONDONTWRITEBYTECODE=1`. Some unit modules cannot be collected in this environment because they need `torch`, `matplotlib` or `aiohttp`. That is a known limitation. Run the modules that can be collected, and name the ones that cannot.

## Expected return

- Report in English.
- Changed paths and the behavior change in each.
- Regeneration evidence:
  - the exact command;
  - the per-column identity check of the old columns against the committed files (row count and mismatches; mismatches must be 0);
  - sha256 of the new files.
- A table, for DP2 and DP4, of the rows the G and E simulations use:
  - TP all-reduce graph rows at b1–b256, plus eager rows at the prefill sizes present;
  - DP dispatch FP8 and BF16 rows and combine rows at the graph-decode sizes.
  For each row give the old `median_us`, the new value, the difference, and the per-pass coefficient of variation of the new statistic over its (group, repeat) samples. Write the table to the evidence directory as CSV and summarize it in the report.
- Checks you ran, with expected and actual results: measured-backend tests, benchmark tests, CC backend tests and any predictor tests touching `predict_allreduce`. Add focused tests for the new statistic, the graph-mode key, the missing-column error, and a caller passing the batch's graph mode.
- Any decision you could not settle within these constraints, with evidence and a recommendation.
