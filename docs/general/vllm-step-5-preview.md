# vLLM step-5-preview

`--vllm_version step-5-preview` simulates the vLLM fork in the official image `vllm/vllm-openai:step-5-preview`, pinned to the linux/amd64 manifest `sha256:69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20`. Its `vllm.__version__` is `0.1.dev22912+g8224bb82f`; the full build revision is unknown. [Step-5-Preview development status](step5-preview.md) describes the model, the native runs and the calibration state.

`frontier/config/vllm_versions.py` is the authority for the version's behavior and settings. This page summarizes them, lists the measured data that the repository holds for the version, and states the limits of that data.

## Behavior and settings

The fork follows the v0.28.0 line. It shares the DP placement, the NIXL read completion and every setting with [`v0.28.0`](vllm-v0.28.0.md), including the `full_and_piecewise` graph-mode default and the explicit `--decode_cuda_graph_mode none` that speculative decoding needs.

Only the capture sizes differ. Without a given `--cudagraph_capture_sizes` list, the sizes are the v0.28.0 sizes plus the widths of uniform decode batches. With speculative tokens, these widths are the request-count grid times the decode query length `1 + spec tokens`, up to `min(max_num_seqs * (1 + spec tokens) * 2, 512)`. Without speculative tokens, the added width is `max_num_seqs` when it is at most 512. Widths above `max_num_batched_tokens` are dropped. A given list is treated as under v0.28.0.

## Measured data in the repository

Everything sits under `data/profiling/vllm/step-5-preview/`. There are no compute tables and no CPU-overhead tables.

| File | Content |
| --- | --- |
| `network/h200_dgx/summary.csv` | 3,804 rows from jobs `exp-1027-004502-180474` and `exp-1027-004515-758552` |
| `network/h800_dgx/summary.csv` | 3,564 rows from jobs `exp-1020-231603-464478` and `exp-1020-231652-314949` |
| `network/h200_dgx/stepfun-ai/Step-5-Preview/nixl_read_cost.json` | measured NIXL read times, schema `nixl_read_cost.v2`, two entries: TP 8, DP 2, EP 16, PP 1 and TP 8, DP 4, EP 32, PP 1 |

Both summaries hold graph and eager rows of all-gather, all-reduce, variable all-gather, CPU all-reduce and variable reduce-scatter, for DP and TP groups of 2, 4 and 8. `--cc_backend_config_type measured` reads them ([Measured collective communication](measured-communication.md)). `--kv_cache_transfer_config_type measured` reads the NIXL table ([Measured NIXL read input](step5-measured-nixl.md)). Each file has a provenance JSON beside it.

## Reference cases

`tests/fixtures/vllm_versions/step-5-preview/reference_cases.json` holds six cases taken from `feat/step5-preview` at `efaa67f0`. `tests/e2e/refactor_fidelity/run_references.py` runs them on the source branch and on this tree and compares the outputs.

| Case | What it runs |
| --- | --- |
| `step5_pdd_single_offline`, `step5_pdd_single_online` | sequential PDD with one 4,105-token prompt |
| `step5_pdd_placement_offline`, `step5_pdd_placement_online` | sequential PDD of 17 requests under the vLLM DP placement |
| `step5_workload_h200_32` | the H200 P32/D32 workload of 128 canonical requests with analytical collectives |
| `step5_workload_h200_32_measured_collectives` | the same with measured collectives from the H200 summary |

Every case uses dummy timing. The cases check structure and lifecycle against the source branch; they are not calibration evidence. The two workload cases take about 42 minutes each.

## Limits

- There are no compute tables. A run outside dummy timing mode needs Step operator tables that the user profiles; startup lists each missing table with the command that produces it. The measured whole-step tables of the native runs do not price steps ([ADR 0002](../adr/0002-operator-costs-not-measured-step-tables.md)).
- There are no CPU-overhead tables, so host time is not modeled.
- The host time of the KV block reset is not modeled on this tree. It stays on `feat/step5-preview`, where it is about 10% of TPOT and 4% to 5% of TTFT. Without it, the Step branch's h200_32 TPOT was 13.9% below the native run.
- At DP 4, a native engine without work queues dummy steps ahead of the GPU, and a new prefill waits behind them for about 180 ms on average. Frontier finishes each dummy step before the engine's next pass, so a prefill never waits behind them. On the Step branch the remaining TTFT error at h200_64 was -8.0% for the mean and -14.2% for p95.
- The NIXL table covers H200 with TP 8 and DP 2 or DP 4 only. Another setup or prompt length stops the run with the covered entries listed.
- The collective summaries cover DP and TP groups of 2, 4 and 8. A group size without rows, or a payload outside a curve's measured byte range, stops the run with `MeasuredCCOutOfRangeError`; there is no extrapolation.
- Dynamic speculative decoding tiers are out of scope for the capture sizes.
- As under `v0.28.0`, the number of batches in flight is the replica scheduler input `max_concurrent_batches`. The two Step workload cases give both roles two batches.
