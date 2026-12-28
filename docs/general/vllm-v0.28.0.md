# vLLM v0.28.0

`--vllm_version v0.28.0` simulates the vLLM v0.28.0 engine that the DeepSeek-V4-Flash work used. The native reference is vLLM `0.28.0` built from source commit `2cf0a6915ce544dc493a0990f2ea38d81601128a`. [DeepSeek-V4-Flash development status](glm53-dsv4-vllm028.md) describes the model scope, the native runs and the calibration state.

`frontier/config/vllm_versions.py` is the authority for the version's behavior and settings. This page summarizes them, lists the measured data that the repository holds for the version, and states the limits of that data.

## Behavior and settings

| Component or setting | Under `v0.28.0` |
| --- | --- |
| DP placement of `VllmLoadBalancingClusterScheduler` | Scores each lane as `max(client_count * in_flight, waiting + running) + waiting * 6 * max(0, kv_usage - 0.5)` and picks the lowest score. The scan starts one lane later for each request, so ties rotate. A request keeps its lane until its terminal output, and each placement adds `client_count` to the lane's waiting count until the next load snapshot. |
| CUDA Graph capture sizes | The initial grid uses `--cudagraph_capture_sizes`, deduplicated, cut at `max_num_batched_tokens` and sorted. Without a list, the sizes are 1, 2, 4, then steps of 8 below 256 and steps of 16 from 256, up to `min(max_num_seqs * (1 + spec tokens) * 2, 512, max_num_batched_tokens)`. `max_num_batched_tokens` is added when it is within that ceiling. For speculative `FULL` graphs, the V1 runner rounds sizes up to multiples of `1 + spec tokens` and keeps those within the grid maximum. If none fit, it uses `1 + spec tokens` itself; startup fails if that width exceeds the maximum. |
| NIXL read completion | Each read goes through DECODE engine steps. The lane's next schedule pass claims the reserved request, the stage-0 worker posts it at the launch instant and polls at the end of host launch. The finding output reports it on consumption, in issue order. An ordinary zero-token output posts and polls at one instant; synthetic dummy passes do neither. |
| DP finish check | A MoE replica with attention DP above 1 runs its DP engines in waves. After every 32nd step of a wave, the engines wait in an all-reduce over the DP group, which ends the wave once no engine has unfinished requests. |
| Collective scaling factors | None declared: every collective keeps its predicted time unless `collective_scaling_factors` is given ([CLI guide](../cli/README.md)). |
| `--decode_cuda_graph_mode` | Default `full_and_piecewise` for co-location and PDD, where the mode applies. Allowed: `none`, `full_decode_only`, `piecewise`, `full_and_piecewise`. For models served by V2, `full_and_piecewise` is the V2 runner's graph manager, synchronized across DP lanes. |
| `kv_connector` | Default `none`. Allowed: `none`, `p2p_nccl`, `nixl`. A connector other than `none` requires `pd-disaggregation`. |
| `--replica_config_moe_all2all_backend` | Unset, which gives the EP all-to-all dispatch, or `allgather_reducescatter`. |

Two consequences of the graph-mode default:

- Pass `--decode_cuda_graph_mode none` for speculative decoding unless using `--allow_spec_decode_cuda_graph_diagnostic` to compare graph modes.
- DeepSeek-V4 stops when `full_and_piecewise` meets speculative decoding.

With `allgather_reducescatter`, MoE dispatch is sequence parallel when the model keeps a full shared-expert copy on each rank (DeepSeek-V4) and the replica runs PP 1 with attention TP > 1, DP > 1 and EP > 1. In that case the attention TP ranks split their DP lane's tokens and gather and scatter them across TP x DP. Otherwise whole DP-lane token sets are gathered and scattered across attention DP, except that DeepSeek-V4 outside that case stops the run.

Upstream vLLM enabled cross-DP `min(cudagraph_mode)` and DP token-padding forward-start agreement by default in `v0.13.0` (PR `#30173`, commit `56037dfa2fc1`), and began rolling out Model Runner V2 by default for allowlisted MoE models in `v0.24.0`. Frontier enables forward-start agreement for every spec whose upstream version is `>= 0.13.0` (`VllmSimulatorSpec.uses_forward_start_agreement`), including `v0.28.0`. Native runner selection is per model, platform and speculative method (`vllm/config/vllm.py:68–80,614–665,691–711`). Both runners block on the DP exchange before the connector and forward:

- V1 prepares inputs first, agrees on the lowest graph mode and, for a graph, the largest locally padded width, then dispatches again within that mode (`vllm/v1/worker/gpu_model_runner.py:4055,4129,4289,4371,4390,4560`; `vllm/v1/worker/dp_utils.py:104,173`).
- V2 updates requests, agrees on the lowest mode, maximum token count, matching uniform token count and maximum query length if all ranks supply one. An eager vote keeps each lane at its local count. Otherwise each lane dispatches again using its own request count and the agreed widths; the shared token bucket can select a different capture mode from a local vote. Input preparation and the connector follow (`vllm/v1/worker/gpu/model_runner.py:1408,1423,1456,1477,1634,1655`; `vllm/v1/worker/gpu/dp_utils.py:16,98`). V2 excludes still-prefilling rows from uniform decode.

## Measured data in the repository

Everything sits under `data/profiling/vllm/v0.28.0/`.

Compute tables, `compute/<device>/<org>/<model>/`:

| Device | Model | Tables | Coverage |
| --- | --- | --- | --- |
| `h200` | `deepseek-ai/DeepSeek-V4-Flash` | kernel-only tables: graph-replay attention, linear op and MoE | attention TP 8 under `FULL_AND_PIECEWISE` with sparse MLA and fp8 KV, in decode, prefill, dummy and first-tail phases; linear op TP 1, 8, eager; MoE TP 1, EP 16, 32, eager; 256 experts |

`other_overhead/h200/deepseek-ai/DeepSeek-V4-Flash/` holds `kernel_gap.csv` and three device operator tables: `kv_cache_blocks_kernel_only.csv`, `input_preparation_kernel_only.csv`, and `sampling_kernel_only.csv`. A measured DeepSeek-V4 run requires all three operator tables at startup.

Collective tables, `network/<network_device>/`, read by `--cc_backend_config_type measured` ([Measured collective communication](measured-communication.md)):

| File | Rows | Coverage |
| --- | --- | --- |
| `h200_dgx/summary.csv` | 384 | graph and eager; all-gather, all-reduce, variable all-gather and reduce-scatter, and the sequence-parallel all-gather and reduce-scatter; TP and EP groups of 8, 16 and 32 |
| `h800_dgx/summary.csv` | 971 | graph and eager; the same operations without the sequence-parallel pair, plus CPU all-reduce and reduce-scatter; DP, EP and TP groups of 4, 8 and 32 |
| `h800_dgx/nixl_summary.csv` | 186 | NIXL read measurements. They are the evidence for the analytical NIXL values below; the simulator does not read this file. |

Each summary has a provenance JSON beside it.

### Provenance and admission

- Every checked-in file currently under `data/profiling/vllm/v0.28.0/` belongs to the closed **Route 2** historical inventory frozen in [`data/profiling/vllm/historical_allowlist.json`](../../data/profiling/vllm/historical_allowlist.json) (`frontier/provenance/allowlist.py`). Route 2 never auto-expands: modified, relocated, or unlisted CSV/JSON files fail closed unless admitted by an audited record in `amendments[]`.
- Newly collected or offline-reduced tables for `v0.28.0` use **Route 1** runtime-owned `provenance.v2` staged generations (`generations/<producer_family>/<gen_id>/manifest.json` and `current.<producer_family>`).
- Under DeepSeek-V4 `full_decode_only` graph mode, an optional `dsa_full_dummy.json` sibling (`dsa_full_dummy.v1`) is admitted only as an externally qualified Route 1 input bound to its reviewed `.admission.json` receipt and evidence digests, not as an unverified Route 2 table.

## Reference cases

`tests/fixtures/vllm_versions/v0.28.0/reference_cases.json` holds six cases pinned to `feat/glm53-dsv4-vllm028` at `00d7e15a`. `tests/e2e/refactor_fidelity/run_references.py` runs them on the source branch and on this tree and compares the outputs.

| Case | What it runs |
| --- | --- |
| `dsv4_colocation_offline_dp4`, `dsv4_colocation_online_dp4` | DeepSeek-V4-Flash co-location with sparse MLA, fp8 KV and attention DP 4 |
| `dsv4_colocation_online_piecewise` | the same with piecewise decode CUDA graphs and online arrivals |
| `dsv4_colocation_offline_full_decode_only` | the same with full decode-only CUDA graphs |
| `dsv4_pdd_offline_engine_step`, `dsv4_pdd_online_engine_step` | DeepSeek-V4-Flash sequential PDD with NIXL `engine_step` read completion |

Every case uses dummy timing. The cases check structure and lifecycle against the source branch; they are not calibration evidence.

## Limits

- There are no CPU-overhead tables. DeepSeek-V4 prices host time as zero and does not read them, so their absence gives no warning. A CPU-overhead table that is present stops a measured DeepSeek-V4 run unless `--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling` is passed.
- There is no measured NIXL table, so `--kv_cache_transfer_config_type measured` stops at the first transfer under this version. Use the analytical transfer with `kv_connector nixl` and explicit values. The two DeepSeek-V4 PDD reference cases pass 126.2 Gbps and 0.0647 ms, as [Measured collective communication](measured-communication.md) describes.
- In `h200_dgx/summary.csv` the eager TP all-reduce is measured at 8,192 B and 50,331,648 B only. The measured backend interpolates on the log-log line between the two points, which prices the sizes between them high. In DeepSeek-V4 this all-reduce runs once per step, and the excess stays below 0.3% of an eager step. The graph rows of that file cover seven sizes, and the H800 eager curve has twelve.
- A group size without rows, or a payload outside a curve's measured byte range, stops a measured-collective run with `MeasuredCCOutOfRangeError`; there is no extrapolation.
- The initial grid omits `max_cudagraph_capture_size`, interactivity performance mode and compilation sequence parallelism. These limits apply before V1 rounds speculative `FULL` sizes to multiples of `1 + spec tokens`.
- vLLM derives the number of batches in flight from async scheduling, which v0.28.0 turns on by default. Frontier takes it as the replica scheduler input `async_scheduling`, which is off by default and covers only some scheduler configurations (see `docs/cli/README.md`).
- **Known deviation (`collective_sim_h800_calibration`)**: Cross-server H800 `collective_sim` (`--collective_sim_cc_backend_config_scenario_profile h800_rail --collective_sim_cc_backend_config_nchannels 16`) achieves `833/990` (`84.14%`, `157` misses) within 20% overall across `v0.28.0` (`216` cross-server rows) and `step-5-preview` (`774` cross-server rows). Historical evaluation under the original split (matching `h800_service.py` at `bf66ae09`): Fit `500/573` (`87.26%`), Held-out `333/417` (`79.86%`), uneven EP32 ReduceScatter held-out median error `38.63%`. The de-leaked diagnostic split in `htsim_collective_error.py` is `588/402` (`123/93` on `v0.28.0`, `465/309` on `step-5-preview`, `0` scenario overlap; `h800_service.py` is not re-fitted). Further H800 calibration is paused by decision; see `docs/cli/README.md`.
