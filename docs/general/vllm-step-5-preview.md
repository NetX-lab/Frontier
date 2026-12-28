# vLLM step-5-preview

`--vllm_version step-5-preview` simulates the vLLM fork in the official image `vllm/vllm-openai:step-5-preview`, pinned to the linux/amd64 manifest `sha256:69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20`. Its `vllm.__version__` is `0.1.dev22912+g8224bb82f`; the full build revision is unknown.

`frontier/config/vllm_versions.py` is the authority for the version's behavior and settings. This page summarizes them, lists the measured data that the repository holds for the version, and states the limits of that data.

## Behavior and settings

The fork follows the v0.28.0 line. Because its `setuptools_scm` `installed_version` (`0.1.dev22912+g8224bb82f`) does not carry the upstream release number, `VllmSimulatorSpec` declares `upstream_version="0.28.0"` so `uses_forward_start_agreement` (`>= 0.13.0`, upstream PR `#30173`) stays active while `installed_version` remains unchanged for native profiler checks. It shares the DP placement, the NIXL read completion and every setting with [`v0.28.0`](vllm-v0.28.0.md), including the `full_and_piecewise` graph-mode default and the explicit `--decode_cuda_graph_mode none` that speculative decoding needs.

The default runner is V2 (`vllm/config/vllm.py:704–741`). Its blocking DP exchange agrees on the same four quantities as upstream V2: the lowest mode, largest token count, a common uniform width and the maximum query length when present on all lanes. Eager lanes keep their own counts. The runner updates requests, dispatches and synchronizes, prepares inputs, then enters the connector (`vllm/v1/worker/gpu/model_runner.py:1746,1763,1810,1839,2030,2055`; `vllm/v1/worker/gpu/dp_utils.py:44,213`). A one-token prompt extension with existing context can participate in uniform decode. Medusa uses V1: the worker prepares inputs, checks uniform query length and excludes prefilling rows, then coordinates locally padded widths and graph modes before entering the connector (`vllm/v1/worker/gpu_model_runner.py:3896,3989,4031,4280,4302,4475`; `vllm/v1/worker/dp_utils.py:122,190`).

A stage-0 forwarding output stores its asynchronous NIXL load arguments at launch and submits the READ immediately before polling at the end of host launch (`vllm/v1/worker/gpu/kv_connector.py:78–92,128–142`). A zero-token ordinary output runs both phases at one instant. The finding output reports the READ on consumption; synthetic dummy passes have no connector step.

Without a given `--cudagraph_capture_sizes` list, the sizes are the v0.28.0 sizes plus the widths of uniform decode batches. With speculative tokens, these widths are the request-count grid times the decode query length `1 + spec tokens`, up to `min(max_num_seqs * (1 + spec tokens) * 2, 512)`. Without speculative tokens, the added width is `max_num_seqs` when it is at most 512. Widths above `max_num_batched_tokens` are dropped. A given list is treated as under v0.28.0.

The engines of a DP group wait for the finish check after the first step of a wave and after every 16th step. `v0.28.0` checks after every 32nd step only.

The all-gather of the decode role's attention-DP MoE dispatch costs 1.05 times its predicted time (`decode_dp_allgather`), for rare long stalls and queue waits. `v0.28.0` declares no factor. A given `collective_scaling_factors` table replaces this default, and `{}` turns it off ([CLI guide](../cli/README.md)).

## Measured data in the repository

Everything sits under `data/profiling/vllm/step-5-preview/`. There are no compute tables and no CPU-overhead tables.

| File | Content |
| --- | --- |
| `network/h200_dgx/summary.csv` | 3,804 rows from jobs `exp-1027-004502-180474` and `exp-1027-004515-758552` |
| `network/h800_dgx/summary.csv` | 3,564 rows from jobs `exp-1020-231603-464478` and `exp-1020-231652-314949` |
| `network/h200_dgx/stepfun-ai/Step-5-Preview/nixl_read_cost.json` | measured NIXL read times, schema `nixl_read_cost.v2`, two entries: TP 8, DP 2, EP 16, PP 1 and TP 8, DP 4, EP 32, PP 1 |

Both summaries hold graph and eager rows. All-gather and all-reduce use TP groups of 8; variable all-gather, CPU all-reduce and variable reduce-scatter use DP groups of 2 and 4. `--cc_backend_config_type measured` reads them ([Measured collective communication](measured-communication.md)). `--kv_cache_transfer_config_type measured` reads the NIXL table ([Measured NIXL read input](step5-measured-nixl.md)). Each file has a provenance JSON beside it.

### Provenance and admission

- The checked-in `network/h200_dgx/summary.csv`, `network/h800_dgx/summary.csv`, `nixl_read_cost.json`, and their `*_provenance.json` sidecars belong to the closed **Route 2** historical inventory frozen in [`data/profiling/vllm/historical_allowlist.json`](../../data/profiling/vllm/historical_allowlist.json) (`frontier/provenance/allowlist.py`).
- Route 2 never auto-expands: adding legacy Step-5 compute or operator tables outside staged generations fails closed unless admitted by an explicitly audited record in `amendments[]`, whereas newly collected tables use **Route 1** runtime-owned `provenance.v2` staged generations (`generations/<producer_family>/<gen_id>/manifest.json` and `current.<producer_family>`).

## Text backbone and cache

The [model configuration](../../data/config/models/stepfun-ai__Step-5-Preview.json) describes 92 text backbone layers: 69 use sliding-window attention and 23 use sparse grouped-query attention. Both use 64 query heads, four KV heads and a head dimension of 192 at hidden size 4,096. The sparse indexer has 16 heads, four provider groups and 256-wide proxies; it selects up to 512 regions of eight tokens. Four layers have a dense FFN of width 13,824. The other 88 have 352 routed experts with top-8 routing; routed and shared expert widths are both 1,536. The structural and native comparisons below cover text inference with speculation, multimodal execution and offload excluded.

In the [Step memory model](../../frontier/attention/step5_memory.py), `cache_dtype='auto'` is admitted only with BF16 model metadata. It uses the resolved model precision for raw KV (the runtime config's `get_default_precision()` or the profiling config's `dtype`); FP8 weight quantization does not select an FP8 cache. Explicit `fp8` and `fp8_e4m3` select E4M3 raw KV. The sparse region summaries remain E4M3 in either case. Open-region state and per-request padding scratch have separate storage. The Hopper cache binding covers H800 and H200 with `STEP5_DSA`, decode context parallel size 1 and pages in multiples of 16 tokens. Resident bytes include replicated storage; a per-rank transfer payload is neither unique storage nor a measurement of bytes on the wire.

The [co-location structural driver](../../tests/integration/run_step5_structural.py) checks one 4,105-token prompt and nine output tokens: 17 stage batches, each with 92 backbone layers. It checks the layer, operator and cache lifetime records using synthetic costs. [Native memory comparisons](../../tests/unit/test_step5_native_memory.py) distinguish counted weight storage from the additional measured non-KV reserve needed to reproduce native cache capacity. The retained H800 tests compare 1,036,282 KV tokens at TP16/DP1 and 979,459 per lane at TP8/DP2 with that reserve. They also account for weights loaded by the vision wrapper even though the simulated requests are text-only.

## P/D placement and handoff

Select `--cluster_scheduler_config_type vllm_load_balancing` and `--vllm_version step-5-preview` for Step placement in sequential PDD. Each role models one frontend and one `vllm_v1` replica at PP1. The [scheduler](../../frontier/scheduler/cluster_scheduler/vllm_load_balancing_cluster_scheduler.py) requires the paired `PREFILL` and unified `DECODE` roles, the `inflight_floor` DP placement rule, MoE TP1, EP equal to attention TP × DP and a NIXL transfer predictor for Step. For example, P32/D32 with attention TP8 × DP4 and MoE EP32 has four request-owning lanes per role. The placement check does not depend on the timing backend.

P selects a lane when it receives the request. Its frontend releases ownership at prefill completion even if the source KV pages are still held. D selects its lane before reserving destination KV; capacity retries, the READ, readiness and admission keep that choice. Requests waiting for capacity or remote KV count as waiting on D. With the measured NIXL table, P computes the recorded aligned prefix and D recomputes the prompt tail. PDD `ttft` ends at P prefill completion; `client_ttft` ends at the first D output token.

Both frontends use the same [DP balancer](../../frontier/scheduler/utils/vllm_dp_load_balancer.py). The `inflight_floor` score, which `v0.28.0` and this version select, is:

```text
max(client_count * inflight, waiting + running) + waiting * 6 * max(0, kv_cache_usage - 0.5)
```

The lowest score wins; ties use a rotating scan. A new selection increases local waiting by `client_count` (one here). An unfinished request keeps its lane and does not increment the count a second time. Publication replaces the frontend's waiting estimate, but leaves its count of unfinished requests intact. Changed snapshots have a 100 ms publication interval; unchanged snapshots have 5 s. Collection waits at least 50 ms unless a previous step's snapshot is latched. That snapshot publishes first; publishing current counts clears the changed flag. A change in KV usage alone does not trigger a report. These timers advance when the balancer is consulted.

The [placement driver](../../tests/integration/run_step5_pd_placement.py) compares 34 choices for 17 requests against an independent score calculation and checks that the transfer ledger keeps both lane IDs. Use `python tests/integration/run_step5_pd_placement.py --mode online --output-root "$NEW_OUTPUT_DIR"` from the repository root with a fresh output directory, or select `offline`. This checks structural placement; actual native report delays, concurrent ties, KV contents, readiness and release order need separate evidence.

## Native workload and calibration status

The [fixed workload](../../data/processed_traces/canonical_fixed_6144_1024_req128_qps1/) has 128 requests, each with 6,144 input and 1,024 output tokens, arriving one second apart. Native runs use the text backbone with dummy weights, quantization and decode CUDA Graph replay; MTP, chunked prefill, prefix caching and Thinking Mode are off. For each of H800 and H200, the 32-GPU topology is P16/D16 (TP8/DP2/EP16 per role) and the 64-GPU topology is P32/D32 (TP8/DP4/EP32); all use PP1.

The October 22, 2026 H800 measurements below are native observations. Both sizes completed three repetitions of 16 same-shape warmups followed by 128 measured requests, with idle checks between repetitions. The latency columns are pooled nearest-rank p90s over the 384 measured requests. Throughput is the mean of the three window rates, counting prompt and output tokens from first formal submission through last completion (917,504 tokens per window).

| H800 GPUs | p90 client TTFT (s) | p90 TPOT (ms/token) | p90 request E2E (s) | Mean total tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 32 | 1.761 | 87.793 | 91.640 | 5,101.4 |
| 64 | 1.912 | 93.557 | 97.516 | 4,999.1 |

Each measured TTFT was below 5 s. At this offered load, doubling the GPUs did not improve throughput. The measurements include first-measurement JIT and repeat-dependent decode latency; they do not establish steady-state performance or simulator accuracy. Earlier single-role TP16 runs demonstrated loading and decode graph replay. Neither single-role results nor successful P/D requests qualify native cache contents, release and reuse under pressure, or timing coverage of useful and dummy forwards on all ranks.

The [client comparison](../../tests/comparison/e2e_gate/client_metrics.md) evaluates client TTFT, per-request TPOT, total token throughput and request E2E independently in each clean repetition. The target is at most 10% relative error for each metric on each track. The matching 32-GPU track must first reach at most 30% on all four metrics in all three repetitions before formal 64-GPU calibration; that threshold does not qualify the 64-GPU result. Each comparison needs native and operator measurements for its own hardware, topology and reached shapes. The native measurements and the structural cases do not establish that these targets have been met.

For operator measurements, the [Step attention profiler](../../frontier/profiling/attention/step5_attn/main.py) and [linear operator profiler](../../frontier/profiling/linear_op/main.py) cover different parts of the forward. The H200 small attention probe checked individual layer boundaries; it did not cover every prefill, mixed or decode shape. The [collective profiling guide](../profiling/step5-collectives.md) distinguishes native dispatch and transport checks from timing qualification. Placement traces, cache capacity checks and microbenchmarks each address a different part of the model; none supplies the missing per-track compute profiles.

## Reference cases

`tests/fixtures/vllm_versions/step-5-preview/reference_cases.json` holds six cases taken from `feat/step5-preview` at `efaa67f0`. `tests/e2e/refactor_fidelity/run_references.py` runs them on the source branch and on this tree and compares the outputs.

| Case | What it runs |
| --- | --- |
| `step5_pdd_single_offline`, `step5_pdd_single_online` | sequential PDD with one 4,105-token prompt |
| `step5_pdd_placement_offline`, `step5_pdd_placement_online` | sequential PDD of 17 requests under the vLLM DP placement |
| `step5_workload_h200_32` | the 32-GPU H200 workload (P16/D16, attention TP8 × DP2 per role) of 128 canonical requests with analytical collectives |
| `step5_workload_h200_32_measured_collectives` | the same with measured collectives from the H200 summary |

Every case uses dummy timing. The cases check structure and lifecycle against the source branch; they are not calibration evidence. The two workload cases take about 42 minutes each.

## Limits

- There are no compute tables. A run outside dummy timing mode needs Step operator tables that the user profiles; startup lists each missing table with the command that produces it. The measured whole-step tables of the native runs do not price steps ([ADR 0002](../adr/0002-operator-costs-not-measured-step-tables.md)).
- There are no CPU-overhead tables, so host time is not modeled.
- The host time of the KV block reset is not modeled on this tree. It stays on `feat/step5-preview`, where it is about 10% of TPOT and 4% to 5% of TTFT. Without it, the Step branch's h200_32 TPOT was 13.9% below the native run.
- At DP 4, a native engine without work queues dummy steps ahead of the GPU, and a new prefill waits behind them for about 180 ms on average. Frontier queues the dummy forwards on the device only for a step in which every lane issues one with an empty batch queue and the lanes agree on the FULL graph mode; any other dummy forward holds its host until it ends on the device. The host cost of a dummy step is zero.
- The NIXL table covers H200 with TP 8 and DP 2 or DP 4 only. Another setup or prompt length stops the run with the covered entries listed.
- The collective summaries cover DP2, DP4 and TP8. A group size without rows, or a payload outside a curve's measured byte range, stops the run with `MeasuredCCOutOfRangeError`; there is no extrapolation.
- Dynamic speculative decoding tiers are out of scope for the capture sizes.
- As under `v0.28.0`, the number of batches in flight follows the replica scheduler input `async_scheduling`, which is off by default. The two Step workload cases turn it on for both roles.
- **Known deviation (`collective_sim_h800_calibration`)**: Cross-server H800 `collective_sim` (`--collective_sim_cc_backend_config_scenario_profile h800_rail --collective_sim_cc_backend_config_nchannels 16`) achieves `833/990` (`84.14%`, `157` misses) within 20% overall across `v0.28.0` (`216` cross-server rows) and `step-5-preview` (`774` cross-server rows). Historical evaluation under the original split (matching `h800_service.py` at `bf66ae09`): Fit `500/573` (`87.26%`), Held-out `333/417` (`79.86%`), uneven EP32 ReduceScatter held-out median error `38.63%`. The de-leaked diagnostic split in `htsim_collective_error.py` is `588/402` (`123/93` on `v0.28.0`, `465/309` on `step-5-preview`, `0` scenario overlap; `h800_service.py` is not re-fitted). Further H800 calibration is paused by decision; see `docs/cli/README.md`.
