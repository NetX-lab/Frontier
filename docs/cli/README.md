# CLI User Guide

## Modification History

| Date       | Summary of Changes |
| ---------- | ------------------ |
| 2026-12-01 | Roofline predictor type: stated that the FP4 rate is a convention and that the GDN prefill core is priced as a stand-in. |
| 2026-11-30 | Roofline predictor type: how its times compare with the H200 kernel-only tables per operator, what a kernel launch time of 0.002 ms changes, and where measured kernel counts differ from the modeled ones. |
| 2026-11-30 | Roofline predictor type: the model families it now prices (GDN, DeepSeek-V4, Step5, FP4 and FP8 block-wise experts), the start-up rules that changed, the DeepSeek-V4 ledger flags and the model-config run. |
| 2026-11-28 | Documented the `roofline` execution-time predictor type. |
| 2026-11-28 | Documented the `collective_sim` defaults: the NCCL models and the stop when the collective has finished. |
| 2026-11-26 | Documented the DP dummy-forward timeline, `async_scheduling`, `moe_skip_padding`, and the collective scaling factors with their default per simulated vLLM version. |
| 2026-11-25 | Corrected the P/D role and topology requirements for `vllm_load_balancing`. |
| 2026-11-14 | Documented `--vllm_version` and the `full_and_piecewise` decode CUDA Graph default of `v0.28.0` and `step-5-preview`. |
| 2026-11-13 | Documented the KV cache transfer types, including the measured NIXL READ table. |
| 2026-10-31 | Documented measured serving path ingress and handoff delays. |
| 2026-10-15 | Updated the release version to `pre-release-v0.4`. |
| 2026-10-14 | Documented `attn_dp`, the device fields, the cluster scheduler choice, and the kernel-only, kernel-gap and CPU-overhead inputs; updated the profiling taxonomy. |
| 2026-09-27 | Documented the `max_model_len` arrival check of the `vllm_v1` schedulers. |
| 2026-09-17 | Corrected TP8 GDN launch to use eight distributed processes. |
| 2026-09-14 | Documented standard ROCm/GDN CLI selection and experimental SGLang boundaries. |

## Scope

This guide covers the public CLI surface for the `pre-release-v0.4` branch. The supported runtime architectures are `co-location`, sequential `pd-disaggregation`, and sequential `pd-af-disaggregation`.

PDD public release execution is sequential-only: `pd-disaggregation` aborts unless `--no-enable_parallel_clusters`. PD-AF parallel cluster processing remains unsupported; PD-AF runs must also use `--no-enable_parallel_clusters`. PD-AF supports dense, MoE, EP, and global CUDA Graph execution. PD-AF does not support Thinking Mode, Speculative Decoding / MTP, or Prefix Caching in `pre-release-v0.4`.

Why parallel cluster processing is not a release path:

The parallel PDD implementation remains covered by internal correctness tests but is not a supported release path.

Parallel processing was also measured slower than sequential processing on a MoE model with 64 experts. Post-ISSUE-022 five-pair MoE-64 measurements observed paired-median slowdowns of 35.29% for Simulator.run() and 24.81% for shell E2E.

The reason is structural. With globally unique full priorities, preloaded arrivals, and no asynchronous event source outside event handlers, the current total-order gate admits one handler at a time. Parallel threads therefore add coordination overhead without handler overlap.

Use the examples first. They set the required flags, disable optional services, and write metrics to a predictable location.

## Environment

From the repository root:

```bash
conda env create -f environment.yml
conda activate frontier
python -m pip install -e ".[test]"

export PYTHONPATH=$PWD
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1
```

If you already have the environment, update the editable install before running new code:

```bash
conda activate frontier
python -m pip install -e ".[test]"
export PYTHONPATH=$PWD
```

All public architecture examples default to `--cc_backend_config_type analytical` and pass the selected backend explicitly for one-click smoke runs. Direct CLI/config construction defaults to `astra_sim_analytical`. Build the optional `collective_sim` submodule when you explicitly select it:

```bash
git submodule update --init --recursive frontier/cc_backend/backends/collective-sim
cd frontier/cc_backend/backends/collective-sim/sim
make -j"$(nproc)"
```

With `collective_sim` selected, all-reduce, all-gather and reduce-scatter use the `nccl_ring` model and all-to-all uses `nccl_pairwise`, each with 8 channels. A prediction ends when the simulated collective has finished. `--collective_sim_cc_backend_config_allreduce_model`, `_allgather_model`, `_reducescatter_model` and `_alltoall_model` select another model, and `--no-collective_sim_cc_backend_config_runner_stop_on_finished` simulates the whole `runner_end_us` window.

For calibrated cross-server H800 collective timings, explicitly select
`--cc_backend_config_type collective_sim --collective_sim_cc_backend_config_scenario_profile h800_rail --collective_sim_cc_backend_config_nchannels 16`.
The default 8-channel run has no fitted service term. The 16-channel profile
covers TP8 with DP2 or DP4 and full-world EP32. It adds the fitted service
time for positive three-tensor AllGather (also four tensors on DP) and
single-tensor ReduceScatter. The two-rank grouped planner uses two effective
channels. Other shapes and empty ranks lack calibration evidence. Check
`breakdown.service_ms` in the submodule result before interpreting a time
as calibrated. **Known deviation (`collective_sim_h800_calibration`)**: this
profile achieves `833/990` (`84.14%`, `157` misses) within 20% overall across
`v0.28.0` (`216` rows) and `step-5-preview` (`774` rows); under the historical
baseline split (matching `h800_service.py` at `bf66ae09`), Fit is `500/573`
(`87.26%`), Held-out is `333/417` (`79.86%`), and uneven EP32 ReduceScatter
held-out median error is `38.63%`. The de-leaked diagnostic split in
`htsim_collective_error.py` is `588/402` (`123/93` on `v0.28.0`, `465/309` on
`step-5-preview`, `0` scenario overlap; `h800_service.py` is not re-fitted).
Further H800 calibration is paused by decision.

The optional `--cc_backend_config_type simai` runs SimAI-Simulation (ns-3) on CPU
(backend flags use the `--simai_cc_backend_config_*` prefix, e.g.
`--simai_cc_backend_config_collective_scaling_factors`).
It supports uniform AllReduce, AllGather and ReduceScatter on a single H800 DGX node
with TP 2, 4 or 8. It does not simulate grouped or uneven transfers, cross-node
traffic or CUDA Graph launch savings. Use the sklearn predictor shown below.
For a nonzero transfer, SimAI needs at least 4096 total bytes and a total
divisible by the square of the TP size. AllGather takes per-rank input bytes,
which Frontier multiplies by TP size. Other operations take total input bytes.
Build with Git, Python 3, CMake and a C++ compiler as a non-root user.

```bash
module=frontier/cc_backend/backends/simai
git submodule update --init "$module"
(cd "$module" && git submodule update --init SimCCL ns-3-alibabacloud && scripts/build_frontier.sh)
CC_BACKEND=simai DEVICE=h800 ATTN_TP=2 ENABLE_DUMMY_MODE=false \
MODEL_NAME=llama2_7b_dense_example NUM_REQUESTS=2 PREFILL_TOKENS=32 DECODE_TOKENS=3 \
DECODE_CUDA_GRAPH_MODE=none bash examples/architecture/co-location/offline/dense_model_basic.sh \
  --replica_config_network_device h800_dgx --vllm_version v0.10.2 \
  --random_forrest_execution_time_predictor_config_num_training_job_threads 2
```

Check for `SimAI ns-3 ALLREDUCE` in the log. Each backend instance reuses the
first forward communication time for identical operation, rank count and total
bytes. The pinned simulator runs with PAT disabled. An invalid result stops
the run. **Known deviation (`simai_cc_backend`)**: these timings cover
single-node H800 uniform TP2/TP4/TP8 collectives only and have not been
validated for end-to-end inference timing accuracy.

htsim also prices a collective whose ranks all sit in one server unless you pass `--collective_sim_cc_backend_config_single_server_price_source measured`. Such a collective then takes its price from the measured tables at `--collective_sim_cc_backend_config_summary_csv_path`, whose default is the `measured` backend's `{profiling_data_dir}/{NETWORK_DEVICE}/summary.csv`. Every collective that crosses servers stays on htsim. Only table rows measured inside one server set these prices. A server here is a node of the role's network device, which also names the default table directory: `--cluster_config_<role>_replica_config_network_device` when the role sets one, otherwise `--replica_config_network_device`; so the table must come from a profiling job that used every GPU of each node: every group in the row's recorded `group_ranks` must sit in one such node, and a row without recorded ranks counts only when it is a TP group that divides a node. A one-server collective that those rows do not cover, such as an all-to-all or a pipeline send, stops the run with an error instead of falling back to htsim.

Use `--cc_backend_config_type analytical` to match the release examples. Use `--cc_backend_config_type astra_sim_analytical` when you intentionally want the ASTRA-Sim-inspired lightweight topology model.

A backend can multiply the predicted time of one kind of collective by a scaling factor. The factor represents rare long stalls and queue waits that the backend's price omits. A factor is keyed by `<role>_<domain>_<operation>`:

- `role` is the cluster role: `monolithic`, `prefill`, `decode`, `decode_attn`, or `decode_ffn`.
- `domain` is the communication domain: `tp` covers `TP`, `ATTN_TP`, and `MOE_TP`; `dp` covers `DP` and `ATTN_DP`; `ep` covers `EP` and `MOE_EP`; `pp` and `cp` cover `PP` and `CP`.
- `operation` is `allreduce`, `allgather`, `reduce_scatter`, `all_to_all`, `send_recv`, or `broadcast`.

The default table belongs to the simulated vLLM version. `step-5-preview` declares one factor, `decode_dp_allgather` = `1.05`: the vLLM attention-DP MoE dispatch in the unified PDD `DECODE` role, where measured Step decode traces at attention DP 2 and 4 show such waits. `v0.10.2` and `v0.28.0` declare no factor. Every collective without a declared key keeps its price. Set the table with a JSON object on the selected backend's flag; the table you pass replaces the default of every role, so under `step-5-preview` include `decode_dp_allgather` if you still want it:

```bash
--measured_cc_backend_config_collective_scaling_factors '{"decode_dp_allgather": 1.2, "decode_dp_reduce_scatter": 1.1}'
```

The attention-DP MoE combine is `<role>_dp_reduce_scatter`. Passing `'{}'` reproduces the unscaled backend prices under every version. KV cache transfers and PD-AF M2N transfers use their own transfer models and are not scaled.

## Profiling producers and runtime boundaries

The standard profiling taxonomy is shared by CLI loading, on-demand training,
and simulator E2E checks. These are the default predictor input paths;
`<version>` comes from `--vllm_version` (default `v0.10.2`), `<device>` from
`--replica_config_device`, `<network_device>` from
`--replica_config_network_device`, and `<model>` from the model name:

```text
data/profiling/vllm/<version>/
├── compute/<device>/<model>/
│   ├── linear_op.csv               # CUDA-event tables
│   ├── attention.csv
│   ├── moe.csv
│   ├── gdn.csv
│   ├── linear_op_kernel_only.csv   # kernel-only (record_function) tables
│   ├── attention_kernel_only.csv
│   └── moe_kernel_only.csv
├── cpu_overhead/<network_device>/<model>/
│   ├── cpu_overheads.csv
│   └── cpu_overheads_kernel_only.csv
├── network/<network_device>/
│   ├── all_reduce.csv
│   └── send_recv.csv
└── other_overhead/<device>/<model>/
    ├── kernel_gap.csv
    ├── kv_cache_blocks_kernel_only.csv
    ├── input_preparation_kernel_only.csv
    └── sampling_kernel_only.csv
```

The checked-in H200 tables under `data/profiling/vllm/v0.10.2/compute/h200/`, `data/profiling/vllm/v0.10.2/other_overhead/h200/`,
and `data/profiling/vllm/v0.10.2/cpu_overhead/h200_dgx/` follow this layout for
`llama2_7b_dense_example`, `Qwen3-30B-A3B-tiny`, and `Qwen3-235B-A22B`.

CPU-overhead tables are used when present (`skip_cpu_overhead_modeling=False`).
A table with a `sys_arch` column is read by model, attention TP, and the run's
`sys_arch`. An absent file gives one warning; a present table without rows for
the run stops it. `docs/profiling/README.md` gives the full reading rules.

CUDA producers use `CUDA_EVENT` (`<op>.csv`) or `KERNEL_ONLY`
(`<op>_kernel_only.csv`). Standard ROCm producers use `DEVICE_EVENT`
(`<op>_device_event.csv`), and the measurement families are kept separate. For a
Qwen3.5 GDN model, invoke the dedicated producer with `device_event`:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m frontier.profiling.attention.gdn.main \
  --vllm_version v0.10.2 \
  --model Qwen3.8-2.4T-A95B-Quark-MXFP4 \
  --model-path /path/to/local/checkpoint \
  --device mi355x \
  --profile-method device_event \
  --tensor-parallel-size 8 \
  --output-dir data/profiling/vllm/v0.10.2
```

This writes
`data/profiling/vllm/v0.10.2/compute/mi355x/Qwen3.8-2.4T-A95B-Quark-MXFP4/gdn.csv`.
The repository does not ship MI355X profiles; this file is the output of
your own run.
The standard trainer and simulator discover this canonical file through
`gdn_input_file`; they do not discover experimental trace or replay outputs.
Generic linear, attention, and MoE wrappers use the same platform rule, for
example `--profile-method device_event` on ROCm:

```bash
bash examples/profiling/profile_linear_op.sh \
  --model Qwen3.8-2.4T-A95B-Quark-MXFP4 \
  --device mi355x \
  --profile-method device_event
```

For standalone collective evidence, use the NCCL/RCCL runner and keep its
output separate from compute predictor CSVs:

```bash
python -m frontier.profiling.collectives.main \
  --vllm_version v0.10.2 \
  --disable_ray --num_gpus 8 --precision BF16 \
  --output_dir outputs/collective
```

Selected SGLang primitive replay and the Kineto GDN trace importer are
experimental tools under `frontier/profiling/experimental/sglang/`. Replay
records `HIP_GRAPH_REPLAY` artifacts for isolated primitives, while trace
import writes `gdn-trace-summary.csv/json`. Neither output is a standard
`DEVICE_EVENT` row, and neither is automatically consumed by the standard
trainer. Routed replay uses Frontier's shared routing helper or an explicit
expert-count JSON. It does not capture a whole model or infer a live router's
state.

Actual ROCm, AITER, MXFP4, RCCL, and SGLang kernel execution requires an
MI355X host. CPU-only CLI checks cover import, argument, planning, and schema
contracts: **SKIP: AMD/MI355X hardware unavailable**. See
`docs/profiling/ROCM_MI355X.md` for the hardware runbook.

## Recommended Entry Points

Run the release examples before writing a custom command:

```bash
# Run all five offline cases and all five online cases.
bash examples/architecture/co-location/run_all.sh

# Offline cases.
bash examples/architecture/co-location/offline/dense_model_basic.sh
bash examples/architecture/co-location/offline/moe_model_basic.sh
bash examples/architecture/co-location/offline/thinking_mode_basic.sh
bash examples/architecture/co-location/offline/moe_spec_dec.sh
bash examples/architecture/co-location/offline/moe_prefix_caching.sh

# Online cases.
bash examples/architecture/co-location/online/dense_model_basic_online.sh
bash examples/architecture/co-location/online/moe_model_basic_online.sh
bash examples/architecture/co-location/online/thinking_mode_basic_online.sh
bash examples/architecture/co-location/online/moe_spec_dec_online.sh
bash examples/architecture/co-location/online/moe_prefix_caching_online.sh

# PDD / pd-disaggregation (sequential).
bash examples/architecture/pdd/run_all.sh
bash examples/architecture/pdd/offline/dense_model_basic.sh
bash examples/architecture/pdd/offline/moe_model_basic.sh
bash examples/architecture/pdd/offline/thinking_mode_basic.sh
bash examples/architecture/pdd/offline/moe_spec_dec.sh
bash examples/architecture/pdd/offline/moe_prefix_caching.sh
bash examples/architecture/pdd/online/dense_model_basic_online.sh
bash examples/architecture/pdd/online/moe_model_basic_online.sh
bash examples/architecture/pdd/online/thinking_mode_basic_online.sh
bash examples/architecture/pdd/online/moe_spec_dec_online.sh
bash examples/architecture/pdd/online/moe_prefix_caching_online.sh

# PD-AF / pd-af-disaggregation (sequential).
bash examples/architecture/pd-af-disagg/run_all.sh
bash examples/architecture/pd-af-disagg/offline/dense_model_basic.sh
bash examples/architecture/pd-af-disagg/offline/moe_model_basic.sh
bash examples/architecture/pd-af-disagg/offline/moe_model_ep.sh
bash examples/architecture/pd-af-disagg/offline/dense_cuda_graph.sh
bash examples/architecture/pd-af-disagg/offline/moe_cuda_graph.sh
bash examples/architecture/pd-af-disagg/online/dense_model_basic_online.sh
bash examples/architecture/pd-af-disagg/online/moe_model_basic_online.sh
bash examples/architecture/pd-af-disagg/online/moe_model_ep_online.sh
bash examples/architecture/pd-af-disagg/online/dense_cuda_graph_online.sh
bash examples/architecture/pd-af-disagg/online/moe_cuda_graph_online.sh
```

The co-location/PDD baseline dense, MoE, and Thinking Mode scripts enable these runtime settings by default:

- `--decode_cuda_graph_mode full_decode_only`
- `--vllm_v1_scheduler_config_enable_chunked_prefill`
- CSV/JSON metrics output
- dummy execution-time predictor mode for fast smoke tests

PD-AF basic and EP scripts use three sequential roles plus analytical KV/M2N transfer models. PD-AF CUDA Graph examples use `--use_cuda_graph`, not `--decode_cuda_graph_mode`. Their default capture sizes are `8 16 32 64`.

The advanced MoE scripts are available in both `offline/` and `online/`:

- `moe_spec_dec.sh` / `moe_spec_dec_online.sh`: Speculative Decoding / MTP. They use `decode_cuda_graph_mode=none` because Speculative Decoding and decode CUDA Graph modeling currently conflict unless a diagnostic opt-in is used.
- `moe_prefix_caching.sh` / `moe_prefix_caching_online.sh`: Prefix Caching. They replay `examples/fixtures/prefix_cache_shared_session_trace.csv` so repeated prompt blocks produce cache-hit behavior.

## Running `frontier.main` Directly

CLI entry point:

```bash
python -m frontier.main --help
```

A small dense co-location command:

```bash
python -m frontier.main \
  --simulation_mode offline \
  --sys_arch co-location \
  --cluster_config_num_replicas 1 \
  --replica_config_model_name meta-llama/Llama-2-7b-hf \
  --replica_config_attn_tensor_parallel_size 2 \
  --replica_config_num_pipeline_stages 1 \
  --cc_backend_config_type astra_sim_analytical \
  --replica_scheduler_config_type vllm_v1 \
  --decode_cuda_graph_mode full_decode_only \
  --vllm_v1_scheduler_config_enable_chunked_prefill \
  --request_generator_config_type synthetic \
  --synthetic_request_generator_config_num_requests 4 \
  --length_generator_config_type fixed \
  --fixed_request_length_generator_config_prefill_tokens 128 \
  --fixed_request_length_generator_config_decode_tokens 32 \
  --interval_generator_config_type poisson \
  --poisson_request_interval_generator_config_qps 1.0 \
  --random_forrest_execution_time_predictor_config_enable_dummy_mode \
  --metrics_config_output_dir outputs/examples/co-location \
  --metrics_config_run_id cli_dense_smoke \
  --metrics_config_write_metrics \
  --metrics_config_store_request_metrics \
  --no-metrics_config_store_plots \
  --no-metrics_config_enable_chrome_trace \
  --no-metrics_config_write_json_trace
```

Dummy predictor mode is useful for smoke tests. For latency studies, disable dummy mode and point the predictor at profiling CSVs under `data/profiling/vllm/<version>/compute/<device>/<model>/`.

## Core CLI Groups

### Simulation mode and architecture

| Option | Use |
|--------|-----|
| `--simulation_mode offline` | Generate or replay requests inside the simulator. |
| `--simulation_mode online` | Run online mode where supported by the selected scheduler path. |
| `--sys_arch co-location` | Release-supported architecture. |
| `--sys_arch pd-disaggregation` | Sequential PDD architecture; requires `--no-enable_parallel_clusters`. |
| `--sys_arch pd-af-disaggregation` | Sequential PD-AF architecture; requires `--no-enable_parallel_clusters`. |
| `--vllm_version v0.10.2` | Simulated vLLM version: `v0.10.2` (default), `v0.28.0` or `step-5-preview`. Selects the version's engine behavior, its setting defaults and the profiling data directory `data/profiling/vllm/<version>/`. `docs/general/vllm-<version>.md` describes each version. |

PDD uses `--cluster_config_prefill_*` and `--cluster_config_decode_*` fields.
PD-AF uses `--cluster_config_prefill_*`, `--cluster_config_decode_attn_*`,
`--cluster_config_decode_ffn_*`, and the configured KV/M2N transfer fields.

### Model and parallelism

| Option | Use |
|--------|-----|
| `--replica_config_model_name` | Model name used to resolve model config and output taxonomy. |
| `--replica_config_device` | Compute device name, for example `h200` or `mi355x`. Fills `{DEVICE}` in the default compute input paths. Default: `a100`. |
| `--replica_config_network_device` | Network device name, for example `h200_dgx`. Fills `{NETWORK_DEVICE}` in the CPU-overhead and network input paths. Default: `a100_pairwise_nvlink`. |
| `--cluster_config_num_replicas` | Number of monolithic replicas. |
| `--cluster_scheduler_config_type` | How a cluster assigns requests to replicas and DP lanes: `round_robin` (default), `random`, `lor`, `sticky_round_robin`, `sticky_lor`, or `vllm_load_balancing`. |
| `--replica_config_attn_tensor_parallel_size` | Attention tensor parallel size. |
| `--replica_config_attn_dp` | Attention data-parallel lanes owned by one Replica. Default: `1`. |
| `--replica_config_num_pipeline_stages` | Pipeline parallel stages. |
| `--replica_config_moe_tensor_parallel_size` | MoE tensor parallel size. |
| `--replica_config_moe_expert_parallel_size` | MoE expert parallel size. |
| `--replica_config_total_expert_num` | Total expert count for MoE models. |
| `--replica_config_router_topk` | Number of routed experts per token. |
| `--replica_config_moe_routing_distribution_type` | MoE expert-load distribution: `balanced`, `random`, `skewed`, or `zipf`. |
| `--replica_config_moe_skip_padding` | Engine-version input, default off. Ratio routing assigns experts only to request-owned rows, excluding CUDA Graph/DP padding and all rows of request-free forwards. Inherited by every role, like `moe_all2all_backend`. |

`moe_skip_padding` mirrors the Step image's `VLLM_MOE_SKIP_PADDING` (default
true there); upstream vLLM 0.11.0 has no such variable. Set it only when the
modeled engine masks padding. Physical rows still determine dispatch/combine
payloads. `position_cyclic` already masks from its source and is unchanged.
With the input on, a globally empty routed layer reads an exact measured
`moe_grouped_gemm` zero-assignment duration and kernel count at the gathered
row count and selected expert/precision/native-class/measurement identity.
Ratio-policy zero-load rows are excluded from the regression and load-feature exact lookup.
Missing empty-launch coverage stops the run; there is no zero or extrapolated
fallback. An empty rank in a nonempty layer retains its existing price.
Dummy execution-time mode and DeepSeek V4 do not support this input. The Step
P/D workload runner accepts `--moe-skip-padding` for both roles; omitting it
preserves its recorded default command. CUDA_EVENT tables lacking kernel counts
can retain measured counts from their paired KERNEL_ONLY zero-launch rows in
`moe_empty_launch_kernel_count`; event duration remains event-timed.

One Replica models one complete serving pod. `attn_dp` sets how many
independent request owners (vLLM DP engines) the pod has; each request belongs
to one `(replica_id, dp_id)` lane. Use cluster-level `num_replicas` for more
pods, and `moe_expert_parallel_size` for expert placement and the EP
collective, which spans the TP x DP ranks of the pod. Limits:

- Dense models require `attn_dp=1` in the PDD `PREFILL` and `DECODE` roles.
- The PD-AF `DECODE_ATTN` role always requires `attn_dp=1`.
- `vllm_load_balancing` models one frontend and requires `vllm_v1` and exactly
  one replica in the selected cluster. Co-location accepts any otherwise valid pipeline depth;
  `PREFILL` and unified `DECODE` require PP1. In each case, multiple attention-DP
  lanes require a MoE model; a dense model must use `attn_dp=1`.
- When every layer of a P/D replica uses `step5_attention`, placement also
  requires `pd-disaggregation` with exactly the `PREFILL` and `DECODE` roles,
  the `inflight_floor` DP placement rule, MoE TP1, MoE EP equal to attention TP × DP,
  and a KV transfer predictor with `kv_connector=nixl`. See the
  [Step placement and handoff](../general/vllm-step-5-preview.md#pd-placement-and-handoff).

For Step3 co-location, `PREFILL`, and unified `DECODE`, shared-expert linear
work uses `attn_tensor_parallel_size`; routed-expert compute uses
`moe_tensor_parallel_size`, and routed placement/communication uses
`moe_expert_parallel_size`. In the FFN-only `DECODE_FFN` role, both
shared-expert local work and routed intra-expert work use the role-local
`moe_tensor_parallel_size`; routed placement still uses
`moe_expert_parallel_size`. The model architecture profile owns this mapping.

### Runtime optimization

| Option | Use |
|--------|-----|
| `--decode_cuda_graph_mode full_decode_only` | Model decode CUDA Graph behavior for co-location/PDD decode-only batches. |
| `--decode_cuda_graph_mode full_and_piecewise` | FULL graphs for uniform decode batches and PIECEWISE graphs for other captured batches. Available under `v0.28.0` and `step-5-preview`, where it is the default. |
| `--decode_cuda_graph_mode none` | Disable decode CUDA Graph modeling. Required by Speculative Decoding; under `v0.28.0` and `step-5-preview` pass it explicitly. |
| `--use_cuda_graph` | Enable the global CUDA Graph model for PD-AF. |
| `--cudagraph_capture_sizes 8 16 32 64` | Set the global CUDA Graph capture sizes used by PD-AF examples. Without it, co-location and PDD decode graphs use the sizes that the selected `--vllm_version` builds from the scheduler limits. |
| `--vllm_v1_scheduler_config_enable_chunked_prefill` | Enable Chunked Prefill on the `vllm_v1` scheduler. |
| `--vllm_v1_scheduler_config_enable_prefix_caching` | Enable Prefix Caching on supported scheduler paths. |
| `--vllm_v1_scheduler_config_async_scheduling` | Model vLLM's async scheduling: the engine's batch queue holds one batch more than the pipeline stages, and a unified `DECODE` engine schedules a request again while its step is in flight. Off by default (one batch per pipeline stage); vLLM enables it unless an incompatible option disables it. Supported at PP1 only, where vLLM's V1 and V2 model runners both use a queue of two: `PREFILL` (FCFS, chunked prefill off, no prefix caching), unified `DECODE` (FCFS), and ordinary-cache `MONOLITHIC` with `attn_dp=1` and no prefix caching; none with speculative decoding or GDN. Other paths stop with a configuration error. `--cluster_config_prefill_replica_scheduler_config_async_scheduling` and `--cluster_config_decode_replica_scheduler_config_async_scheduling` override one role. |
| `--speculative_decoding_config_enabled` | Enable Speculative Decoding / MTP modeling. |

A MoE model with `attn_dp > 1` on the `vllm_v1` scheduler runs vLLM's DP dummy
forwards in the `co-location`, `PREFILL` and unified `DECODE` roles: while a DP
wave runs, a lane with nothing to schedule issues a forward without requests,
so the expert collectives of the other lanes find a partner. Each lane keeps a
host timeline separate from its device queue. When every lane issues a dummy
forward with an empty batch queue for the same step, no lane has an unfinished
request, and the lanes agree on the FULL CUDA graph mode, the hosts continue at
the latest issue time and the dummy forwards queue on the device; a request
that arrives later waits behind them. Any other dummy forward holds its host
until it ends on the device. The host cost of a dummy step is zero in this
release.

### Workload generation

Synthetic fixed-length workload:

```bash
--request_generator_config_type synthetic
--synthetic_request_generator_config_num_requests 16
--length_generator_config_type fixed
--fixed_request_length_generator_config_prefill_tokens 512
--fixed_request_length_generator_config_decode_tokens 128
--interval_generator_config_type poisson
--poisson_request_interval_generator_config_qps 1.0
```

Trace replay workload:

```bash
--request_generator_config_type trace_replay
--trace_request_generator_config_trace_file examples/fixtures/prefix_cache_shared_session_trace.csv
--trace_request_generator_config_max_tokens 128
```

Use trace replay when you need shared-prefix or known-arrival behavior.

### Execution-time predictor

| Option | Use |
|--------|-----|
| `--random_forrest_execution_time_predictor_config_enable_dummy_mode` | Use fixed dummy execution time. Good for smoke tests only. |
| `--no-random_forrest_execution_time_predictor_config_enable_dummy_mode` | Use profiling-backed ML predictors. |
| `--random_forrest_execution_time_predictor_config_linear_op_input_file` | Path to `linear_op.csv`. |
| `--random_forrest_execution_time_predictor_config_atten_input_file` | Path to `attention.csv`. |
| `--random_forrest_execution_time_predictor_config_moe_input_file` | Path to `moe.csv`. Required for MoE non-dummy runs. |
| `--random_forrest_execution_time_predictor_config_{linear_op,atten,moe}_kernel_only_input_file` | Paths to the kernel-only tables (`*_kernel_only.csv`). |
| `--random_forrest_execution_time_predictor_config_kernel_gap_input_file` | Path to `other_overhead/<device>/<model>/kernel_gap.csv`. When the file exists, kernel-only steps pay the measured gap once per launched kernel. |
| `--random_forrest_execution_time_predictor_config_cpu_overhead_input_file` | Path to `cpu_overheads.csv`. |
| `--random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file` | Path to `cpu_overheads_kernel_only.csv`. |
| `--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling` | Skip CPU-overhead modeling. Default: off (`False`); measured tables are used when present. An absent file warns, and a present table without rows for the run stops. |

All path flags default to the taxonomy shown above, so a run on checked-in data
only needs `--replica_config_device`, `--replica_config_network_device`, and
the model name.

When dummy mode is disabled, Frontier checks the predictor cache. If a needed model is missing, it trains from the configured CSVs and writes the trained estimator into the cache directory.

Rules that decide which tables a non-dummy run reads:

- CUDA Graph decode steps and the PD-AF decode roles are priced from the
  kernel-only tables. Eager steps are priced from the CUDA-event tables.
- With CPU-overhead modeling on, and when the eager CPU table has
  `forward_launch` columns, each eager step is priced as the slower of two
  streams: the device stream from the kernel-only tables, and the host stream
  from the `forward_launch` and `forward_drain` columns. This needs `pipeline_stage_id` rows for every pipeline stage and is rejected
  under PD-AF.
- Measured DeepSeek-V4 requires the three device tables under `other_overhead/<device>/<model>/`. Override each independently using its table stem plus `_input_file` on the selected execution-time predictor.
- `kernel_gap.csv` needs one `eager` and one `cuda_graph` row whose
  `num_tensor_parallel_workers` equals the attention TP size. While the file
  exists, runs with PD-AF, GDN layers, or speculative decoding stop with an
  error. Without the file, a cluster gives one warning when it prices its
  first kernel-only step, and the gap is not modeled.
- On a ROCm device such as `mi355x`, the predictor reads the
  `<op>_device_event.csv` tables instead.

### Roofline predictor type

`--execution_time_predictor_config_type roofline` estimates each operator's time from the device's peak arithmetic rate and memory bandwidth (`frontier/config/device_sku_config.py`) and from the arithmetic operations and bytes the operator needs. A roofline run reads no profiling table, trains nothing and writes no predictor cache. The flags of the trained predictor types are not read.

| Option | Use |
|--------|-----|
| `--roofline_execution_time_predictor_config_kernel_launch_time_ms` | Fixed time added per launched kernel. Default `0.0`; finite and not negative. |
| `--roofline_execution_time_predictor_config_compute_efficiency` | Fraction of the device's peak arithmetic rate an operator reaches. Default `1.0`; range (0, 1]. |
| `--roofline_execution_time_predictor_config_memory_efficiency` | Fraction of the device's memory bandwidth an operator reaches. Default `1.0`; range (0, 1]. |

```bash
# All 12 dense/MoE examples (co-location, PDD, PD-AF; offline and online).
bash examples/architecture/run_roofline_matrix.sh

# A subset, and one example with its own flags.
CASE_FILTER=co-location/offline bash examples/architecture/run_roofline_matrix.sh
ENABLE_DUMMY_MODE=false bash examples/architecture/pdd/offline/moe_model_basic.sh -- \
  --execution_time_predictor_config_type roofline \
  --roofline_execution_time_predictor_config_kernel_launch_time_ms 0.002

# The Qwen configs, DeepSeek-V4-Flash and Step-5-Preview of data/config/models on H200 (12 cases, about 10 minutes).
python tests/integration/run_roofline_model_configs.py --output-root "$TMPDIR/roofline-model-configs"
```

The roofline prices dense attention, gated delta network (GDN) layers, DeepSeek-V4 attention and hyper-connections, Step5 sliding-window and sparse attention, the linear, normalization and residual operators, the dense, shared-expert and routed-expert FFN, and an embedded multi-token-prediction head. `tests/integration/run_roofline_model_configs.py` runs one case per Qwen config, two DeepSeek-V4-Flash cases (co-location and PDD) and one Step-5-Preview PDD case; a case passes when it exits with 0, which means it priced every operator the simulator asked for, and when the audit of `tests/integration/test_roofline_matrix.py` saw no read under `data/profiling`, no training and no predictor cache entry. `--case <name>` selects cases.

A roofline run stops at start-up, with a message that names the setting, when it selects something the roofline has no model for:

- a model with latent (MLA) attention or DeepSeek-V3.2 sparse (DSA) attention;
- a device without peak rates, or without a rate for an operator's precision (today `h800` and `h20` have none, and `rtx_pro_6000` has none for FP16);
- a communication backend other than `analytical`, `astra_sim_analytical` or `collective_sim`, and a KV-cache or M2N transfer type other than `analytical`;
- quantized routed experts other than FP4 weights and FP8 with dynamic input scales (per tensor, or per group with block-wise weight scales);
- `--replica_config_moe_routing_distribution_type position_cyclic`, which counts expert rows from the token positions of the request-owner batches of a DP wave: the roofline has no work model for that routing source and its input preparation;
- a speculative-decoding method other than a multi-token-prediction head embedded in the target model, such a head together with `num_pipeline_stages > 1`, or a measured proposer latency profile;
- `--replica_config_moe_skip_padding`, which prices a routed layer without assignments from measured grouped GEMM rows;
- a per-role calibration scale.

An MoE batch with more than 32,768 tokens in one EP domain (one fused-MoE chunk of vLLM) is not priced; the run stops with an error that names the operator and the limit.

A DeepSeek-V4 run needs `--no-metrics_config_store_frontier_stage_batch_ledger` and `--no-metrics_config_store_frontier_stage_batch_ledger_summary`, as with the trained predictor types: the ledger requires the operator times of a stage to sum to the stage time, and a DeepSeek-V4 layer time is the critical path of parallel streams.

How to read the result:

- The measured host terms (CPU overhead, pipeline-stage handoff, kernel gap) cost zero. Collective communication, pipeline transfers and KV/M2N transfers still use the selected analytical models.
- The roofline time is an idealized estimate. It is not a guaranteed lower bound and not calibration evidence. `tests/comparison/calibration/roofline_against_measured.py` compares it with measured tables and gives one verdict per operator, model, parallel setting and table. Of the 69 operators with a work model, 65 have an H200 kernel-only measurement; the four GDN scopes have none. With the default settings the dense FFN projections and the Step5 attention projections are 20% to 58% below the measured time, and most small calls are more than 80% below it: a call of a few microseconds is mostly fixed time per kernel, which the default settings do not charge.
- Routing top-k and shuffling cost almost nothing in a roofline run. Measured, they are a visible share of the routed-expert time at small batches (at 1 token on Qwen3-235B-A22B, TP8/EP1: 36.7% and 18.5% of the grouped GEMM's time), so small MoE batches are more optimistic than large ones.
- With a kernel launch time of 0.002 ms, 56 of those 65 operators are within 80% of the measured time in every group. This setting is not a lower bound either: some measured single kernels on H200 take less than 2 µs, so some small calls are then priced above their measured time.
- The kernel counts are those of vLLM `v0.10.2`; `v0.28.0` and `step-5-preview` runs are taken to launch the same kernels for the shared operators. The GDN, DeepSeek-V4 and Step5 scopes count one kernel per named step or scope, except where the kernel source and the H200 tables both show another count. The tables record other counts for some scopes: routing top-k is modeled with 4 kernels and measures 1 in the Step5 build, and DeepSeek-V4 sparse attention is modeled with 1 kernel and measures 2 to 5. The counts change a result only with a kernel launch time above zero.
- FP4 expert weights are read at their stored size and their products take the rate of the model's default precision, since no device lists an FP4 rate. This is a convention of the estimate, not a measured rate.
- The core of a GDN prefill call is a stand-in: it is priced as the convolution and the recurrence of a decode step at the call's token and request counts. vLLM runs a chunked recurrence with separate normalization and gate passes for prefill, which the estimate does not follow, and no H200 table measures the GDN scopes.
- `system_metrics.json` records the mode under `simulation_metadata`: `execution_time_predictor_type`, and a `roofline` entry with the three settings and, per cluster role, the device, its peak arithmetic rate per precision used, and its memory bandwidth. Runs of the other predictor types do not carry these keys.

### KV cache transfer

PDD and PD-AF price each prefill-to-decode KV transfer with the selected type:

| Option | Use |
|--------|-----|
| `--kv_cache_transfer_config_type analytical` | Default. Bandwidth and latency model for every KV connector. |
| `--kv_cache_transfer_config_type measured` | PDD NIXL READs priced from a measured table; see `docs/general/step5-measured-nixl.md`. |
| `--measured_kv_cache_transfer_config_nixl_read_profile` | Path to the measured table (`nixl_read_cost.v2`). Default: `./data/profiling/vllm/{VLLM_VERSION}/network/{NETWORK_DEVICE}/{MODEL}/nixl_read_cost.json`. |

The measured type stops the run when the table has no entry for the run's
model, devices, replica topologies and cache layout, or no row for a request's
prompt length.

### Metrics output

| Option | Use |
|--------|-----|
| `--metrics_config_output_dir` | Metrics output root. The simulator appends `<model>/<workload>/<run_id>/`. |
| `--metrics_config_run_id` | Stable run id. Use this for reproducible output paths. |
| `--metrics_config_write_metrics` | Write metrics artifacts. |
| `--metrics_config_store_request_metrics` | Write request-level CSV metrics. |
| `--metrics_config_store_batch_metrics` | Write batch-level CSV metrics. |
| `--metrics_config_store_token_completion_metrics` | Write token completion metrics. |
| `--metrics_config_store_utilization_metrics` | Write utilization metrics. |
| `--no-metrics_config_store_plots` | Skip optional Plotly plot export. |
| `--no-metrics_config_enable_chrome_trace` | Skip Chrome trace output. |
| `--no-metrics_config_write_json_trace` | Skip JSON event trace output. |

Output path format:

```text
<metrics_config_output_dir>/<model_type>/<offline_batch|online_serving>/<run_id>/
```

Common files include:

- `config.json`
- `system_metrics.json`
- `request_metrics.csv` when request metrics are enabled
- `<cluster>_batch_metrics.csv` when batch metrics are enabled
- utilization CSVs when utilization metrics are enabled

Writing these files contributes to wall time inside `Simulator.run()`. The latency in `request_metrics.csv` follows the simulated clock. Keep the same output flags for both revisions and use fresh output directories. See [comparing simulator speed](../../tests/performance/README.md).

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Release guard exits for `pd-disaggregation` or `pd-af-disaggregation`. | Parallel clusters are enabled, or the selected feature is outside the v0.4 surface. | Add `--no-enable_parallel_clusters` and use only the supported feature set documented above. |
| `htsim_ndp` is missing after selecting `--cc_backend_config_type collective_sim`. | The optional `collective_sim` submodule binary has not been built. | Build `frontier/cc_backend/backends/collective-sim/sim`, or use the default co-location example `analytical` backend. |
| W&B tries to initialize. | Environment variables are not set. | Set `WANDB_DISABLED=true` and `VIDUR_DISABLE_WANDB=1`. |
| Non-dummy run fails on a missing CSV or schema mismatch. | Predictor training needs matching profiling data. | Use the profiling guide, keep CSVs in the taxonomy above, and check that `--replica_config_device` and `--replica_config_network_device` name the data directories. |
| A run stops with `ValueError: Request ... do not fit max_model_len=...`. | The `vllm_v1`, `sglang` and SJ2Q schedulers reject a request or thinking round whose prompt reaches `max_model_len`, or whose prompt plus output exceeds it, as vLLM's OpenAI server does; Frontier stops the run instead of failing one request. `max_model_len` defaults to the model's `max_position_embeddings`, not the workload's `max_tokens`. | Shorten the request or the thinking-round plan, or set `--<scheduler>_scheduler_config_max_model_len`, for example `--vllm_v1_scheduler_config_max_model_len` (vLLM `--max-model-len`). |
| Plot export warns about `kaleido`. | PNG export is optional. | Keep `--no-metrics_config_store_plots` for smoke runs, or install `kaleido` if PNGs are needed. |

### Serving path delays

`--request_ingress_delay_ms` covers client arrival through the proxy and the
first role's API server to the engine waiting queue. It delays request arrival
events while `Request.arrived_at` stays the client arrival, so TTFT and E2E still
start there. Nonzero values require online mode or
`--offline_use_generated_request_arrivals`; offline batch mode has no arrival events.

`--analytical_kv_cache_transfer_config_request_handoff_delay_ms`, or
`--measured_kv_cache_transfer_config_request_handoff_delay_ms`, covers prefill
engine output through the prefill API server response, proxy and decode API
server enqueue. It delays KV transfer start while prefill retains its KV blocks.
It applies to every KV connector and leaves the transfer duration model intact.
Both fields default to 0 and accept finite, non-negative milliseconds. Values
are per deployment and must come from measurements of the serving path.
