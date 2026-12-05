# vLLM v0.10.2

`v0.10.2` is the default `--vllm_version`. It keeps the behavior that `main` had before the version input existed, so a change to a `v0.10.2` result needs an approved fidelity fix ([ADR 0003](../adr/0003-vllm-version-is-a-simulator-input.md)). The native reference is the official image `vllm/vllm-openai:v0.10.2`, whose `vllm.__version__` is `0.10.2`.

`frontier/config/vllm_versions.py` is the authority for the version's behavior and settings. This page summarizes them and lists the measured data that the repository holds for the version.

## Behavior and settings

| Component or setting | Under `v0.10.2` |
| --- | --- |
| DP placement of `VllmLoadBalancingClusterScheduler` | Picks the lane with the lowest `4 * waiting + running` in the frontend's delayed load snapshot. A tie goes to the lowest lane index. Each placed request adds 1 to that lane's waiting count until the next snapshot replaces the estimate. |
| CUDA Graph capture sizes | A given `--cudagraph_capture_sizes` list is used as given. Without one, each batch uses 1, 2, 4 and the multiples of 8 up to the larger of the running-request cap and the batch's token count. |
| DP finish check | A MoE replica with attention DP above 1 runs its DP engines in waves. After every 32nd step of a wave, the engines wait in an all-reduce over the DP group, which ends the wave once no engine has unfinished requests. |
| Collective scaling factors | None declared: every collective keeps its predicted time unless `collective_scaling_factors` is given ([CLI guide](../cli/README.md)). |
| `--decode_cuda_graph_mode` | Default `none`. Allowed: `none`, `full_decode_only`, `piecewise`. |
| `kv_connector` | Default `none`. Allowed: `none`, `p2p_nccl`. NIXL is not available. |
| `--replica_config_moe_all2all_backend` | Only the unset value. MoE dispatch is the EP all-to-all. |

The only native runner is V1. In `vllm/v1/worker/gpu_model_runner.py`, `execute_model` (2240) prepares inputs (2286); `_preprocess` (1971–2005, called at 2301) applies local graph padding and `get_dp_padding` (1907–1930). Outside eager mode, multiple DP ranks use the blocking token-count all-reduce (`vllm/forward_context.py:73–91`) and pad to the largest count. Each rank chooses its own graph mode afterward (2304–2312); the connector wraps the forward (2431). `_dummy_run` (3099, 3135) follows the same padding rule. Frontier keeps its legacy approximation: real lanes retain their local dispatch; dummy lanes follow the group’s minimum mode and widest graph width. A dummy starts with one token, and capture sizes are not rounded.

## Measured data in the repository

Everything sits under `data/profiling/vllm/v0.10.2/`. There is no `network/` directory: the Vidur-era network tables of `main` were removed when the data moved here. So the `measured` and `vidur` communication backends have no default input under this version.

Compute tables, `compute/<device>/<model>/`:

| Device | Model | Tables | Coverage |
| --- | --- | --- | --- |
| `a800` | `qwen3-a3b-30b-moe` | attention, linear op, MoE | TP 1, 2, 4, 8; EP 1, 2, 4, 8; 128 experts |
| `a800` | `qwen3-next-80b-a3b-instruct-reduced-l2`, `-l20` | attention, linear op, MoE | TP 1, 2; EP 1; 512 experts |
| `h200` | `Qwen3-235B-A22B` | attention, linear op, MoE, their kernel-only twins | attention TP 2, 8; linear op TP 1, 2, 8; MoE TP 1, 8 and EP 1, 4; 128 experts |
| `h200` | `Qwen3-30B-A3B-tiny` | the same set | TP 1; EP 1, 2; 16 experts |
| `h200` | `llama2_7b_dense_example` | attention, linear op, their kernel-only twins | TP 1; FP16 |
| `h800` | `Llama-3.1-405B-Instruct-FP8`, `Phi-tiny-MoE-instruct`, `Qwen3-30B-A3B-tiny`, `Step2Mini-tiny`, `llama2_7b_dense_example`, `qwen3-next-80b-a3b-instruct-reduced-l2`, `step-moe-noquant-small` | attention, combined attention, linear op, MoE for the MoE models, and their kernel-only twins | TP 1, 2, 4, 8; EP 1, 2, 4, 8 |
| `rtx_pro_6000` | `Qwen3-30B-A3B-tiny`, `qwen2_dense_test` | attention, combined and mixed attention, linear op; MoE for `Qwen3-30B-A3B-tiny` | TP 1; a few rows each |

Each of the three H200 models has a `kernel_gap.csv` under `other_overhead/h200/<model>/`.

The `h800` and `rtx_pro_6000` directories also hold the profiler configurations `attention_config.yaml`, `linear_op_config.yaml` and `moe_config.yaml`.

CPU-overhead tables, `cpu_overhead/h200_dgx/<model>/`. Each table has a provenance JSON beside it:

| Model | `cpu_overheads.csv` | `cpu_overheads_kernel_only.csv` |
| --- | --- | --- |
| `Qwen3-235B-A22B` | 408 rows; TP 2, 8; co-location; pipeline stages 0, 1 | 54 rows; TP 8; co-location |
| `Qwen3-30B-A3B-tiny` | 323 rows; TP 1; co-location and PDD; pipeline stages 0, 1 | 65 rows; TP 1; PDD |
| `llama2_7b_dense_example` | 181 rows; TP 1; co-location and PDD | 125 rows; TP 1; co-location and PDD |

`docs/profiling/README.md` gives the rules by which a run selects rows from these tables.

## Limits

- The CPU-overhead rows are keyed by model, attention TP and `sys_arch`. DP and EP are not keys, so a run with another DP or EP size reads the rows of its TP size.
- `system_metrics.json` does not record the source of each CPU-overhead component, so whether a run used the tables shows only in its `config.json` and its log.
- The CPU-probe producer does not write the `sys_arch` column. A new table needs that column added when it is placed at the default location, as `docs/profiling/README.md` describes.
- MI355X profiling (`docs/profiling/ROCM_MI355X.md`) writes into this version's directory, and a profiler that starts vLLM compares `vllm.__version__` with `0.10.2` exactly. The version string of a ROCm build of vLLM v0.10.2 has not been checked, so an MI355X profile may stop at that check.
- Two behaviors are not yet checked against a native v0.10.2 run. vLLM v0.10.2 synchronizes dense DP ranks as it does MoE ranks, while Frontier runs dense DP lanes independently. The token width at which Frontier prices an idle DP lane's dummy forward is also unchecked.
