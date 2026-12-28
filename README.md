<div align="center">

<img src="figs/icon-frontier-transparent.png" alt="Frontier logo" width="300" />

# Frontier

<h4>A Discrete-Event Simulator for Modern LLM Serving</h4>

[![docs](https://img.shields.io/badge/docs-latest-brightgreen.svg?style=flat)](./docs)
[![version](https://img.shields.io/badge/release-v1.0-green)](https://github.com/NetX-lab/Frontier/releases/tag/v1.0)
[![license](https://img.shields.io/badge/license-MIT-blue)](./LICENSE)
[![arxiv](https://img.shields.io/badge/arXiv-2605.21312-b31b1b.svg)](https://arxiv.org/abs/2605.21312)

</div>

## Latest News 🎯
📍[2026/12] We released [Frontier v1.0](https://github.com/NetX-lab/Frontier/releases/tag/v1.0) with support for DeepSeek-V4-Flash and Step-5-Preview ([PR#58](https://github.com/NetX-lab/Frontier/pull/58)). Frontier now supports multiple vLLM versions, including v0.28.0, with version-specific scheduling, operator profiling, and measurement tables ([PR#57](https://github.com/NetX-lab/Frontier/pull/57), [PR#72](https://github.com/NetX-lab/Frontier/pull/72), [PR#73](https://github.com/NetX-lab/Frontier/pull/73)). We also added a Roofline predictor and improved latency prediction for dense attention and MoE grouped GEMM ([PR#59](https://github.com/NetX-lab/Frontier/pull/59)).<br />
📍[2026/10] We released calibration skills for agents ([PR#48](https://github.com/NetX-lab/Frontier/pull/48)), an H200 profiling dataset ([PR#46](https://github.com/NetX-lab/Frontier/pull/46)), and end-to-end accuracy tests against vLLM ([PR#44](https://github.com/NetX-lab/Frontier/pull/44)). We also fixed simulation bugs in request preemption ([PR#38](https://github.com/NetX-lab/Frontier/pull/38)), the DP dummy run under PP+DP ([PR#44](https://github.com/NetX-lab/Frontier/pull/44)), and vLLM's DP load balancing ([PR#35](https://github.com/NetX-lab/Frontier/pull/35)).<br />
📍[2026/09] We've added basic support for AMD accelerators, GDN, and SGLang, see [PR#33](https://github.com/NetX-lab/Frontier/pull/33) and [PR#31](https://github.com/NetX-lab/Frontier/pull/31). Frontier now does a better job expressing complex model structures.<br />
📍[2026/08] Prefill-Decode Disaggregation (PDD) and Attention-FFN Disaggregation (AFD) support is available in the new release.<br />
📍[2026/07] We refactored the operator registration module to improve support and integration for diverse models and attn algorithms. More examples will be provided, including how to use Frontier for end-to-end simulation of a new/customized model.<br />
📍[2026/06] Initial version released, with support for co-located serving and modern optimizations.<br />

## Frontier Overview

Frontier is a discrete-event simulator for LLM serving. It tracks requests from arrival through scheduling, GPU execution, KV cache transfers, and token delivery. You can compare latency, throughput, and memory use across serving architectures and parallelism settings on a CPU before deploying to a GPU cluster.

<div align="left">
  <img src="figs/arch.png" alt="Frontier system architecture" width="760" />
</div>

### Key Features

- **Serving architectures.** Co-located serving runs prefill and decode on the same workers. PDD serving separates prefill from decode. PD-AF further splits decode into attention and FFN workers. Both disaggregated modes use sequential cluster processing.
- **Engine behavior.** Select a vLLM version to model its scheduling, CUDA Graph capture sizes, and KV transfer behavior. Frontier also supports SGLang-style scheduling for co-located serving.
- **Model architectures.** Simulate dense and mixture-of-experts (MoE) models, including the compressed attention in DeepSeek-V4-Flash and the sliding-window and sparse grouped-query attention in Step-5-Preview.
- **Runtime optimizations.** Study how chunked prefill, prefix caching, speculative decoding, and CUDA Graphs affect batch composition and request latency. The [CLI guide](docs/cli/README.md) lists supported combinations.
- **Performance prediction.** Use the [Roofline predictor](docs/cli/README.md#roofline-predictor-type) to estimate operator time from device peak rates, or [train predictors](docs/training/README.md) on measured profiles. Dense attention models account for query and context lengths. MoE grouped GEMM models can account for padding and active experts on each rank.

## Minimum Hardware Requirements

- **Simulation** runs on a CPU with Python 3.10 or later. The Roofline examples need no GPU, profiling tables, or trained predictors.
- **Profiling** requires access to the target GPUs. For distributed measurements, match the GPU count and topology to the parallel configuration being profiled.

## Use Cases

Our [paper](https://arxiv.org/abs/2605.21312) demonstrates four ways to use Frontier to explore serving designs.

<table align="center">
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>SLA-Aware Pareto Frontier Search</strong><br />
      Find the best serving architecture and parallelism configuration under TTFT and generation-speed constraints.<br /><br />
      <img src="figs/use_case_pareto_frontier.png" alt="SLA-aware Pareto frontier search" height="220" style="object-fit: contain; max-width: 100%;" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>Heterogeneous GPU Allocation</strong><br />
      Study when disaggregated role placement can turn cheaper GPU types into real cost efficiency while still meeting SLA targets.<br /><br />
      <img src="figs/use_case_heterogeneous_gpu_allocation.png" alt="Heterogeneous GPU allocation for disaggregated serving" height="220" style="object-fit: contain; max-width: 100%;" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>Stateful Reasoning Scheduler Validation</strong><br />
      Validate scheduling policies for multi-round reasoning workloads with hidden planning, tool calls, and prefix-cache continuity.<br /><br />
      <img src="figs/use_case_stateful_reasoning_scheduler.png" alt="Stateful reasoning scheduler validation" height="220" style="object-fit: contain; max-width: 100%;" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>Dynamic Reconfiguration for RL Rollouts</strong><br />
      Test whether switching parallelism layouts during rollout execution can reduce long-tail makespan before implementing it in a production stack.<br /><br />
      <img src="figs/use_case_rl_rollout_reconfiguration.png" alt="Dynamic parallelism reconfiguration for RL rollouts" height="220" style="object-fit: contain; max-width: 100%;" />
    </td>
  </tr>
</table>

## Projects Using Frontier

Frontier has also been used in the following projects:

<table align="center"> <tr> <th align="left">Work</th> <th align="left">Venue</th> <th align="left">Institutions</th> </tr> <tr> <td><a href="https://dl.acm.org/doi/abs/10.1145/3789240.3829124">Dynamic Compute and Network Orchestration for Disaggregated RL</a></td> <td>SIGCOMM&nbsp;'26</td> <td>CUHK, StepFun</td> </tr> <tr> <td><a href="https://arxiv.org/pdf/2611.12304v1">Evolving Infra: Agent-Adaptive LLM Serving at Scale</a></td> <td>arXiv</td> <td>Georgia Tech, UIUC, UC Berkeley, NVIDIA, OpenAI, MIT</td> </tr> <tr> <td><a href="https://arxiv.org/pdf/2612.14428">SHADOWSCHED: Optimizing LLM Scheduling Continually with In-Production Shadow Simulation</a></td> <td>arXiv</td> <td>IPADS SJTU, Alibaba Group</td> </tr> </table>

## Quick Start and Examples

From the repository root, install Frontier in a Python 3.10+ environment and run two online simulations on CPU.

```bash
python -m pip install -e ".[test]"
CASE_FILTER=co-location/online bash examples/architecture/run_roofline_matrix.sh -- --vllm_version v0.28.0
```

The script runs one dense model and one MoE model. Look for `Completed 2 roofline cases.` and check `request_metrics.csv` and `system_metrics.json` under `outputs/examples/roofline-matrix/`. Omit `CASE_FILTER` to run all 12 offline and online cases across the three architectures.

### Engine versions and measurements

`--vllm_version` selects the simulated engine behavior and the matching profiles under `data/profiling/vllm/<version>/`. The version guides list the hardware, models, and parallel configurations covered by each dataset.

| Version | Selected measurements included in v1.0 |
| --- | --- |
| [`v0.10.2`](docs/general/vllm-v0.10.2.md) (default) | Dense and MoE operator profiles across devices including H800 and H200. |
| [`v0.28.0`](docs/general/vllm-v0.28.0.md) | DeepSeek-V4-Flash attention, linear, MoE, and runtime overhead on H200, plus collective timings on H800 and H200. |
| [`step-5-preview`](docs/general/vllm-step-5-preview.md) | H800 and H200 collective timings and H200 NIXL reads. Compute profiles must be collected separately for trained prediction. |

For measured runs, choose profiles that match your engine, hardware, and workload. See the [profiling guide](docs/profiling/README.md) to collect new measurements, the [historical inventory](data/profiling/vllm/historical_allowlist.json) to check existing files, and [ADR 0003](docs/adr/0003-vllm-version-is-a-simulator-input.md) for how version selection works.

### Architecture examples

Current release-facing co-location, PDD, and AFD (i.e., pd-af) examples cover both offline and online workloads.

- `examples/architecture/co-location/online/moe_model_basic_online.sh`
- `examples/architecture/co-location/online/thinking_mode_basic_online.sh`
- `examples/architecture/pdd/offline/dense_model_basic.sh`
- `examples/architecture/pdd/online/dense_model_basic_online.sh`
- `examples/architecture/pd-af-disagg/offline/moe_model_ep.sh`
- `examples/architecture/pd-af-disagg/online/moe_cuda_graph_online.sh`

Dummy analytical smoke runs validate runtime plumbing. Use the [architecture examples](examples/architecture/README.md) to choose a workload and configure metrics.

```text
examples/
├── architecture/
│   ├── run_dummy_smoke_matrix.sh
│   ├── run_roofline_matrix.sh
│   ├── pdd/
│   │   ├── run_all.sh
│   │   ├── offline/
│   │   └── online/
│   ├── co-location/
│   │   ├── run_all.sh
│   │   ├── offline/
│   │   └── online/
│   └── pd-af-disagg/
│       ├── run_all.sh
│       ├── offline/
│       └── online/
├── fixtures/
└── profiling/
```

## Communication Backend

The architecture examples use `--cc_backend_config_type analytical`. Direct CLI runs default to `astra_sim_analytical`, a topology model inspired by ASTRA-Sim. For supported hardware and collective operations, select `--cc_backend_config_type measured` to use [measured communication times](docs/general/measured-communication.md).

To use the optional htsim backend (`--cc_backend_config_type collective_sim`), build the submodule first.

```bash
git submodule update --init --recursive frontier/cc_backend/backends/collective-sim
cd frontier/cc_backend/backends/collective-sim/sim
make -j"$(nproc)"
```

After building, verify that `frontier/cc_backend/backends/collective-sim/sim/datacenter/htsim_ndp` exists before selecting `--cc_backend_config_type collective_sim`.

If your host C++ runtime reports a GLIBC or GLIBCXX mismatch, rebuild the optional backend in the target runtime:

```bash
make -B -j"$(nproc)"
```

## Environment and Docker

For CPU simulation, use the editable install above or create the `frontier` Conda environment from [environment.yml](environment.yml).

For GPU profiling, use a separate environment with the vLLM build required by the selected version. The supplied [profiling environment](environment_profiling.yml) targets the vLLM 0.10 series.

```bash
conda env create -f environment_profiling.yml
conda activate frontier-profiling
```

Pass `--vllm_version` when calling a profiler directly. The [profiling examples](examples/profiling/README.md) accept `VLLM_VERSION` and default to `v0.10.2`.

To open a GPU-enabled shell with the repository mounted, use the public Docker image.

```bash
docker pull fengyicheng/frontier-env
docker run --rm --gpus all --shm-size 16g \
  --tmpfs /workspace/frontier/outputs \
  --tmpfs /workspace/frontier/cache \
  -v "$PWD":/workspace/frontier \
  -w /workspace/frontier \
  fengyicheng/frontier-env bash
```

## Roadmap

Future work includes broader engine support (including TensorRT-LLM), more model families such as Kimi, and additional hierarchical KV cache backends. We also plan to expand profiling coverage across GPUs and speed up simulations of disaggregated serving.

## Acknowledgments

Frontier is mainly built on top of Vidur. The following great systems have been referenced or adapted as runtime backends. We sincerely thank all the developers for their contributions to the community!

- [**Vidur**](https://github.com/microsoft/vidur)
- [**ASTRA-Sim**](https://github.com/astra-sim/astra-sim)
- [**htsim**](https://github.com/Broadcom/csg-htsim)
- [**AIConfigurator**](https://github.com/ai-dynamo/aiconfigurator)

## Citation

If you use this repo in your research, please cite our arXiv paper:

```bibtex
@article{feng2026frontier,
  title={Frontier: Towards Comprehensive and Accurate LLM Inference Simulation},
  author={Feng, Yicheng and Tan, Xin and Deng, Yangtao and Jiang, Yimin and Zhu, Yibo and Xu, Hong},
  journal={arXiv preprint arXiv:2605.21312},
  year={2026}
}
```

## Contact

Email **Yicheng Feng** (<yichengfeng@link.cuhk.edu.hk>) or **Hong Xu** (<hongxu@cuhk.edu.hk>) if you have any questions.

Feedback, issues, and PRs are highly welcome. We welcome your contributions!

<div align="left">
  <img src="figs/lark.png" alt="Lark" width="100" />
</div>

## License

This project is licensed under the MIT license - see the [LICENSE](LICENSE) file for details.
