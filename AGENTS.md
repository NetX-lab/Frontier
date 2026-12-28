# Frontier: LLM Inference Simulator (Co-location + PDD + PD-AF Release)

## Release Status: `v1.0`

- Current public branch supports `co-location`, sequential PDD / `pd-disaggregation`, and sequential PD-AF / `pd-af-disaggregation`.
- The public co-location, PDD, and PD-AF examples explicitly select `--cc_backend_config_type analytical` for one-click smoke runs using the built-in analytical model.
- Direct CLI/config construction defaults to `astra_sim_analytical`; pass `--cc_backend_config_type analytical` to match the public examples.
- Build the optional `collective_sim` or `simai` submodule only when selecting that backend.

Frontier is a modular **discrete-event simulator (DES)** for large language model (LLM) inference. Frontier `v1.0` supports the **co-location** architecture, sequential **PDD / `pd-disaggregation`**, and sequential **PD-AF / `pd-af-disaggregation`**. PD-AF uses separate `PREFILL`, `DECODE_ATTN`, and `DECODE_FFN` roles with KV and M2N transfer events.

PDD public release execution is sequential-only: `pd-disaggregation` aborts unless `--no-enable_parallel_clusters`. PD-AF parallel cluster processing remains unsupported; PD-AF runs must also use `--no-enable_parallel_clusters`.

Why parallel cluster processing is not a release path:

The parallel PDD implementation remains covered by internal correctness tests but is not a supported release path.

Parallel processing was also measured slower than sequential processing on a MoE model with 64 experts. Post-ISSUE-022 five-pair MoE-64 measurements observed paired-median slowdowns of 35.29% for Simulator.run() and 24.81% for shell E2E.

The reason is structural. With globally unique full priorities, preloaded arrivals, and no asynchronous event source outside event handlers, the current total-order gate admits one handler at a time. Parallel threads therefore add coordination overhead without handler overlap.

Other unsupported experimental surfaces still fail fast with explicit configuration errors.

This AGENTS.md release guide is intended to be the **authoritative entry point** for users and developers. Older documents in the repo may contain deeper narrative explanations but may lag behind the current code.

## Contents

- [What Frontier Simulates](#what-frontier-simulates)
- [Key Features](#key-features)
- [Supported System Architectures & Mode Compatibility](#supported-system-architectures--mode-compatibility)
- [Repository Layout](#repository-layout)
- [User Guides](#user-guides)
- [Install / Environment](#install--environment)
- [Docker Environment](#docker-environment)
- [Quick Start: Run a Simulation](#quick-start-run-a-simulation)
- [Examples](#examples)
- [Configuration Model](#configuration-model)
- [vLLM Parallel Semantics and Frontier Mapping](#vllm-parallel-semantics-and-frontier-mapping)
- [System Architecture](#system-architecture)
- [Metrics & Outputs](#metrics--outputs)
- [Canonical TTFT Contract for Frontier vs vLLM V1 Online Alignment](#canonical-ttft-contract-for-frontier-vs-vllm-v1-online-alignment)
- [Training (Execution-Time & Network Models)](#training-execution-time--network-models)
- [Profiling Utilities](#profiling-utilities)
- [Development Gates](#development-gates)
- [Tests](#tests)
- [Contributing](#contributing)
- [License](#license)
- [Other Documentation](#other-documentation)

## What Frontier Simulates

Frontier models an LLM serving system as a set of clusters and replicas processing incoming requests over time. It uses a DES event loop to represent:

- **Request arrival** and workload generation (synthetic or trace-based)
- **Hierarchical scheduling** (global → cluster → replica → pipeline stage)
- **Execution time prediction** for model operations (ML-driven, roofline, or “dummy mode”)
- **MoE execution modeling**, including Expert Parallelism (EP) synchronization and token imbalance
- **Speculative decoding / MTP runtime modeling** for supported `spec_decode` methods
- **Prefix caching** with block-hash-based KV reuse on supported schedulers

## Key Features

- `co-location`, sequential `pd-disaggregation`, and sequential `pd-af-disaggregation` system architectures for this release
- Runtime guards for parallel PDD, parallel PD-AF, and unsupported research surfaces
- MoE support (EP synchronization, routing and imbalance modeling)
- Speculative decoding support via `frontier/spec_decode/` and `ReplicaConfig.speculative_decoding_config` on supported co-location/PDD paths
- Prefix caching for supported replica schedulers (`vllm_v1`, `sglang`) on supported co-location/PDD paths
- PD-AF dense, MoE, EP>1, and global CUDA Graph one-click examples in offline and online modes
- Pluggable **communication-cost backend**:
  - Analytical backend (default selected by public examples)
  - ASTRA-Sim-inspired analytical backend (direct CLI/config default)
  - Collective-sim topology-aware backend (optional; requires explicit `--cc_backend_config_type collective_sim`)
  - `measured` interpolates vLLM collective device times from `summary.csv` for supported uniform transfers.
  - `simai` runs the optional SimAI ns-3 network simulator on the CPU for uniform tensor-parallel (TP) collectives on one H800 node.
  - Vidur (sklearn-based) backend trained on profiling data
- Roofline predictor type (`--execution_time_predictor_config_type roofline`): operator times from device peak rates, without profiling tables, training or a predictor cache
- Detailed metrics collection + optional plots
- Dual-track WebUI. Track A (`ui/calibration/`) is a static end-to-end (E2E) accuracy dashboard. Track B (`ui/studio/`) runs locally via `frontier-ui` and includes the Telemetry Explorer, Live Runtime, Preset & Config Studio, and Run Monitor. The runtime timeline is off by default.
- Optional per-cluster **event logging** for debugging

## Supported System Architectures & Mode Compatibility

This release supports three runtime architectures:

- `co-location`: Monolithic mode with a single cluster.
- `pd-disaggregation`: Sequential PDD mode with separate `PREFILL` and unified `DECODE` clusters. Public examples use `--no-enable_parallel_clusters`.
- `pd-af-disaggregation`: Sequential PD-AF mode with separate `PREFILL`, `DECODE_ATTN`, and `DECODE_FFN` clusters. Public examples use `--no-enable_parallel_clusters`.

The CLI/config parser still accepts the historical `sys_arch` choices so existing parameter parsing structures remain stable. Runtime behavior is stricter:

- `offline + co-location` is supported.
- `online + co-location` is supported where the selected scheduler/runtime path supports online mode.
- `offline + pd-disaggregation` is supported with `--no-enable_parallel_clusters`.
- `online + pd-disaggregation` is supported with `--no-enable_parallel_clusters`.
- `offline + pd-af-disaggregation` is supported with `--no-enable_parallel_clusters`.
- `online + pd-af-disaggregation` is supported with `--no-enable_parallel_clusters`.
- `pd-disaggregation` aborts unless `--no-enable_parallel_clusters` is provided.
- `pd-af-disaggregation` aborts unless `--no-enable_parallel_clusters` is provided.

Important runtime constraints:

- `sglang` is available only for `co-location` / `MONOLITHIC`.
- `decode_cuda_graph_mode` is intended for `co-location` and `pd-disaggregation`.
- PD-AF CUDA Graph examples use `--use_cuda_graph`, not `--decode_cuda_graph_mode`.
- PD-AF does not support Thinking Mode, Speculative Decoding / MTP, or Prefix Caching in `pre-release-v0.4`.
- When speculative decoding is enabled, Frontier currently requires `decode_cuda_graph_mode='none'` unless the diagnostic opt-in is explicitly enabled.

## Repository Layout

Top-level directories you will commonly use:

- `frontier/`: simulator source code (the Python package)
- `ui/`: static calibration dashboard and local Studio application
- `skills/`: agent workflows, including `skills/frontier-calibration/` for comparing predictions with native runs
- `GLOSSARY.md`: definitions of Frontier terms
- `data/`: profiling datasets and model config assets consumed by predictors/backends
- `docs/`: user guides for CLI usage, profiling, and predictor training
- `examples/`: runnable shell scripts demonstrating various features (see [Examples](#examples))
- `tests/`: many runnable scripts (bash + python) used as integration/validation harnesses
- `frontier/cc_backend/backends/collective-sim/`: optional backend submodule, required only for explicit `collective_sim` runs
- `cache/`: generated sklearn model caches and predictor caches when training / caching is enabled
- `frontier/cc_backend/backends/simai/`: optional SimAI submodule for `simai` runs

Core `frontier/` subpackages (high-level):

- `frontier/config/`: dataclass-based configuration system + CLI flattening
- `frontier/entities/`: `Request`, `Batch`, `Cluster`, `Replica`, etc.
- `frontier/events/`: DES events that drive the simulation
- `frontier/scheduler/`: hierarchical schedulers (global/cluster/replica/stage). See [expert parallelism and scheduling](frontier/scheduler/README.md).
- `frontier/execution_time_predictor/`: sklearn-based latency predictors and MoE support
- `frontier/cc_backend/`: communication-cost backend (`collective_sim`, `astra_sim_analytical`, `analytical`, `vidur`, `measured`, `simai`)
- `frontier/measurement_contracts/`: shared definitions for profiling inputs and runtime measurements
- `frontier/operator_work/`: operator work estimates and roofline calculations
- `frontier/provenance/`: profiling asset identity, publication and validation
- `frontier/kv_cache_transfer/`: analytical and measured KV transfer predictors
- `frontier/m2n_transfer/`: activation transfer prediction between attention and FFN roles
- `frontier/metrics/`: metrics store, plots, traces. See [stage and request metrics](frontier/metrics/README.md).
- `frontier/training/`: model training CLI for predictors
- `frontier/profiling/`: utilities for collecting profiling data
- `frontier/spec_decode/`: speculative decoding / MTP helpers and runtime contracts

Entry points:

- `python -m frontier.main`: run a simulation
- `python -m frontier.training`: train prediction models
- `python -m frontier.training.cli`: train prediction models
- `frontier-ui`: launch the local Studio server (`ui.studio.server.cli:main`)

## User Guides

Use this guide for the project overview and installation path. Use the focused guides below when running a workflow:

| Guide                      | Use                                                                                                                           |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `docs/cli/README.md`       | CLI environment, supported architecture examples, direct `frontier.main` flags, metrics output, and release guards.                    |
| `docs/profiling/README.md` | Public profiling wrappers, typed operator metadata, Chunked Prefill attention profiling, output taxonomy, and simulator CSV smokes.    |
| `docs/training/README.md`  | Standalone predictor training, typed E2E admission, cache management, and on-demand predictor training behavior.                       |
| `docs/roadmap/README.md`   | Current release-hardening priorities and longer-term modeling work.                                                                    |
| `docs/profiling/ROCM_MI355X.md` | ROCm / MI355X profiling runbook, including standard GDN profiling.                                                               |
| `docs/general/vllm-<version>.md` | Behavior, setting defaults, checked-in measured data and limits of each `--vllm_version`: `v0.10.2`, `v0.28.0` and `step-5-preview`. |
| [ui/README.md](ui/README.md) | Build the calibration dashboard, launch Studio and run UI checks. |
| [docs/general/measured-communication.md](docs/general/measured-communication.md) | Select measured collective curves and check their supported ranges. |
| [docs/general/step5-measured-nixl.md](docs/general/step5-measured-nixl.md) | Configure measured PDD NIXL reads. |
| [docs/profiling/step5-collectives.md](docs/profiling/step5-collectives.md) | Plan and collect Step-5-Preview TP and DP measurements. |
| [skills/README.md](skills/README.md) | Compare Frontier with a reference engine and investigate prediction errors. |

The release examples remain under `examples/`. The `docs/` guides explain how to adapt those examples into custom commands without starting from the full dataclass-generated CLI surface.

## Install / Environment

### Python

Frontier is a Python project with a minimal top-level `pyproject.toml` for the public release surface.

For conda users, start from the checked-in minimal release environment:

```bash
conda env create -f environment.yml
conda activate frontier
```

For local development, install the package in editable mode or run scripts with `PYTHONPATH=$PWD` from the repo root.

```bash
python -m pip install -e ".[test]"
export PYTHONPATH=$PWD
```

### Key dependencies

A minimal environment that can import and run the simulator typically needs:

- `numpy`, `pandas`, `scipy`
- `pyyaml` and `tqdm`
- `scikit-learn` (sklearn-based predictors/backends)
- `plotly` (metrics/plotting; currently imported by default)
- `fasteners` and `ddsketch` (predictor cache locking and metric CDF sketches)
- `pytest` for the release sanity tests

Common optional dependencies depending on what you run:

- `wandb` (optional; required only when W&B logging is explicitly configured)
- `matplotlib` (some analysis/visualization scripts)
- `torch` and GPU-specific packages for real GPU profiling runs

The minimal `environment.yml` intentionally does not include large GPU packages such as `torch`, `vllm`, `flashinfer-python`, or `triton`. Those are profiling/alignment dependencies and should be installed only in a dedicated GPU profiling environment.

### Optional WebUI

From the repository root, run `pip install -e ".[ui]"` to install `fastapi` and `uvicorn` without changing `environment.yml`. Follow [ui/README.md](ui/README.md) to install frontend dependencies and build Studio, then run `frontier-ui --outputs-dir outputs/`.

### Measured and SimAI backend setup

- For `--cc_backend_config_type measured`, supply a matching [collective summary](docs/general/measured-communication.md) via `--measured_cc_backend_config_summary_csv_path` or use the versioned default.
- For `--cc_backend_config_type simai`, follow the [CLI build instructions](docs/cli/README.md) to initialize `frontier/cc_backend/backends/simai/`, SimCCL and ns-3, then build as a non-root user with Python 3, CMake and a C++ compiler.

### Optional collective-sim backend build

The co-location example suite uses `--cc_backend_config_type analytical` and does not require the `collective_sim` binary. Direct CLI experiments may explicitly select `astra_sim_analytical`; initialize and build the `collective_sim` submodule only when you explicitly select `--cc_backend_config_type collective_sim`:

```bash
git submodule update --init --recursive frontier/cc_backend/backends/collective-sim
cd frontier/cc_backend/backends/collective-sim/sim
make -j"$(nproc)"
```

If the binary exists but was built on a different host or against an incompatible `GLIBC`, rebuild it in the current runtime:

```bash
cd frontier/cc_backend/backends/collective-sim/sim
make -B -j"$(nproc)"
```

### Dedicated GPU profiling environment

The simulator can run from the minimal `environment.yml`, but real GPU profiling needs heavier dependencies. Use the dedicated profiling file when collecting operator timing data:

```bash
conda env create -f environment_profiling.yml
conda activate frontier-profiling
python -m pip install -e ".[test]"
export PYTHONPATH=$PWD
```

`environment_profiling.yml` intentionally includes `vllm`, `flashinfer-python`, `torch`, `triton`, and `cuda-nvcc`. If you already have an existing environment with `vllm` and `flashinfer` configured, you can use that existing environment for profiling instead of creating a new one; make sure `PYTHONPATH` points at this repository and run the profiling entry points from the repo root.

### FlashInfer JIT and `nvcc`

FlashInfer JIT compilation requires a working `nvcc` and linkable CUDA runtime libraries. The profiling environment installs `cuda-nvcc`, `cuda-cudart`, and `cuda-cudart-dev` from conda-forge so FlashInfer can compile and link kernels inside the Conda environment. If profiling fails with an error that mentions missing CUDA compiler tools, first check `CUDA_HOME`; a stale host path such as `/usr/local/cuda-*` can override the Conda toolchain. If the linker fails with `cannot find -lcudart`, make the Conda runtime library directory visible to the compiler and dynamic linker:

```bash
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CONDA_PREFIX/bin:$PATH"
export LIBRARY_PATH="$CONDA_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Recommended verification:

```bash
conda run -n frontier-profiling bash -c '
  export CUDA_HOME="$CONDA_PREFIX"
  export LIBRARY_PATH="$CONDA_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  which nvcc
  nvcc --version
  python - <<"PY"
from torch.utils.cpp_extension import CUDA_HOME
import torch
import flashinfer
print("torch_cuda", torch.version.cuda)
print("cpp_extension_CUDA_HOME", CUDA_HOME)
print("flashinfer", flashinfer.__version__)
PY
'
```

## Docker Environment

A pre-built image is available for release validation and for users who want an image-specific environment rather than local Conda setup. Pull the image first:

```bash
docker pull fengyicheng/frontier-env
```

Run a container by mounting the local repository into `/workspace/frontier`:

```bash
docker run --rm --gpus all \
  --shm-size 16g \
  -v "$PWD":/workspace/frontier:ro \
  --tmpfs /workspace/frontier/outputs:mode=775 \
  --tmpfs /workspace/frontier/cache:mode=775 \
  -w /workspace/frontier \
  -e PYTHONPATH=/workspace/frontier \
  -e PYTHONDONTWRITEBYTECODE=1 \
  fengyicheng/frontier-env \
  bash -lc '
    if [ -z "${FRONTIER_DOCKER_PYTHON:-}" ]; then
      FRONTIER_DOCKER_PYTHON="$(find / -path "*/envs/vidur_te/bin/python" \( -type f -o -type l \) 2>/dev/null | sort | head -n 1)"
    fi
    if [ -z "$FRONTIER_DOCKER_PYTHON" ]; then
      echo "Python executable not found inside the container. Set FRONTIER_DOCKER_PYTHON=/path/to/python." >&2
      exit 1
    fi
    "$FRONTIER_DOCKER_PYTHON" -c "import pytest"
    "$FRONTIER_DOCKER_PYTHON" -m pytest tests/unit/test_examples_pdd_scripts.py -q -p no:cacheprovider
  '
```

`FRONTIER_DOCKER_PYTHON` is the image-specific Python executable. The command above discovers the `vidur_te` environment automatically inside `fengyicheng/frontier-env`; if you build or use a different image, replace this path discovery by setting `FRONTIER_DOCKER_PYTHON` to the Python executable inside that image. The `--tmpfs` mounts keep generated `outputs` and `cache` files out of the read-only source mount during smoke tests.

### Docker troubleshooting and common pitfalls

- **NVIDIA Container Toolkit**: GPU access requires the NVIDIA Container Toolkit on the host. If `--gpus all` fails, verify the toolkit installation and run `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi` or an equivalent CUDA base image test.
- **Shared memory**: Heavy GPU workloads, multiprocessing, and profiling can need more shared memory than Docker's default. Keep `--shm-size 16g` or increase it for multi-GPU runs.
- **driver compatibility**: The host NVIDIA driver must be compatible with the CUDA runtime in the container. If imports work but CUDA initialization fails, compare host `nvidia-smi` output with the image CUDA version.
- **Mounted repository permissions**: The recommended command mounts the repo read-only and uses `--tmpfs /workspace/frontier/outputs` plus `--tmpfs /workspace/frontier/cache` for generated files. Remove `:ro` only when intentionally editing inside the container.

## Quick Start: Run a Simulation

Because the CLI is generated from dataclasses, the flag set is large. The most reliable workflow is:

1. Start from an existing script in `examples/` or `tests/`.
2. Replace only the parameters you need.

### Example: Dense co-location using dummy execution time

The co-location dense examples are intended to be runnable without profiling data. The example suite defaults to `--cc_backend_config_type analytical`, so it does not require the optional `collective_sim` binary. If you explicitly select `--cc_backend_config_type collective_sim`, build the collective-sim binary first and verify `frontier/cc_backend/backends/collective-sim/sim/datacenter/htsim_ndp` exists before running:

```bash
# From repo root
export PYTHONPATH=$PWD
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1

bash examples/architecture/co-location/offline/dense_model_basic.sh
```

### Example: MoE co-location

Use the MoE co-location wrappers for shared-domain MoE smoke runs. These wrappers default to `--cc_backend_config_type analytical`; `collective_sim` remains an explicit opt-in backend:

```bash
export PYTHONPATH=$PWD
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1

bash examples/architecture/co-location/offline/moe_model_basic.sh
```

### Example: Dense PDD

The PDD dense example is also runnable without profiling data. It uses sequential PDD through `--no-enable_parallel_clusters` and writes the same CSV/JSON metrics artifacts as the co-location examples:

```bash
export PYTHONPATH=$PWD
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1

bash examples/architecture/pdd/offline/dense_model_basic.sh
```

### Example: PD-AF dense and MoE

The sequential PD-AF examples use three role clusters and analytical transfer models. The CUDA Graph recipes exercise the PD-AF global `use_cuda_graph` path:

```bash
export PYTHONPATH=$PWD
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1

bash examples/architecture/pd-af-disagg/offline/dense_model_basic.sh
bash examples/architecture/pd-af-disagg/offline/moe_model_ep.sh
bash examples/architecture/pd-af-disagg/online/moe_cuda_graph_online.sh
```

## Examples

The release-supported example surface is split between runtime architecture recipes and profiling recipes:

```text
examples/
├── README.md
├── fixtures/
│   └── prefix_cache_shared_session_trace.csv
├── architecture/
│   ├── README.md
│   ├── run_dummy_smoke_matrix.sh
│   ├── run_roofline_matrix.sh
│   ├── pdd/
│   │   ├── run_all.sh
│   │   ├── dense_model_basic.sh
│   │   ├── offline/
│   │   │   ├── dense_model_basic.sh
│   │   │   ├── moe_model_basic.sh
│   │   │   ├── thinking_mode_basic.sh
│   │   │   ├── moe_spec_dec.sh
│   │   │   └── moe_prefix_caching.sh
│   │   └── online/
│   │       ├── dense_model_basic_online.sh
│   │       ├── moe_model_basic_online.sh
│   │       ├── thinking_mode_basic_online.sh
│   │       ├── moe_spec_dec_online.sh
│   │       └── moe_prefix_caching_online.sh
│   ├── co-location/
│   │   ├── run_all.sh
│   │   ├── offline/
│   │   │   ├── dense_model_basic.sh
│   │   │   ├── moe_model_basic.sh
│   │   │   ├── thinking_mode_basic.sh
│   │   │   ├── moe_spec_dec.sh
│   │   │   └── moe_prefix_caching.sh
│   │   └── online/
│   │       ├── dense_model_basic_online.sh
│   │       ├── moe_model_basic_online.sh
│   │       ├── thinking_mode_basic_online.sh
│   │       ├── moe_spec_dec_online.sh
│   │       └── moe_prefix_caching_online.sh
│   └── pd-af-disagg/
│       ├── run_all.sh
│       ├── offline/
│       │   ├── dense_model_basic.sh
│       │   ├── moe_model_basic.sh
│       │   ├── moe_model_ep.sh
│       │   ├── dense_cuda_graph.sh
│       │   └── moe_cuda_graph.sh
│       └── online/
│           ├── dense_model_basic_online.sh
│           ├── moe_model_basic_online.sh
│           ├── moe_model_ep_online.sh
│           ├── dense_cuda_graph_online.sh
│           └── moe_cuda_graph_online.sh
└── profiling/
    ├── README.md
    ├── profile_linear_op.sh
    ├── profile_attention_chunked_prefill.sh
    ├── profile_moe.sh
    ├── smoke_metadata.sh
    ├── smoke_simulator_dense_csv.sh
    └── smoke_simulator_moe_csv.sh
```

PDD recipes:

| Script                                                        | Purpose                                  | Default runtime behavior                                                                                       |
| ------------------------------------------------------------- | ---------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `examples/architecture/pdd/run_all.sh`                        | Full PDD suite                           | Runs all five offline PDD cases and all five online PDD cases                                                  |
| `examples/architecture/pdd/offline/dense_model_basic.sh`      | Offline dense PDD baseline               | Sequential `pd-disaggregation`, analytical backend, Chunked Prefill enabled, CSV/JSON metrics enabled          |
| `examples/architecture/pdd/offline/moe_model_basic.sh`        | Offline MoE PDD baseline                 | Sequential `pd-disaggregation`, shared-domain MoE invariant, Chunked Prefill enabled, CSV/JSON metrics enabled |
| `examples/architecture/pdd/offline/thinking_mode_basic.sh`    | Offline Thinking Mode PDD smoke          | Thinking Mode enabled and records prefill-to-decode KV transfer handoffs                                       |
| `examples/architecture/pdd/offline/moe_spec_dec.sh`           | Offline MoE PDD Speculative Decoding/MTP | Speculative Decoding / MTP enabled, `decode_cuda_graph_mode=none` to avoid the current runtime conflict        |
| `examples/architecture/pdd/offline/moe_prefix_caching.sh`     | Offline MoE PDD Prefix Caching recipe    | Prefix Caching enabled against `examples/fixtures/prefix_cache_shared_session_trace.csv`                       |
| `examples/architecture/pdd/online/dense_model_basic_online.sh` | Online dense PDD baseline                | Mirrors the dense offline case with `--simulation_mode online`                                                 |
| `examples/architecture/pdd/online/moe_model_basic_online.sh`  | Online MoE PDD baseline                  | Mirrors the MoE offline case with `--simulation_mode online`                                                   |
| `examples/architecture/pdd/online/thinking_mode_basic_online.sh` | Online Thinking Mode PDD smoke        | Mirrors the Thinking Mode offline case with `--simulation_mode online`                                         |
| `examples/architecture/pdd/online/moe_spec_dec_online.sh`     | Online MoE PDD Speculative Decoding/MTP  | Mirrors the speculative decoding offline case with `--simulation_mode online`                                  |
| `examples/architecture/pdd/online/moe_prefix_caching_online.sh` | Online MoE PDD Prefix Caching recipe   | Replays the same prefix-cache fixture with `--simulation_mode online`                                          |

`examples/architecture/pdd/dense_model_basic.sh` is a top-level shortcut to the offline dense PDD case. `examples/architecture/run_dummy_smoke_matrix.sh` runs the smallest dense and MoE cases of all three architectures, offline and online, in dummy predictor mode; `CASE_FILTER=co-location/online` selects a subset. `examples/architecture/run_roofline_matrix.sh` runs the same 12 cases with the roofline predictor type and takes the same `CASE_FILTER`.

Co-location recipes:

| Script                                                                   | Purpose                                       | Default runtime behavior                                                                                                            |
| ------------------------------------------------------------------------ | --------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `examples/architecture/co-location/run_all.sh`                           | Full co-location suite                        | Runs all five offline cases and all five online cases                                                                               |
| `examples/architecture/co-location/offline/dense_model_basic.sh`         | Offline dense co-location baseline            | `--cc_backend_config_type analytical`, `decode_cuda_graph_mode=full_decode_only`, Chunked Prefill enabled, CSV/JSON metrics enabled |
| `examples/architecture/co-location/offline/moe_model_basic.sh`           | Offline MoE co-location baseline              | `--cc_backend_config_type analytical`, shared-domain MoE invariant, Chunked Prefill enabled, CSV/JSON metrics enabled               |
| `examples/architecture/co-location/offline/thinking_mode_basic.sh`       | Offline Thinking Mode co-location smoke       | `--cc_backend_config_type analytical`, Thinking Mode enabled, CSV/JSON metrics enabled                                              |
| `examples/architecture/co-location/offline/moe_spec_dec.sh`              | Offline MoE Speculative Decoding / MTP recipe | Speculative Decoding / MTP enabled, `decode_cuda_graph_mode=none` to avoid the current runtime conflict                             |
| `examples/architecture/co-location/offline/moe_prefix_caching.sh`        | Offline MoE Prefix Caching recipe             | Prefix Caching enabled against `examples/fixtures/prefix_cache_shared_session_trace.csv`                                            |
| `examples/architecture/co-location/online/dense_model_basic_online.sh`   | Online dense co-location baseline             | Mirrors the dense offline case with `--simulation_mode online`                                                                      |
| `examples/architecture/co-location/online/moe_model_basic_online.sh`     | Online MoE co-location baseline               | Mirrors the MoE offline case with `--simulation_mode online`                                                                        |
| `examples/architecture/co-location/online/thinking_mode_basic_online.sh` | Online Thinking Mode co-location smoke        | Mirrors the Thinking Mode offline case with `--simulation_mode online`                                                              |
| `examples/architecture/co-location/online/moe_spec_dec_online.sh`        | Online MoE Speculative Decoding / MTP recipe  | Mirrors the speculative decoding offline case with `--simulation_mode online`                                                       |
| `examples/architecture/co-location/online/moe_prefix_caching_online.sh`  | Online MoE Prefix Caching recipe              | Replays the same prefix-cache fixture with `--simulation_mode online`                                                               |

PD-AF recipes:

| Script | Purpose | Default runtime behavior |
|--------|---------|--------------------------|
| `examples/architecture/pd-af-disagg/run_all.sh` | Full PD-AF suite | Runs five offline and five online sequential PD-AF cases |
| `examples/architecture/pd-af-disagg/offline/dense_model_basic.sh` | Offline dense PD-AF baseline | Dense-safe topology, analytical KV/M2N, dummy predictor |
| `examples/architecture/pd-af-disagg/offline/moe_model_basic.sh` | Offline MoE PD-AF baseline | EP=1 three-role topology, analytical KV/M2N, dummy predictor |
| `examples/architecture/pd-af-disagg/offline/moe_model_ep.sh` | Offline MoE EP baseline | Legal EP=2 domains with fail-fast topology checks |
| `examples/architecture/pd-af-disagg/offline/dense_cuda_graph.sh` | Offline dense CUDA Graph | Global `--use_cuda_graph` with capture sizes `8 16 32 64` |
| `examples/architecture/pd-af-disagg/offline/moe_cuda_graph.sh` | Offline MoE CUDA Graph | EP=1 MoE with the same global CUDA Graph contract |
| `examples/architecture/pd-af-disagg/online/dense_model_basic_online.sh` | Online dense PD-AF baseline | Mirrors the dense offline case with online arrivals |
| `examples/architecture/pd-af-disagg/online/moe_model_basic_online.sh` | Online MoE PD-AF baseline | Mirrors the MoE offline case with online arrivals |
| `examples/architecture/pd-af-disagg/online/moe_model_ep_online.sh` | Online MoE EP baseline | Mirrors the legal EP=2 offline topology |
| `examples/architecture/pd-af-disagg/online/dense_cuda_graph_online.sh` | Online dense CUDA Graph | Dense online path with global CUDA Graph |
| `examples/architecture/pd-af-disagg/online/moe_cuda_graph_online.sh` | Online MoE CUDA Graph | MoE online path with global CUDA Graph |

Quick start with examples:

```bash
# Basic PDD example
bash examples/architecture/pdd/offline/dense_model_basic.sh

# Full PDD suite
bash examples/architecture/pdd/run_all.sh

# Full PD-AF suite
bash examples/architecture/pd-af-disagg/run_all.sh

# Basic co-location (monolithic) MoE example
bash examples/architecture/co-location/offline/moe_model_basic.sh

# Advanced MoE recipes
bash examples/architecture/co-location/offline/moe_spec_dec.sh
bash examples/architecture/co-location/offline/moe_prefix_caching.sh
```

All public architecture examples default to `--cc_backend_config_type analytical` and pass the selected backend explicitly. Thinking Mode, Speculative Decoding / MTP, and Prefix Caching examples are limited to the supported co-location/PDD paths described above. `collective_sim` is optional: build `frontier/cc_backend/backends/collective-sim/sim/datacenter/htsim_ndp` only when you explicitly select `--cc_backend_config_type collective_sim`.

Dummy mode (`--random_forrest_execution_time_predictor_config_enable_dummy_mode`) skips ML predictor training and profiling metadata loading; it is suitable for structural smoke tests, not realistic latency prediction. In particular, dummy-mode evidence is not trained numerical parity. For production simulations, disable dummy mode and provide matching CSV datasets under `data/profiling/vllm/<version>/compute/<device>/<model>/`.

The roofline predictor type (`--execution_time_predictor_config_type roofline`) is the third way to run without trained predictors: it estimates each operator's time from the device's peak arithmetic rate and memory bandwidth and reads no profiling table. Its result is an idealized estimate, not a guaranteed bound and not calibration evidence. `docs/cli/README.md` ("Roofline predictor type") lists its three settings, the configurations it rejects at start-up, and how to read its output.

Profiling examples cover three operator classes and write to the canonical compute taxonomy:

```bash
bash examples/profiling/profile_linear_op.sh --dry-run
bash examples/profiling/profile_attention_chunked_prefill.sh --dry-run
bash examples/profiling/profile_moe.sh --dry-run
bash examples/profiling/smoke_simulator_dense_csv.sh
bash examples/profiling/smoke_simulator_moe_csv.sh
```

PNG plot export is optional and requires `kaleido`. If `kaleido` is not installed, Plotly may warn about image export, but CSV/JSON metrics are still produced.

See `examples/README.md`, `examples/architecture/README.md`, and `examples/profiling/README.md` for full documentation.

## Configuration Model

Frontier uses nested dataclasses for configuration (see `frontier/config/config.py`). CLI parsing is implemented by flattening the nested dataclasses into a large set of `--<field>` flags (see `frontier/config/flat_dataclass.py`).

Practical implications:

- Many flags look like `--cluster_config_<subconfig>_<field>` for co-location settings.
- Polymorphic configs use an explicit `*_type` field (e.g., request generator type).
- `--vllm_version` selects `v0.10.2` (default), `v0.28.0` or `step-5-preview`. In [frontier/config/vllm_versions.py](frontier/config/vllm_versions.py), `VllmSimulatorSpec` centralizes behavior variants, setting defaults and allowlists, `collective_scaling_factors` and `known_deviations` for each version. Default profiling inputs come from `data/profiling/vllm/<version>/`.
- Defaults exist for many fields, but some options may be required depending on which config objects are instantiated.
- `--cc_backend_config_type` selects the communication backend. Its options use the corresponding prefix, such as `--analytical_cc_backend_config_*`, `--collective_sim_cc_backend_config_*`, `--astra_sim_analytical_cc_backend_config_*`, `--vidur_cc_backend_config_*`, `--measured_cc_backend_config_*` or `--simai_cc_backend_config_*`.
- For cross-server H800 runs with `collective_sim`, opt into the 16-channel profile with `--collective_sim_cc_backend_config_scenario_profile h800_rail --collective_sim_cc_backend_config_nchannels 16`. The `KnownDeviation` record `collective_sim_h800_calibration` reports that 833/990 predictions (84.14%) across `v0.28.0` and `step-5-preview` fell within 20% of measured time. Further H800 calibration is paused.
- With `collective_sim`, use `--collective_sim_cc_backend_config_single_server_price_source measured` to read measured times for collectives whose ranks all reside on one server.
- Every CC backend multiplies a predicted collective time by the factor declared under its `<role>_<domain>_<operation>` key in `collective_scaling_factors`, for rare long stalls and queue waits that measurements show. The default table belongs to the simulated vLLM version: `step-5-preview` declares `decode_dp_allgather` = `1.05`, and `v0.10.2` and `v0.28.0` declare no factor. Undeclared collectives keep their price. A table passed with `--<backend>_cc_backend_config_collective_scaling_factors '<json>'` replaces the default (see `docs/cli/README.md`).
- PDD cluster-specific parser fields such as `--cluster_config_prefill_*` and `--cluster_config_decode_*` are release-supported for `pd-disaggregation`.
- PD-AF parser fields such as `--cluster_config_decode_attn_*`, `--cluster_config_decode_ffn_*`, and M2N transfer fields are release-supported for `pd-af-disaggregation`.
- PDD defaults to `--kv_cache_transfer_config_type analytical` with `--analytical_kv_cache_transfer_config_*` options. Select `--kv_cache_transfer_config_type measured` with `kv_connector='nixl'` to use the [NIXL read table](docs/general/step5-measured-nixl.md) for the time from READ start until the destination GPU is ready.
- For `astra_sim_analytical`, runtime-materialized layout fields such as `cluster_servers`, `cluster_gpus_per_server`, and `runtime_*` are internal only and intentionally omitted from the public CLI.

Configuration inheritance for the co-location path:

1. Prefer explicitly provided co-location fields.
2. Fall back to the base `replica_config`.
3. Fall back to dataclass defaults.

### MoE TP/EP Authority

Frontier assigns parallel fields by workload ownership:

- In Step3 co-location, `PREFILL`, and unified `DECODE` roles, shared-expert
  ordinary FFN work uses `attn_tensor_parallel_size`. Its output all-reduce
  uses the `ATTN_TP` communication domain with the same participant count.
- Routed-expert compute uses `moe_tensor_parallel_size` for intra-expert TP
  sharding and `moe_expert_parallel_size` for expert placement and EP
  communication.
- In the FFN-only `DECODE_FFN` role, ordinary/shared local FFN work and routed
  intra-expert compute use that role's `moe_tensor_parallel_size`. Routed
  expert placement uses that role's `moe_expert_parallel_size`, and the
  shared-expert output all-reduce uses the role-local `MOE_TP` domain.
- The existing `attn_tensor_parallel_size`, `moe_tensor_parallel_size`, and
  `moe_expert_parallel_size` fields fully represent these semantics. The
  architecture profile selects each operator's semantic TP domain, and the
  role mapping selects the physical communication domain.

### vLLM Parallel Semantics and Frontier Mapping

Treat vLLM's parallel domains as workload ownership and collective domains,
not as a request to create one simulator scheduler per physical rank.

- A vLLM `TP=N, DP=M` serving pod has `M` independent EngineCore/Scheduler
  request owners. Each request belongs to exactly one DP owner. Within one DP
  owner, the `N` TP ranks execute the same request and batch work together.
- For the supported MoE mapping, `EP` spans the ranks in the TP x DP domain.
  A topology such as `TP=4, DP=2, EP=8` therefore uses one complete serving
  pod, two request-owner DP lanes, and one shared EP collective with eight
  participants. Do not model it as two independent `EP=4` Replicas.
- One Frontier `Replica` represents one complete GPU pod. Frontier keeps TP
  implicit in the logical operator/stage execution abstraction and represents
  request ownership with `(replica_id, dp_id)` lanes for co-location, PDD
  `PREFILL`, and unified PDD `DECODE` roles when `attn_dp > 1`.
- A Cluster's `CCBackend` models the collective rank space of one complete
  Replica pod. The outer Cluster `num_replicas` value controls scheduler
  capacity and request ownership; it does not enlarge `ATTN_DP`, `MOE_TP`, or
  `MOE_EP` participant groups. For `TP=4, DP=2, EP=8`, backend dimensions stay
  local to `TP4 x DP2` for attention and `TP1 x EP8` for FFN/MoE work.
- Frontier does not create per-TP-rank schedulers or per-EP-rank schedulers.
  `moe_expert_parallel_size` supplies EP placement and collective cardinality;
  it does not define request ownership.
- PD-AF `DECODE_ATTN` is a deliberate exception: its role contract requires
  `attn_dp=1` and uses the full-stage identity `replica_local_id=None` so
  A->F/F->A transfer provenance and cohort validation remain Replica-scoped.
  `DECODE_FFN` uses explicit EP-local lanes keyed by `(replica_id, ep_id)`.
- Scheduler, transfer, event, and metrics code must preserve the same identity
  contract. Utilization meters use `attn_dp` local scopes for DP-lane roles,
  `moe_expert_parallel_size` local scopes for `DECODE_FFN` EP lanes, and
  full-stage meters for `replica_local_id=None` events.
- Before layer 0, `VllmSimulatorSpec.uses_forward_start_agreement` gates the
  cross-DP vote on `min(cudagraph_mode)` and the associated token-padding
  rendezvous. It compares the effective upstream version against
  `FORWARD_START_MIN_VLLM_VERSION = (0, 13, 0)` using strict PEP 440 ordering
  (`>= 0.13.0`). This enables agreement for `v0.28.0` and for `step-5-preview`
  via `upstream_version="0.28.0"`. In `v0.10.2`, real lanes retain local graph
  decisions even though V1 still synchronizes token counts outside eager mode.
- In [forward_start_agreement.py](frontier/scheduler/utils/forward_start_agreement.py),
  V1 exchanges locally padded counts and V2 exchanges raw counts. A vote of
  `NONE` keeps each lane's local count. Otherwise lanes dispatch again at the
  widest count. V1 caps the mode at the vote, while V2 can select a new mode.
- V1 prepares inputs before the DP rendezvous. V2 waits for the last lane to
  arrive. Each V2 lane then prepares its inputs. First-layer attention starts
  at the later of the lane's host launch start and the end of its pre-DP
  device work. Layer synchronization waits for all device arrivals and each
  lane's launch bound (`launch_start + launched_share * launch_duration`).
  The [launched share](frontier/scheduler/utils/sync_entry.py) is the fraction
  of the stage's layers up to and including the current layer.
- A vLLM V1 lane of a MoE model with `attn_dp > 1` in the co-location, PDD
  `PREFILL` or unified PDD `DECODE` role runs vLLM's DP dummy forwards while
  its DP wave runs. Each lane keeps a host timeline separate from its device
  queue. Only a step in which every lane issues a dummy forward with an empty
  batch queue, no lane has an unfinished request, and the agreed CUDA graph
  mode is FULL releases the hosts: they continue at the latest issue time while
  the dummy forwards queue on the device. Any other dummy forward holds its
  host until it ends on the device. The host cost of a dummy step is zero until
  a measured price exists.
- When validating or repairing a mapping, first identify the vLLM request
  owner, then the Frontier lane, then the collective participant cardinality.
  A validator-only relaxation is incomplete when scheduler ownership or
  transfer identity still disagrees with the vLLM contract.

### Profiling Contract Authority

- Current profiler outputs write `model_architecture_profile` as the CSV-level
  architecture identity. Runtime loading validates it against the profile
  resolved from the active model config when the column is present.
- Current `linear_op.csv` and `moe.csv` outputs store
  `typed_operator_contracts` as a JSON mapping keyed by operator name. Each
  operator entry records its single owning family, profile, layer/width identity
  when applicable, and semantic TP/EP selection.
- The architecture profile selects `replicated`, `attention_tp`, `ffn_tp`, or
  `moe_tp` for each operator. When typed contracts are present, runtime lookup
  requires the matching operator contract and TP row; malformed, conflicting,
  or unmatched typed data fails fast. Legacy CSVs follow the existing scalar
  TP/width compatibility path when the typed column is absent.
- Shared-expert operations remain linear-op work. Routed-expert gating,
  shuffling, and grouped GEMM remain MoE work. Both paths reuse the existing
  linear-op and MoE producers.

## System Architecture

Frontier uses a hierarchical scheduling and simulation approach. The runtime maps that hierarchy to one `MONOLITHIC` cluster for co-location, `PREFILL` plus unified `DECODE` clusters for PDD, and `PREFILL`, `DECODE_ATTN`, and `DECODE_FFN` clusters for PD-AF.

### 1. Scheduler Hierarchy

The scheduling logic is split across four distinct layers to mirror real-world serving systems:

1.  **Global Scheduler** (`BaseGlobalScheduler`):
    - **Role**: Top-level orchestrator.
    - **Entry Point**: Receives all incoming `RequestArrivalEvent`s.
    - **Routing**: Routes requests through the cluster roles selected by `sys_arch`.
    - _Implementation Note_: While named `BaseGlobalScheduler`, this class is instantiated directly in `simulator.py` and serves as the concrete global scheduler.

2.  **Cluster Scheduler** (`ClusterSchedulerRegistry`):
    - **Role**: Manages workload distribution within a specific `ClusterType` (e.g., selecting which Replica gets a request).
    - **Implementations**:
      - `RoundRobinClusterScheduler`: For the `MONOLITHIC`, `PREFILL` and unified `DECODE` roles, distributes requests cyclically over replicas and, inside each replica, over attention-DP lanes. The ordinal persists across scheduling calls, so an identical ordered request stream lands identically however it is divided between calls. For PD-AF `DECODE_ATTN`, requests go to the replica with the fewest pending requests, with ties broken in rotation. When `decode_attn_request_allocation_threshold` is set, requests are instead dealt in threshold-sized waves until `num_requests` are allocated; each wave starts from the first replica, and requests that arrive while a buffered wave is held go by load.
      - `LORClusterScheduler`: Least Outstanding Requests (load balancing).
      - `RandomClusterScheduler`: Random replica assignment; inside each replica, requests rotate over attention-DP lanes across scheduling calls.
      - `StickyRoundRobinClusterScheduler`: Round-robin over targets, pinned per session so a session's later requests return to the same target.
      - `StickyLORClusterScheduler`: Least Outstanding Requests with the same per-session pinning.
      - `VllmLoadBalancingClusterScheduler`: Models one frontend choosing a lane from delayed load reports with the selected version's DP placement rule (`weighted_waiting`, which scores `waiting * 4 + running`, under `v0.10.2`). It requires `vllm_v1` and exactly one replica per cluster: co-location (`MONOLITHIC`) at any otherwise valid pipeline depth, or `PREFILL` or unified `DECODE` at PP1. In every role, a dense model requires `attn_dp=1`; MoE may use multiple lanes. For a P/D role whose layers all use `step5_attention`, the architecture must be `pd-disaggregation` with exactly the `PREFILL` and `DECODE` roles, the `inflight_floor` DP placement rule, MoE TP1 and EP equal to attention TP × DP, and a KV transfer predictor configured with the `nixl` connector. As in vLLM, a lane publishes its load when it admits a batch while its pipeline still has room, and otherwise with its next completion, the stale drop of one of its batches, or the release of finished requests in an iteration that schedules nothing. No placement or timing equivalence with a real vLLM deployment is claimed.

3.  **Replica Scheduler** (`ReplicaSchedulerRegistry`):
    - **Role**: Operates at the level of a single `Replica` (GPU node/instance).
    - **Responsibilities**: Request batching policy (e.g., continuous batching), memory/block allocation (paging), preemption, prefix-cache-aware admission, and speculative decoding metadata flow on supported schedulers.
    - **Implementations**:
      - `VLLMReplicaScheduler`: Models vLLM's scheduling logic.
      - `SarathiReplicaScheduler`: Models Sarathi-serve (chunked prefill).
      - `OrcaReplicaScheduler`: Models Orca (iteration-level scheduling).
      - `VLLMv1EngineReplicaScheduler`: Models vLLM V1 architecture.
      - `SGLangStyleReplicaScheduler`: Models SGLang-style prefill-first scheduling for monolithic runs.

4.  **Replica Stage Scheduler** (`ReplicaStageScheduler`):
    - **Role**: Manages the low-level execution pipeline stages (Tensor Parallelism, Pipeline Parallelism).
    - **Interaction**: Direct interface with the `ExecutionTimePredictor` to determine operation latencies.

### 2. Key Entities

- **Cluster**: Represents one architecture role (`MONOLITHIC`, `PREFILL`, `DECODE`, `DECODE_ATTN`, or `DECODE_FFN`). It manages a set of Replicas and lazy-loads the communication (`CCBackend`) model.
- **Replica**: Represents a physical serving instance (e.g., an 8-GPU node). It validates hardware configurations (TP/PP sizes) and maintains local state (memory usage, running batches).
- **Request**: Tracks the full lifecycle of an inference query.
  - Tracks latency components: Arrival, Scheduling Delay, and Preemption overhead.
- **Batch**: A logical grouping of requests executing together.
  - **Global ID**: Used to coordinate EP sub-batches during synchronization/all-gather.

### 3. Execution Time Prediction & Events

- **Predictors**: `SklearnExecutionTimePredictor` uses ML models (Random Forest/Linear Regression) trained on profiling data to predict granular operation latencies (Found in `frontier/execution_time_predictor/`). `RooflineExecutionTimePredictor` uses the same batch and stage composition with operator times from `frontier/operator_work/roofline/` and the device peak rates instead of trained models.
- **Collective communication** uses `AnalyticalCCBackend`, `AstraSimAnalyticalCCBackend`, `VidurCCBackend` or `CollectiveSimCCBackend` for formula-based, learned or simulated costs. `MeasuredCCBackend` interpolates uniform collective times from `summary.csv` and requires exact matches for supported uneven transfers.
- **SimAI** uses `SimAICCBackend` (`SimaiCCBackendConfig`) for uniform AllReduce, AllGather and ReduceScatter on one H800 DGX node with TP 2, 4 or 8 and PAT disabled. The `KnownDeviation` record `simai_cc_backend` documents this limit. End-to-end inference timing accuracy remains unvalidated.
- **Event Logic**: The simulation is driven by specific event types:
  - `ClusterBatchEndEvent`: Handles cluster-local completion for monolithic batches.
  - `GlobalBatchEndEvent`: Handles request-level decode completion, metrics, and memory release.
  - `KVCacheTransferStartEvent` / `KVCacheTransferEndEvent`: Model PDD and PD-AF KV handoff after prefill.
  - `M2NTransferStartEvent` / `M2NTransferEndEvent`: Model PD-AF activation transfer between attention and FFN roles.

## Metrics & Outputs

Metrics are collected by `frontier/metrics/metrics_store.py` and written under the configured metrics root (see `metrics_config`). Each run is normalized into:

```text
outputs/metrics/<model_type>/<workload_type>/<run_id>/
```

For example:

```text
outputs/metrics/meta_llama_llama_2_7b_hf/offline_batch/run_001/request_metrics.csv
```

Output can include:

- `request_metrics.csv`: per-request and per-token latency distributions.
- `system_metrics.json`: aggregate sections such as `simulation_metadata`, `ttft_statistics`, `tpot_statistics`, `request_e2e_time_statistics`, `throughput_metrics`, `spec_decode_statistics`, `preemption_statistics`, and `system_architecture_info`.
- Batch-level statistics when enabled.
- Optional plots (Plotly).
- `runtime_timeline.jsonl` for Studio Live Runtime. The [timeline hook](frontier/metrics/runtime_timeline.py) is inactive by default. Set `FRONTIER_RUNTIME_TIMELINE=1` to enable it.
- Optional Chrome trace output when enabled.
- Optional `metrics_ground_truth.jsonl` request instrumentation records when `metrics_config.enable_metrics_ground_truth_trace=True`.

Latency fields such as TTFT, TPOT, and request E2E time are reported in milliseconds (`ms`). `tpot_statistics` is computed only for requests with `num_decode_tokens > 1`; the JSON note records how many requests were included. For strict throughput cross-validation, enable `metrics_ground_truth.jsonl`; `request_metrics.csv` alone does not contain every wall-clock interval needed to independently recompute duration.

Note: Metrics plotting imports `plotly` unconditionally, so `plotly` must be installed to run the main simulator. The example scripts disable plot and trace outputs by default while still writing CSV/JSON metrics.

Time `Simulator.run()` with configured outputs enabled. Report initialization and full command time separately. Compare simulated latencies, throughput, placement and event order at the same log level. The [paired timing guide](tests/performance/README.md) includes a measured online MoE PDD example. See [stage accounting and MFU](frontier/metrics/README.md) and [predictor cache management](docs/training/README.md#cache-management) for the reuse rules.

### Canonical TTFT Contract for Frontier vs vLLM V1 Online Alignment

For the online alignment suite under `tests/comparison/chunked_prefill_online/`, the canonical `TTFT` definition is frozen to:

- `queue-visible request arrival -> request prefill completion`

This is intentionally narrower than the official streaming/client-side "first token visible" meaning. The reason is pragmatic: it avoids mixing currently unresolved request-visible tails and other output-side overhead into the primary TTFT error budget.

When reading artifacts, keep the following distinction:

- Canonical comparison TTFT:
  - Frontier: `request_metrics.csv` column `ttft`
  - vLLM: `comparison/vllm_request_metrics.csv` column `ttft_ms`, reconstructed from batch-log prefill completion
- Legacy/raw TTFT references:
  - `vllm_clean/vllm_request_metrics.csv` client-visible `ttft_ms`
  - `vllm_server_request_metrics.jsonl` field `ttft`

Those raw vLLM TTFT values are still useful for debugging and historical context, but they are not the canonical Frontier-vs-vLLM comparison target anymore.

## Training (Execution-Time & Network Models)

Frontier includes a standalone training CLI for sklearn models:

```bash
export PYTHONPATH=$PWD
python -m frontier.training -h
python -m frontier.training.cli -h
```

Typical workflows train models from CSV profiling datasets under `data/profiling/vllm/<version>/` and save artifacts into `cache/`.

Standalone training is optional for normal E2E simulation. When dummy predictor mode is disabled, Frontier checks the predictor cache through `metrics_config.cache_dir`. If a required predictor is missing, the simulator trains it during initialization from the configured profiling CSVs and writes the trained model to cache. If a compute table that the run reads is missing, startup stops before any training and lists each missing table with the profiler command that writes it; it never reads another version's table instead. Run the training CLI separately when you want to pre-warm cache files, debug a profiling CSV schema issue, or compare predictor artifacts without launching a full simulation.

See `docs/training/README.md` for the command-level training guide.

## Profiling Utilities

`frontier/profiling/` contains the profiling implementation. The user-facing release examples live in `examples/profiling/`, while the legacy internal helper scripts under `frontier/profiling/example/` remain available for backward reference.

The top-level examples cover `linear_op`, `attention`, and `moe` operator classes. `examples/profiling/profile_attention_chunked_prefill.sh` demonstrates attention profiling under a Chunked Prefill runtime state. `examples/profiling/smoke_simulator_dense_csv.sh` and `examples/profiling/smoke_simulator_moe_csv.sh` feed checked-in CSV profiles directly into the simulator with dummy predictor mode disabled. The MoE downstream smoke uses the `random` routing-distribution selector because the checked-in tiny MoE CSV contains `routing_runtime_path=uniform_topk` rows.

The linear-op and MoE profilers resolve operator ownership and TP domains from the model architecture profile. Their outputs preserve the file-level profile identity and per-operator typed contracts. The E2E predictor manager validates those identities before training or lookup, keeping replicated, attention, dense/shared FFN, and routed MoE semantics distinct even when they use the same numeric TP column.

All release-facing profiling examples use the canonical taxonomy. The simulator's default predictor inputs follow the full layout below; `<version>` comes from `--vllm_version` (default `v0.10.2`), and `<device>` and `<network_device>` come from `--replica_config_device` and `--replica_config_network_device`:

```text
data/profiling/vllm/<version>/
├── compute/<device>/<model>/
│   ├── linear_op.csv, attention.csv, moe.csv    # CUDA_EVENT
│   ├── linear_op_kernel_only.csv, attention_kernel_only.csv, moe_kernel_only.csv
│   └── gdn.csv
├── cpu_overhead/<network_device>/<model>/
│   ├── cpu_overheads.csv
│   └── cpu_overheads_kernel_only.csv
├── network/<network_device>/
│   ├── summary.csv                            # Measured collectives
│   ├── <model>/nixl_read_cost.json            # Measured NIXL reads
│   ├── all_reduce.csv
│   └── send_recv.csv
└── other_overhead/<device>/<model>/
    ├── kernel_gap.csv
    ├── kv_cache_blocks_kernel_only.csv
    ├── input_preparation_kernel_only.csv
    └── sampling_kernel_only.csv
```

- `record_function` profiling writes the `*_kernel_only.csv` tables, which price CUDA Graph decode steps and the PD-AF decode roles. ROCm profiling writes `*_device_event.csv` tables instead.
- `frontier.profiling.other_overhead.kernel_gap.main` writes `other_overhead/<device>/<model>/kernel_gap.csv`, the mean device idle time between kernels. While the file exists, kernel-only steps pay it once per kernel, and PD-AF, GDN, and speculative-decoding runs stop with an error. Without the file, a cluster gives one warning when it prices its first kernel-only step, and the gap is not modeled.
- `frontier.profiling.cpu_overhead.vllm_cpu_probe` builds the CPU-overhead tables from the CPU-probe logs of an instrumented vLLM run. CPU-overhead tables are used when present (`skip_cpu_overhead_modeling=False`): rows are selected by model, attention TP and, when the table has a `sys_arch` column, the run's `sys_arch`. An absent file gives one warning, and a present table without rows for the run stops it.
- The profilers take `--vllm_version` (default `v0.10.2`; the DSA, DeepSeek-V4 and Step-5 profilers require it) and write their default output under `data/profiling/vllm/<version>/`. A profiler that starts vLLM stops before it measures when the installed `vllm.__version__` is not the selected version's build.
- Checked-in H200 tables cover `llama2_7b_dense_example`, `Qwen3-30B-A3B-tiny`, and `Qwen3-235B-A22B` under `data/profiling/vllm/v0.10.2/compute/h200/`, `data/profiling/vllm/v0.10.2/other_overhead/h200/`, and `data/profiling/vllm/v0.10.2/cpu_overhead/h200_dgx/`. `tests/comparison/e2e_gate/` compares Frontier with vLLM on these models.
- `data/profiling/vllm/v0.28.0/` includes DeepSeek-V4-Flash H200 compute and other overhead tables, plus H800 and H200 collective summaries.
- `data/profiling/vllm/step-5-preview/` includes H800 and H200 collective summaries and the H200 NIXL read cost table for Step-5-Preview.
- `data/profiling/vllm/historical_allowlist.json` records the historical profiling inventory and file digests.

Lightweight profiling planning, schema, metadata, migration, and validation modules can be imported from the minimal environment. Real GPU profiling entry points require additional packages such as `torch`, and explicit `collective_sim` runs may require optional backend build dependencies.

See `docs/profiling/README.md` for the public profiling workflow and downstream simulator checks. For direct simulation CLI usage, see `docs/cli/README.md`.

### vLLM vs Frontier memory variable mapping (KV block initialization)

| Concept                                     | vLLM variable / formula                                                           | Frontier variable / formula                                                                                                  | Notes                                                                                               |
| ------------------------------------------- | --------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Requested memory budget                     | `requested_memory = total_memory * gpu_memory_utilization`                        | `requested_memory = total_memory * gpu_memory_utilization`                                                                   | Same high-level budgeting idea.                                                                     |
| Weight/parameter memory used in subtraction | `weights_memory` (runtime measured model load memory delta)                       | `param_memory` (`2 * num_parameters_per_device` from `ParamCounter`)                                                         | Frontier defaults to analytical param counting; can be adjusted with runtime-measured weights path. |
| Non-weight non-KV term                      | Implicit in `non_kv_cache_memory` decomposition (`torch_peak + non_torch`)        | `non_kv_cache_overhead_bytes`                                                                                                | Frontier exposes this as an explicit input/configurable calibration term.                           |
| Full non-KV memory                          | `non_kv_cache_memory = weights_memory + torch_peak_increase + non_torch_increase` | `non_kv_cache_memory_bytes` is computed in profiling module, then typically split into `param_memory + overhead` for planner | Frontier profile result contains full value, but planner consumes split terms.                      |
| Available memory for KV cache               | `available_kv = requested_memory - non_kv_cache_memory`                           | `available_kv = requested_memory - param_memory - non_kv_cache_overhead_bytes`                                               | Formally equivalent when `param_memory` aligns with profiled `weights_memory`.                      |
| KV block count                              | `num_blocks = floor(available_kv / page_size / num_layers)`                       | `num_blocks = floor(available_kv / page_size / num_layers)`                                                                  | Same final block-count formula.                                                                     |

Practical implication: Frontier intentionally uses a split interface (`param_memory` + `overhead`) to support three modes (`memory_planner`, `memory_planner_profiled`, `explicit`) while keeping compatibility with vLLM-style memory accounting.

## Development Gates

### Python Module Size and Naming

- Keep each individual Python source file at or below 2,000 lines as a soft maintainability limit.
- Apply this gate to every critical module under `frontier/`, including scripts that coordinate scheduling, simulation, prediction, transfer, or metrics behavior.
- When a critical module exceeds 2,000 lines, first inspect the codebase and remove redundant, low-value, dead, or overly defensive code and functions.
- When the module still exceeds 2,000 lines after that cleanup, document the concrete technical reason, affected behavior, and why the current boundary preserves correctness.
- For any remaining module above 2,000 lines, perform a design analysis for a functional split into child modules under the appropriate package (keeping shared pure-CPU contracts in `frontier/measurement_contracts/` rather than `frontier/profiling/`, and following `docs/general/module-size-exceptions.md` and the local `frontier-calibration` skill), then record the proposed boundaries and sequencing before implementation.
- `docs/general/module-size-exceptions.md` records the cleanup, boundary reasons, and planned splits for the modules above 2,000 lines that the calibration changes touch.
- Organize and correct key modules under `frontier/` using the local `frontier-calibration` skill (keeping runtime-shared pure-CPU contracts in `frontier/measurement_contracts/` separate from `frontier/profiling/` implementations, and recording size/boundary rationales in `docs/general/module-size-exceptions.md`).
- Use solid, plain names that describe the component's ML-system responsibility directly.
- Prefer established component terms such as `scheduler`, `replica`, `stage`, `expert_parallel`, `transfer`, `attention`, `diagnostics`, and `planner`.
- Keep module and function names consistent with neighboring code and avoid obscure domain labels or names that imply a broader contract than the implementation provides.
- When two or more naming choices remain materially plausible after code inspection, use `grill-me` and wait for the user's decision before creating the module or public interface.

Any new feature, refactor, or module adjustment must pass these gates before delivery:

- Keep the design and implementation modular, structured, integrated with existing code boundaries, and free of hard-coded logic or duplicated local reinventions.
- Preserve existing behavior: unchanged features must keep results and key intermediate outputs highly consistent with the pre-change baseline.
- Preserve simulator fidelity: refactors and module adjustments must not change final numeric results or key intermediate outputs unless an explicitly approved fidelity fix explains the difference.
- Validate with a comprehensive case matrix covering dense/MoE, offline/online, varied request lengths and counts, varied QPS, feature toggles, and model configs, with at least 50 concrete scenario settings.

## Tests

The `tests/` directory is organized as:

- `ui/`: Studio backend and runtime timeline tests.
- `unit/`: fast pytest checks of configs, schedulers, predictors, profiling schemas, release guards, and documentation contracts.
- `integration/`: workflow-level runtime tests: scheduler admission and preemption, vLLM DP placement, pipeline lanes, speculative decoding, GDN, and the PD-AF lifecycle observer.
- `e2e/`: end-to-end harnesses, including the PD-AF parity harness and the MoE-EP matrices.
- `comparison/`: Frontier vs vLLM validation. `comparison/e2e_gate/` is the accuracy gate: it compares Frontier's request-level metrics with recorded vLLM results on the H200 scenario matrix. Some other folders are historical RCA references.
- `analysis/`: attention-variant analyses (MHA, MQA, MLA).
- `performance/`: simulator wall-time and MoE-EP performance measurements.
- `fixtures/`: shared test inputs.

Start with:

- `pytest tests/unit/test_pdd_public_surface_docs.py tests/unit/test_examples_pdd_scripts.py tests/e2e/test_colocation_examples_layout.py -q`
- `bash examples/architecture/run_dummy_smoke_matrix.sh`
- `pytest tests/unit/test_e2e_gate.py -q`
- `pytest tests/ui/ -q` for the Studio backend with the UI extra installed
- `cd ui && npm run test && npm run typecheck` for frontend Vitest and TypeScript checks after installing npm dependencies

### Scratch root for heavyweight harnesses

The wall-time scaling sweep (`tests/performance/sim_walltime_scaling/sweep.py`), the MoE-EP baseline replay (`tests/e2e/moe_ep_baseline_replay.py`), and the MoE-EP non-dummy matrix (`tests/e2e/moe_ep_non_dummy_matrix.py`) write large intermediate outputs under one shared scratch root, resolved by `tests/scratch_root.py`. Its built-in default is a path of the original development host. On any other machine, set `FRONTIER_TMP_ROOT` to an absolute, writable directory before running those harnesses or their unit tests:

```bash
export FRONTIER_TMP_ROOT=/path/to/large/scratch
```

`FRONTIER_WALLTIME_TMPDIR` (sweep-specific child temp directory) must still resolve to a descendant of that root. The shell wrapper `tests/e2e/run_moe_ep_non_dummy_matrix.sh` forwards `--output-root` only when `MATRIX_OUTPUT_ROOT` is set, so `FRONTIER_TMP_ROOT` alone controls its default output location.

### Pinned Reference checkout for PD-AF parity

The PD-AF parity harness (`tests/e2e/pd_af_parity/`) and `tests/integration/test_pdaf_reference_lifecycle_observer.py` compare the current branch against a pinned, read-only Reference checkout whose git HEAD and source hashes are asserted at runtime. Its location is resolved by `tests/e2e/pd_af_parity/reference_repo_root.py`, whose built-in default is a path of the original development host. If your checkout lives elsewhere, point `FRONTIER_PDAF_REFERENCE_REPO_ROOT` at it (absolute path). The value is canonicalized (symlinks and `..` resolved) so the sidecar, the integration driver, and the harness compare the same string. Only the location is configurable; the pinned identity checks are unchanged, so the tests still require a checkout at the pinned commit. `reference_observer_bootstrap.py` carries its own copy of the resolver because it runs under a Reference-only `PYTHONPATH`.

## Contributing

- Follow the architectural boundaries: events drive state changes; schedulers should be layered (global → cluster → replica → stage).
- Prefer incremental, backward-compatible changes.
- When you add a new feature, update docs and add a runnable test scenario.

## License

Frontier `v1.0` is released under the MIT License. See `LICENSE` for the full text.

## Other Documentation

These checked-in docs are useful follow-up references:

- [GLOSSARY.md](GLOSSARY.md) defines simulator and calibration terms.
- [Architecture decisions](docs/adr/) explain [0001, dummy-weight native runs for DeepSeek-V4-Flash](docs/adr/0001-dummy-weight-native-ground-truth.md), [0002, composing costs from operators](docs/adr/0002-operator-costs-not-measured-step-tables.md) and [0003, selecting the vLLM version explicitly](docs/adr/0003-vllm-version-is-a-simulator-input.md).
- [docs/general/glm53-dsv4-vllm028.md](docs/general/glm53-dsv4-vllm028.md) covers DeepSeek-V4-Flash model support, native comparisons and calibration limits.
- `docs/cli/README.md` - CLI guide for all release-supported architectures and metrics output
- `docs/profiling/README.md` - profiling guide for public wrappers, typed metadata, and simulator CSV smokes
- `docs/training/README.md` - predictor training guide, including typed E2E admission and on-demand cache training
- `docs/roadmap/README.md` - current release-hardening and longer-term modeling priorities
- `examples/README.md` - runnable example catalog
- `frontier/profiling/README.md` - profiling workflow details
- `docs/profiling/ROCM_MI355X.md` - ROCm / MI355X profiling runbook
- `docs/general/vllm-v0.10.2.md`, `docs/general/vllm-v0.28.0.md`, `docs/general/vllm-step-5-preview.md` - behavior, measured data and limits of each simulated vLLM version
- `docs/general/module-size-exceptions.md` - modules above 2,000 lines, their boundary reasons, and planned splits
- `tests/comparison/e2e_gate/README.md` - Frontier vs vLLM accuracy gate
- [`tests/performance/README.md`](tests/performance/README.md) - measuring simulator wall time with paired runs and checking simulated outputs and scheduling
