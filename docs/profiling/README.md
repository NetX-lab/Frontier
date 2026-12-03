# Profiling User Guide

## Modification History

| Date       | Summary of Changes |
| ---------- | ------------------ |
| 2026-11-30 | Documented the L2 cache state for ordinary MoE observations and Step-5 position cells. |
| 2026-11-27 | Listed the longest decode context among the counts a listed attention row records. |
| 2026-11-28 | Added the active experts of a lane to the grouped GEMM work counts. |
| 2026-11-27 | Described when measured padding identifies the lane work of every grouped GEMM in a training slice. |
| 2026-11-14 | Documented the profilers' `--vllm_version`, their default output directories and the `VLLM_VERSION` wrapper override, and linked the version coverage pages. |
| 2026-10-15 | Updated the release version to `pre-release-v0.4`. |
| 2026-10-14 | Documented the measurement methods and their output files, the kernel-gap and CPU-overhead producers, the full input taxonomy, and the checked-in H200 tables. |
| 2026-10-10 | Documented the padded grouped-GEMM columns and the BLOCK_SIZE_M ranges the simulator requires. |
| 2026-09-22 | Recorded the `moe_grouped_gemm` measurement scope and the limits of the backend identity columns. |
| 2026-09-17 | Corrected TP8 GDN launch to use eight distributed processes. |
| 2026-09-14 | Documented standard ROCm/GDN output contracts and the experimental SGLang boundary. |

## Scope

This guide covers the user-facing profiling workflow for `pre-release-v0.4`.

Public examples live here:

```text
examples/profiling/
```

Legacy helper scripts remain here for reference:

```text
frontier/profiling/example/
```

Use `examples/profiling/` for new runs. Those scripts validate arguments, route outputs to the release taxonomy, and provide dry-run mode where possible.

## Environment

Profiling has heavier dependencies than normal simulation. Use a GPU profiling environment when collecting real timings:

```bash
conda env create -f environment_profiling.yml
conda activate frontier-profiling
python -m pip install -e ".[test]"
export PYTHONPATH=$PWD
```

If you already have `torch`, `vllm`, `flashinfer`, and CUDA tools installed in another environment, you can use that environment instead. Run commands from the repository root and set `PYTHONPATH=$PWD`.

Dry-run commands do not launch GPU kernels. They check command construction, path routing, and argument parsing.

## Output Taxonomy

All release-facing profiling examples write compute profiles under
`data/profiling/vllm/<version>/compute/<device>/<model>/`. The simulator's default predictor
inputs use the full layout below; `<version>` is the simulator's `--vllm_version`
(default `v0.10.2`), and `<device>` and `<network_device>` are its
`--replica_config_device` and `--replica_config_network_device`:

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
│   ├── all_reduce.csv
│   └── send_recv.csv
└── other_overhead/<device>/<model>/
    ├── kernel_gap.csv
    ├── kv_cache_blocks_kernel_only.csv
    ├── input_preparation_kernel_only.csv
    └── sampling_kernel_only.csv
```

Keep this layout when adding new datasets. The E2E simulator and training code use these paths to locate profiling data.

Checked-in H200 tables follow this layout for `llama2_7b_dense_example`,
`Qwen3-30B-A3B-tiny`, and `Qwen3-235B-A22B` under
`data/profiling/vllm/v0.10.2/compute/h200/`, `data/profiling/vllm/v0.10.2/other_overhead/h200/`, and `data/profiling/vllm/v0.10.2/cpu_overhead/h200_dgx/`.
They come from the profiling runs of the vLLM accuracy gate in
`tests/comparison/e2e_gate/`.
`docs/general/vllm-<version>.md` lists the measured data of each version's
directory.

The compute producers (`linear_op`, `attention` with `attention.gdn`, and `moe`),
the kernel-gap producer `other_overhead.kernel_gap`, the CPU-overhead runners
`cpu_overhead.main` and `cpu_overhead.vllm_cpu_probe`, and the collective
runners require an explicit `--vllm_version` (stopping at argument parsing and
listing the valid labels when omitted) and write under
`data/profiling/vllm/<version>/` unless an output root is given (`--output_dir`,
`--output-dir` for `attention.gdn`, `--output-root` for the wrappers). The
`examples/profiling/*.sh` wrappers default `VLLM_VERSION` to `v0.10.2` and forward
`--vllm_version` for you.
Every profiler that starts vLLM takes the same flag and stops before it
measures when the installed `vllm.__version__` is not the build that the
selected version names. The DSA, DeepSeek-V4 and Step-5 profilers
(`attention.dsa.main`, `attention.dsa.full_dummy`,
`attention.dsv4_attn.main`, `other_overhead.engine_step_ops.dsv4_kv_cache_blocks`
and `attention.step5_attn.main`) measure code of one runtime only.

With `--vllm_version`, `cpu_overhead.main` and `collectives.main` write each
campaign without `--output_dir` to a new directory,
`data/profiling/vllm/<version>/cpu_overhead/<YYYY-MM-DD_HH-MM-SS>/` or
`data/profiling/vllm/<version>/network/<YYYY-MM-DD_HH-MM-SS>/`. A second
campaign that starts in the same second fails instead of overwriting the
first. The simulator does not read a campaign directory; place its tables as
the layout above shows. An explicit `--output_dir` keeps its meaning. The
Step attention profiler, the native probes and the raw-record tools still
require an explicit output path.

CPU-overhead modeling defaults to measured when present
(`skip_cpu_overhead_modeling=False`). A table with a `sys_arch` column selects
rows by `model_name`, the run's attention `tensor_parallel_degree`, and its
`sys_arch` (`co-location`, `pd-disaggregation`, or `pd-af-disaggregation`). Every
row must carry a valid layout value; `sys_arch` is a row key, not a model feature.
Tables without this column retain model-and-TP selection. An absent file gives
one warning and its component is not modeled. A present table without matching
rows stops the run, listing the run's key and the groups in the file; profile
that layout or pass
`--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling`.
This rule applies only to tables the run reads: co-location with
`decode_cuda_graph_mode=none` does not read kernel-only CPU tables. To publish a
measured table at the default location, append its rows with the `sys_arch`
column to the model's file, keeping one header and preserving row order. DP and
EP sizes are not keys; different deployments of the same model, TP and layout
are not distinguished. Pipeline stage coverage is checked on the selected rows.

### Provenance routes and historical allowlist

Profiling data under `data/profiling/vllm/` follows two explicit trust routes (see [ADR 0003](../adr/0003-vllm-version-is-a-simulator-input.md) and the per-version guides [`v0.10.2`](../general/vllm-v0.10.2.md), [`v0.28.0`](../general/vllm-v0.28.0.md), and [`step-5-preview`](../general/vllm-step-5-preview.md)):

- **Route 1 (runtime-owned `provenance.v2` generations and externally qualified `dsa_full_dummy.json`)**: newly collected or offline-reduced profiles stage immutable per-family generations under `<root>/generations/<producer_family>/<gen_id>/manifest.json` with atomic `current.<producer_family>` pointers and `provenance.v2` envelopes (`frontier/provenance/`). Under DeepSeek-V4 FULL graph mode, `dsa_full_dummy.json` (`dsa_full_dummy.v1`) is an optional externally qualified Route 1 input verified against its reviewed `.admission.json` receipt and evidence digests.
- **Route 2 (closed historical inventory)**: checked-in legacy files under `data/profiling/vllm/` are frozen by SHA-256 and byte size in [`data/profiling/vllm/historical_allowlist.json`](../../data/profiling/vllm/historical_allowlist.json) (`frontier/provenance/allowlist.py`). Route 2 never auto-expands: tampered, relocated, or unlisted CSV/JSON files fail closed unless admitted by an explicitly audited record in `amendments[]`.

### Measurement methods

`--profile-method` (wrappers) or `--profile_method` (operator CLIs) selects
how kernels are timed. Each method writes its own file, and rows of different
methods are never mixed:

| Method | Measurement type | Output file | Platform |
|--------|------------------|-------------|----------|
| `cuda_event` (alias `cuda`) | `CUDA_EVENT` | `<op>.csv` | CUDA |
| `record_function` (alias `kernel_only`) | `KERNEL_ONLY` | `<op>_kernel_only.csv` | CUDA |
| `device_event` | `DEVICE_EVENT` | `<op>_device_event.csv` | ROCm |

`CUDA_EVENT` rows time a whole operator step on the stream. `KERNEL_ONLY`
rows sum the device time of the operator's kernels and also record a
`kernel_count`. The simulator prices eager steps from the `CUDA_EVENT` tables,
and CUDA Graph decode steps and the PD-AF decode roles from the kernel-only
tables. ROCm rejects `cuda_event`, and CUDA rejects `device_event`.

For ordinary MoE gating, shuffling and grouped GEMM, `record_function` keeps
the L2 cache: the profiler does no eviction read before a timed call. Small
operators run back to back in a decode step, so their weights are usually
still in L2. `cuda_event` reads twice the L2 size before each observation,
outside the timed interval. With the cache kept, the event interval would
also include the host's launch gap. Step-5 `position_cyclic` cells retain
the eviction before every observation in both methods, including trace replays.

## Operator Coverage

| Operator class | Example script | Output file | Use |
|----------------|----------------|-------------|-----|
| `linear_op` | `examples/profiling/profile_linear_op.sh` | `linear_op.csv` | Attention projections, dense/shared FFN linear work, LayerNorm, residual add, and replicated ops. |
| `attention` | `examples/profiling/profile_attention_chunked_prefill.sh` | `attention.csv` | Attention prefill/decode timing. The public recipe profiles prefill with Chunked Prefill settings. |
| `moe` | `examples/profiling/profile_moe.sh` | `moe.csv` | Routed-expert gating, routing, shuffling, and grouped GEMM paths. |
| `gdn` | `python -m frontier.profiling.attention.gdn.main` | `gdn.csv` | Standard vLLM Qwen3.5 GDN phases measured with ROCm `DEVICE_EVENT`. |
| kernel gap | `python -m frontier.profiling.other_overhead.kernel_gap.main` | `kernel_gap.csv` | Mean device idle time between kernels, for eager launches and CUDA Graph replays. |
| Engine-step device operators | `python -m frontier.profiling.other_overhead.engine_step_ops.dsv4_tables` | `kv_cache_blocks_kernel_only.csv`, `input_preparation_kernel_only.csv`, `sampling_kernel_only.csv` | Build from recorded block and replay runs. Pass the full `other_overhead/<device>/<model>/` directory as `--output_dir`. |
| CPU overhead | `python -m frontier.profiling.cpu_overhead.vllm_cpu_probe` | `cpu_overheads.csv`, `cpu_overheads_kernel_only.csv` | Host-side time of each engine step, built from the CPU-probe logs of an instrumented vLLM run. |

## Dry-Run Validation

Run these first. They do not require a working GPU profiling stack:

```bash
bash examples/profiling/profile_linear_op.sh --dry-run
bash examples/profiling/profile_attention_chunked_prefill.sh --dry-run
bash examples/profiling/profile_moe.sh --dry-run
```

Each script prints the resolved command and expected output path.

## Collecting Profiles

### Linear operators

```bash
MODEL=qwen2_dense_test \
DEVICE=rtx_pro_6000 \
TP_SIZES="1" \
bash examples/profiling/profile_linear_op.sh
```

CLI overrides are also supported:

```bash
bash examples/profiling/profile_linear_op.sh \
  --model qwen2_dense_test \
  --device rtx_pro_6000 \
  --tp-sizes "1" \
  --profile-method cuda_event
```

The wrapper's `--tp-sizes` value supplies the common TP grid. For a model whose
attention, dense/shared FFN, and routed-expert domains need different grids,
pass the lower-level options after `--`:

```bash
bash examples/profiling/profile_linear_op.sh \
  --model step-moe-noquant-small \
  --device rtx_pro_6000 \
  --tp-sizes "1" \
  --profile-method cuda_event \
  -- --attn_tp 1 2 --ffn_tp 1 --moe_tp 1
```

`--attn_tp` supplies the attention TP grid. `--ffn_tp` supplies the generic
dense-FFN inclusion grid. `--moe_tp` supplies the routed-expert TP grid used
by the MoE operator contracts; routed-expert kernels themselves remain in
`moe.csv`. Shared-expert runtime authority is owned by the model architecture
profile: Step3 uses the attention TP domain in co-location, PREFILL, and unified
DECODE, and the role-local MoE TP domain in `DECODE_FFN`. Therefore `ffn_tp`
is a profiling inclusion grid, not a universal shared-expert runtime authority.
When these options are omitted, `attn_tp` and `ffn_tp` use
`--num_tensor_parallel_workers`, and `moe_tp` uses the `ffn_tp` grid.

### Typed operator metadata

Each `linear_op.csv` row generated by the current profiler contains:

- `model_architecture_profile`: the file-level profile identity resolved from
  the model config.
- `typed_operator_contracts`: a JSON mapping from each measured operator name
  to its owning family, profile, layer/width identity when applicable, TP mode,
  and selected TP/EP values.
- `time_stats.<operator>.<statistic>` columns: aggregated measurements for each
  operator. Runtime training uses the `median` target.

The profiler gets ownership and TP mode from the existing operator and model
architecture registries. A typed operator has one owner and one semantic TP
mode: `replicated`, `attention_tp`, `ffn_tp`, or `moe_tp`. The profiler writes
only the operator contracts present in that row's `time_stats`, which keeps
measurement data and metadata aligned.

When these columns are present, runtime loading compares the CSV-level profile
with the active model profile, parses every typed row, and then requires an
exact operator-contract and TP match. Malformed, conflicting, or unmatched
typed metadata raises an error. Legacy CSVs follow the existing scalar TP/width
compatibility path when `typed_operator_contracts` is absent.

### Attention with Chunked Prefill

The attention recipe sets a Chunked Prefill profiling state:

```bash
FIXED_CHUNKED_PREFILL_SIZE=64 \
ENABLE_CHUNKED_PREFILL_GRID_SEARCH=true \
bash examples/profiling/profile_attention_chunked_prefill.sh
```

Equivalent CLI form:

```bash
bash examples/profiling/profile_attention_chunked_prefill.sh \
  --model qwen2_dense_test \
  --device rtx_pro_6000 \
  --tp-sizes "1" \
  --pp-sizes "1" \
  --fixed-chunked-prefill-size 64 \
  --profile-method cuda_event
```

The script fails if `FIXED_CHUNKED_PREFILL_SIZE` is not positive.

### MoE operators

This producer measures routed-expert work. Shared experts are ordinary FFN
linear work and stay in `linear_op.csv`.

Current `moe.csv` rows also carry `model_architecture_profile` and one typed
contract for each routed operator present in that row's `time_stats`. Runtime
loading applies the same profile, operator, TP, EP, and width checks described
above.

```bash
MODEL=Qwen3-30B-A3B-tiny \
DEVICE=rtx_pro_6000 \
TP_SIZES="1" \
EP_SIZES="1" \
ROUTING_RUNTIME_PATH=uniform_topk \
GATING_RUNTIME_CONTEXT=prefill_hot \
bash examples/profiling/profile_moe.sh
```

Equivalent CLI form:

```bash
bash examples/profiling/profile_moe.sh \
  --model Qwen3-30B-A3B-tiny \
  --device rtx_pro_6000 \
  --tp-sizes "1" \
  --ep-sizes "1" \
  --routing-runtime-path uniform_topk \
  --gating-runtime-context prefill_hot \
  --profile-method cuda_event
```

`TP_SIZES` / `--tp-sizes` controls routed intra-expert TP.
`EP_SIZES` / `--ep-sizes` controls routed expert placement and the number of
experts resident per device. Shared-expert linear work uses its profile-owned
TP domain independently of these MoE EP values. At runtime, Step3 shared-expert
work uses `attn_tp` in co-location/PREFILL/unified DECODE and the role-local
`moe_tp` in DECODE_FFN.

#### What `moe_grouped_gemm` measures

`moe_grouped_gemm` is the complete local expert computation: the first expert
GEMM, the gated activation, the optional activation quantization, the second
expert GEMM with the routing weights applied, and the local reduction over one
token's top-k expert outputs. That reduction is a per-token sum, not a
collective, so it carries no communication cost. `MOE_FAMILY` has no separate
operator for it, and the vLLM functional backend has always included it, so
counting it here counts the reduction once on each backend.

The two backends still time different envelopes. The low-level path runs block
alignment (`moe_align_block_size`) once before the timed step on caller-prepared
buffers; vLLM's `fused_experts` aligns inside the call, per chunk, with its own
workspace. A `moe_grouped_gemm` row from the functional backend therefore
includes preparation work that a low-level row does not, while Frontier adds
`moe_shuffling` as a separate term for both. Treat rows from the two backends as
different measurements under one operator name, and do not mix them in one
dataset.

Before commit `7269bac` the vLLM 0.10.x low-level profiling path omitted the
gated activation and the reduction. Rows produced by that path under-measure
`moe_grouped_gemm`, and the gap grows with token count: on the checked-in
`a800/qwen3-a3b-30b-moe` dataset the two missing kernels are an estimated 16.5%
of the corrected value at 4096 tokens, against 6.8% at the median row. Rows
produced by the vLLM functional backend, or by the low-level path from
`7269bac` on, include both kernels. The `frontier_loop` backend
(`use_vllm_kernel=False`) times a per-expert loop without routing weights or
the top-k reduction, so its rows are a different measurement again.

Before commit `f236c17` the low-level FP8 path also differed from vLLM's
`fused_experts_impl`: it used the unquantized kernel config instead of the
`fp8_w8a8` one, accumulated in FP16 whatever the hidden-state dtype, and
quantized the hidden state outside the timed step. No checked-in dataset holds
FP8 MoE rows.

#### Backend identity columns cannot date a row

`moe_grouped_gemm_backend` records `vllm_fused` for both the vLLM 0.10.x
low-level path and the current functional path, so it does not distinguish a
row measured before that fix from one measured after it.
`profiling_patch_tag` appears in one historical CSV header, but nothing in the
source writes it, so it is not a live mechanism either.

Re-profile rather than infer. If you need corrected `moe_grouped_gemm` timings
from a `vllm>=0.10,<0.11` environment, re-run the producer; an existing row
cannot be checked for completeness from its own metadata.

#### Padded grouped-GEMM columns

On the vLLM 0.10.x low-level path each `moe_grouped_gemm` row also records
three kernel-config columns:

- `time_stats.moe_grouped_gemm.block_size_m`: the BLOCK_SIZE_M that vLLM's
  `try_get_optimal_moe_config` selects at the row's `num_tokens`.
- `time_stats.moe_grouped_gemm.num_tokens_post_padded`: the routed tokens after
  `moe_align_block_size` pads each expert to a multiple of that block.
- `time_stats.moe_grouped_gemm.block_size_m_ranges`: a JSON list of
  `[first_num_tokens, last_num_tokens, block_size_m]` ranges of the same lookup
  from 1 token to the row's `num_tokens`.

When every row of the training slice has a known local padded count, the
simulator fits grouped GEMM time to the domain's routed rows (`num_tokens ×
router_topk`) and the lane's padded rows, and to the lane's active experts
(`expert_utilization × num_experts_per_device`) when the rows of the slice can
separate that count (see the training guide). At EP1 the recorded domain padding
is also the lane padding. At EP>1 a balanced route can supply the lane count
exactly; a uniform route needs a recorded local count. If any row lacks that
count, the entire slice keeps the forest on local routed rows and domain
padded rows. Both schemas require the recorded ranges to select BLOCK_SIZE_M
between measured sizes, and refuse queries above the largest profiled token count.
Tables without the padded counter retain their load-imbalance or token-only features.

### Standard GDN on ROCm

The standard GDN producer uses the vLLM Qwen3.5 module path and writes a
phase-qualified CSV to the canonical compute taxonomy. ROCm runs must select
`device_event`; the producer rejects CUDA event timing and does not write a
valid row for another measurement family.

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

The run writes the following file. The repository does not ship MI355X
profiles:

```text
data/profiling/vllm/v0.10.2/compute/mi355x/Qwen3.8-2.4T-A95B-Quark-MXFP4/gdn.csv
```

Rows contain separate `gdn_input_projections`, `gdn_core_prefill` or
`gdn_core_decode`, and `gdn_output_projection` timings, together with the
state/layout/runtime identity required by `GDNTrainer`. A one-token
continuation is classified as prefill; same-batch prefill plus decode is
rejected because it has no single phase-qualified estimator. `DEVICE_EVENT`
is the standard ROCm measurement family. CUDA producers continue to use
`CUDA_EVENT`, and CUDA and ROCm rows are not interchangeable.

The standard trainer discovers only `gdn.csv` under the canonical taxonomy.
SGLang graph-replay rows, rank artifacts, routed-count artifacts, and Kineto
trace summaries are intentionally excluded from standard predictor training.

### Experimental SGLang replay and traces

Selected SGLang primitives live under
`frontier/profiling/experimental/sglang/`. The replay module captures isolated
primitive graphs and records `HIP_GRAPH_REPLAY` artifacts with explicit
visibility, shape, rank, and correctness metadata. It does not load a full
model, observe a live router, or emit standard Frontier `DEVICE_EVENT` rows.
Routed replay must use Frontier's shared routing helper or an explicit
expert-count JSON; it must not infer counts from an unrelated trace.

The Kineto importer is also diagnostic. It writes
`gdn-trace-summary.csv/json` in a caller-selected directory and labels its
rows as `experimental_trace`; those summaries are not `gdn.csv` and are not
automatically consumed by `GDNTrainer`. Graph replay and trace timing are
therefore separate from standard `DEVICE_EVENT` evidence.

Actual SGLang, AITER, MXFP4, RCCL, and ROCm kernel execution requires an
MI355X host. On a CPU-only host you can run import, plan, schema, and metadata
checks only: **SKIP: AMD/MI355X hardware unavailable**.

### Kernel gap

A kernel-only table prices the device time of kernels but not the idle time
between them. `kernel_gap.csv` adds that idle time: one row per execution mode
(`eager` and `cuda_graph`), each holding the mean gap before a kernel.

```bash
python -m frontier.profiling.other_overhead.kernel_gap.main \
  --vllm_version v0.10.2 \
  --device h800 \
  --model Qwen3-235B-A22B \
  --num_tensor_parallel_workers 8 \
  --num_tokens 16 2048 \
  --vllm_engine_args engine_args.json \
  --vllm_attention_backend FLASHINFER \
  --output_dir data/profiling/vllm/v0.10.2
```

`engine_args.json` holds the deployment's `vllm.LLM` keyword arguments other
than the model. The CUDA Graph gap is measured on that engine's own decode
graphs, because the gap inside a replay depends on the process that replays it.
`--num_tensor_parallel_workers` is written to each row and must equal the
engine's `tensor_parallel_size`.

The simulator reads the row whose `num_tensor_parallel_workers` equals the
replica's attention TP size, and each kernel-only step pays the gap once per
launched kernel. While the file exists, runs with PD-AF, GDN layers, or
speculative decoding stop with an error; remove the file to price those runs
without it.

### CPU overhead

CPU-overhead tables price the host work of an engine step: scheduling, input
preparation, sampling, output processing, and the forward launch. They are
built from the CPU-probe logs of Frontier's instrumented vLLM:

```bash
python -m frontier.profiling.cpu_overhead.vllm_cpu_probe --help
```

The simulator uses CPU-overhead tables when present by default. The `sys_arch`
row selection and absent-file/other-layout rules above apply to both table kinds.
Pass `--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling`
to skip them. When the eager table has `forward_launch` columns, each
eager step is priced as the slower of two streams: the device stream from the
kernel-only tables, and the host stream from the `forward_launch` and
`forward_drain` columns. This needs `pipeline_stage_id` rows for every
pipeline stage and is rejected under PD-AF. See the "CPU Overhead Profiling"
section of `frontier/profiling/README.md` for the log format, the interval
definitions, and the CSV columns.

## Metadata Check

Validate an existing profiling directory:

```bash
bash examples/profiling/smoke_metadata.sh \
  --data_path data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/qwen2_dense_test
```

This runs the profiling precision checker against the selected directory.

## Downstream Simulator Closure

Use the simulator smokes to verify that CSV profiles can be parsed and consumed by E2E simulation with dummy predictor mode disabled:

```bash
bash examples/profiling/smoke_simulator_dense_csv.sh
bash examples/profiling/smoke_simulator_moe_csv.sh
```

Default inputs:

```text
data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/qwen2_dense_test/linear_op.csv
data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/qwen2_dense_test/attention.csv

data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/Qwen3-30B-A3B-tiny/linear_op.csv
data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/Qwen3-30B-A3B-tiny/attention.csv
data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/Qwen3-30B-A3B-tiny/moe.csv
```

The MoE smoke uses `--replica_config_moe_routing_distribution_type random` because the checked-in tiny MoE dataset contains `routing_runtime_path=uniform_topk` rows. Keep the canonical routing-distribution selector aligned with the CSV contract. A mismatch should fail fast; do not work around it with a fallback dataset.

The checked-in smoke CSVs are legacy-compatible datasets without
`typed_operator_contracts`; these default runs verify legacy CSV consumption.
To verify strict typed admission, pass freshly generated current-profiler CSVs
through the same `--linear-op-csv`, `--attention-csv`, and `--moe-csv`
overrides.

Override paths when testing new CSVs:

```bash
bash examples/profiling/smoke_simulator_dense_csv.sh \
  --linear-op-csv data/profiling/vllm/<version>/compute/<device>/<model>/linear_op.csv \
  --attention-csv data/profiling/vllm/<version>/compute/<device>/<model>/attention.csv \
  --metrics-output-dir outputs/examples/profiling-simulator \
  --run-id my_dense_csv_smoke
```

```bash
bash examples/profiling/smoke_simulator_moe_csv.sh \
  --linear-op-csv data/profiling/vllm/<version>/compute/<device>/<model>/linear_op.csv \
  --attention-csv data/profiling/vllm/<version>/compute/<device>/<model>/attention.csv \
  --moe-csv data/profiling/vllm/<version>/compute/<device>/<model>/moe.csv \
  --metrics-output-dir outputs/examples/profiling-simulator \
  --run-id my_moe_csv_smoke
```

## Common Overrides

| Variable / flag | Use |
|-----------------|-----|
| `PYTHON_BIN` / `--python-bin` | Python executable for smoke scripts. |
| `MODEL` / `--model` | Model name used in output taxonomy. |
| `DEVICE` / `--device` | Device name used in output taxonomy. |
| `VLLM_VERSION` / `--vllm-version` | vLLM version: `v0.10.2` (default), `v0.28.0` or `step-5-preview`. The profiling wrappers pass it to the profiler, which checks the installed vLLM; the simulator smokes pass it to the simulator. |
| `DATA_DIR_BASE` / `--output-root` | Profiling output root. Defaults to `data/profiling/vllm/<version>` of `VLLM_VERSION`. |
| `PROFILE_METHOD` / `--profile-method` | Measurement method (see "Measurement methods"). Public CUDA wrappers default to `cuda_event`; use `record_function` for kernel-only tables; ROCm uses `device_event`. |
| `TP_SIZES` / `--tp-sizes` | Tensor parallel sizes to profile. |
| `PP_SIZES` / `--pp-sizes` | Pipeline parallel sizes for attention profiling. |
| `EP_SIZES` / `--ep-sizes` | Expert parallel sizes for MoE profiling. |
| `METRICS_OUTPUT_DIR` / `--metrics-output-dir` | Metrics output root for downstream simulator smokes. |

The lower-level linear-op options `--attn_tp`, `--ffn_tp`, and `--moe_tp`
separate semantic TP grids. Pass them through the public wrapper after `--`.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `torch`, `vllm`, or `flashinfer` is missing. | Real profiling needs the profiling environment. | Use `environment_profiling.yml` or an existing GPU profiling environment. |
| Dry-run succeeds but real profiling fails during CUDA setup. | CUDA compiler/runtime paths are not configured. | Check `CUDA_HOME`, `PATH`, `LIBRARY_PATH`, and `LD_LIBRARY_PATH`. |
| Expected CSV is missing after a run. | The profiler did not finish or wrote to a different output root. | Check `DATA_DIR_BASE`, `DEVICE`, and `MODEL`; the script prints the resolved output path. |
| Simulator smoke fails on a missing CSV. | Required profile file is absent. | Generate the CSV or pass an explicit `--*-csv` path. |
| MoE smoke fails on routing metadata. | The routing distribution does not match CSV metadata. | Align `moe_routing_distribution_type` with the CSV `routing_runtime_path`. |
| E2E loading reports an architecture profile or typed contract mismatch. | The CSV was collected for a different model profile, operator owner, TP domain, or TP size. | Regenerate the profile with the target model config and matching TP-domain grids. |
| GDN producer rejects `cuda_event` on ROCm. | ROCm timing must use the standard device event family. | Pass `--profile-method device_event`; do not alias the row to `CUDA_EVENT`. |
| SGLang artifact is missing from standard training. | Experimental replay and Kineto outputs are deliberately outside the standard CSV taxonomy. | Use a standard vLLM producer to create `gdn.csv`, or inspect the experimental artifact directly. |

Dense attention trains the prefill and decode kernels on per-request lengths in the
profiling table. Include standard rows in the merged table and record true mixed
rows to price a decode call beside prefill; decode-only measurements cannot price
that work. See `frontier/profiling/attention/standalone/README_MIXED_BATCH.md`.

### Profiling listed attention calls and expert routes

The [H200 measurement sweep](../../tests/comparison/calibration/measurement_sweep/README.md) contains complete examples for vLLM 0.10.2. Run each listed attention setting on one GPU (`--disable_ray --num_gpus 1`), with one model and one TP size. `--sweep_file FILE` replaces the input grid. The JSON `rows` array gives each call a `sweep_row_id`, `prefill_seq_lens` (new tokens), `prefill_kv_cache_sizes` and `decode_kv_cache_sizes`. The first two lists have equal length. Either phase may be empty; a decode request adds one query. The existing attention batch builder consumes the lists in prefill-then-decode order. The standard attention CSV retains them and records `prefill_requests`, `query_tokens`, `key_tokens`, `query_key_pairs`, `causal_query_key_pairs`, `decode_requests`, `decode_context_tokens` and `longest_decode_context_tokens`. A table written before the last count existed needs no conversion: training derives every count from the lists. Use the lists for heterogeneous chunks; there is no single chunk boundary for a call with several prefill requests.

For MoE, use `--routing_input_file FILE --profiled_ep_rank extremes` with a single EP size. Each entry of `routes` fixes the token count, the assignment of distinct top-k IDs per token, and the physical ranks. At EP1 there is one lane; at higher EP the rank with most routed rows and the rank with fewest are measured separately, including zero-load ranks. Ties select the lowest hottest and highest coldest rank. These are local kernel measurements on one GPU; they include no communication. The gating operation still uses its selected router, while shuffling and grouped GEMM consume the listed IDs and equal weights. `--dry_run` prints the rank tasks without GPU dependencies.

A listed MoE row records `route_id`, `route_identity` (`ID:epE:nN`), `moe_ep_rank`, `rank_role`, `domain_routed_rows`, and `time_stats.moe_grouped_gemm.local_padded_rows`. The last value counts aligned blocks with a local expert in the valid prefix of the kernel's block list, multiplied by `BLOCK_SIZE_M`. The existing `num_tokens_post_padded` is a **domain** counter and can be positive on an empty lane. Active listed operators carry `time_stats.<operator>.{min,median,max,std,count}`: times and population standard deviation in milliseconds, and the actual number of timed calls. The trainer's target remains `median`. Historical CSVs need no conversion.
