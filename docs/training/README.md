# Training User Guide

## Modification History

| Date       | Summary of Changes |
| ---------- | ------------------ |
| 2026-11-27 | Documented shuffling training on the routed rows of the EP domain with the load-imbalance set read by the ratio. |
| 2026-11-27 | Documented when the decode attention kernel fits the longest decode context. |
| 2026-11-28 | Documented the active experts of a lane as a third grouped GEMM work count and when it is fitted. |
| 2026-11-27 | Documented grouped GEMM training on lane work counts and cache reuse across standalone and simulator training. |
| 2026-11-14 | Documented the startup check that lists the missing compute tables of the selected vLLM version. |
| 2026-10-15 | Updated the release version to `pre-release-v0.4`. |
| 2026-10-14 | Documented the full input layout (kernel-only, kernel-gap and CPU-overhead tables), the E2E-only inputs, the GDN manifest requirement, and replaced the broken `mlp` alias with `linear_op`. |
| 2026-09-17 | Documented the temporary GDN mixed-batch prefill approximation in co-location. |
| 2026-09-14 | Documented the standard CPU-safe GDN training and artifact-loading path. |
| 2026-09-14 | Documented ROCm `DEVICE_EVENT` identity, dataset fingerprints, and experimental SGLang exclusion. |

## Scope

This guide explains the role of `frontier.training` in the `pre-release-v0.4`
repository.

Training converts profiling CSVs into cached execution-time predictor models. The E2E simulator uses those predictors when dummy mode is disabled.

> Note: During E2E simulation, Frontier checks the predictor cache. If a required predictor is missing, the simulator trains it from the configured profiling CSVs and writes it to the cache, so standalone training is optional for normal E2E runs. Standard GDN is the exception: the simulator only loads GDN estimators from the cache and never trains them, so train them with `frontier.training gdn` first (see [Standard GDN](#standard-gdn)).

## When to Run Training Separately

Run standalone training when you want to:

- verify that profiling CSVs contain the columns needed by the predictor;
- pre-warm `cache/` before a benchmark run;
- debug a predictor training error without running a full simulation;
- compare predictor artifacts across profiling datasets or model settings.

You usually do not need standalone training when:

- you are running the checked-in examples in dummy predictor mode;
- you are running an E2E simulator smoke that already points to valid CSVs;
- you only want to validate CLI wiring or output paths.

## Environment

From the repository root:

```bash
conda activate frontier
python -m pip install -e ".[test]"
export PYTHONPATH=$PWD
```

If you are training from newly collected GPU profiles, collect those profiles in the profiling environment first. The training CLI itself consumes CSV files and writes sklearn artifacts to a cache directory.

## CLI Entry Point

Show the training help:

```bash
python -m frontier.training -h
python -m frontier.training.cli -h
```

Available subcommands:

```text
moe
linear_op
attention
gdn
```

The parser also lists a deprecated `mlp` subcommand. It defines no arguments,
so it cannot run a training job; use `linear_op`.

## Inputs and Outputs

### Inputs

Training uses the same profiling taxonomy as the simulator. The standalone
CLI reads the operator tables and `gdn.csv`; the other files are read only by
E2E simulation (see [Inputs selected by E2E simulation](#inputs-selected-by-e2e-simulation)).

```text
data/profiling/vllm/<version>/compute/<device>/<model>/
├── linear_op.csv                  # CUDA_EVENT operator tables
├── attention.csv
├── moe.csv
├── gdn.csv                        # standard GDN table
├── linear_op_kernel_only.csv      # KERNEL_ONLY operator tables
├── attention_kernel_only.csv
└── moe_kernel_only.csv
data/profiling/vllm/<version>/other_overhead/<device>/<model>/
├── kernel_gap.csv
├── kv_cache_blocks_kernel_only.csv
├── input_preparation_kernel_only.csv
└── sampling_kernel_only.csv
data/profiling/vllm/<version>/cpu_overhead/<network_device>/<model>/
├── cpu_overheads.csv              # CPU overheads of eager steps
└── cpu_overheads_kernel_only.csv  # CPU overheads of kernel-only steps
```

ROCm operator tables use the `_device_event` suffix instead, for example
`linear_op_device_event.csv`. The checked-in `data/profiling/vllm/v0.10.2/compute/h200/`, `data/profiling/vllm/v0.10.2/other_overhead/h200/`, and `data/profiling/vllm/v0.10.2/cpu_overhead/h200_dgx/` directories follow this layout for
`Qwen3-235B-A22B`, `Qwen3-30B-A3B-tiny`, and `llama2_7b_dense_example` (the
dense model has no `moe*.csv`).

CPU-overhead tables carry a `sys_arch` row key. `docs/profiling/README.md`
gives the reading rules for the key, an absent file, and a table without rows
for the run.

Use `measurement_type` to match the CSV measurement family. Each family comes
from one profiling method (`--profile-method` in the `examples/profiling/`
wrappers):

- `CUDA_EVENT`: `cuda_event`, the default of the public profiling examples.
- `DEVICE_EVENT`: `device_event`, required on ROCm and by the standard GDN
  producer.
- `KERNEL_ONLY`: `record_function`, which writes the `*_kernel_only.csv`
  tables.

`linear_op.csv` files generated by the current profiler carry two identity
layers:

- `model_architecture_profile` identifies the architecture profile for the CSV.
- `typed_operator_contracts` maps each measured operator to its exact owner,
  layer/width identity when applicable, and semantic TP/EP selection.

The nested contract `profile_id` is the per-operator form of the same resolved
profile identity. It is generated with the row rather than supplied as a second
user setting.

### Outputs

By default, trained predictor artifacts are written under:

```text
cache/
```

You can override this with `--output_dir`. E2E simulation reads and writes predictor cache files through `metrics_config.cache_dir`, which also defaults to `cache`.

### Inputs selected by E2E simulation

The E2E predictor reads these inputs from the `--random_forrest_execution_time_predictor_config_*_input_file`
paths, whose defaults follow the layout above: `{DEVICE}` is
`--replica_config_device`, `{NETWORK_DEVICE}` is
`--replica_config_network_device`, and `{MODEL}` is the model name.

- **Kernel-only tables.** E2E trains the `KERNEL_ONLY` family when it prices
  steps from kernels alone: CUDA Graph decode (`--decode_cuda_graph_mode`
  other than `none`, or `--use_cuda_graph` for the PD-AF decode roles) and
  two-stream eager steps. To pretrain the grouped GEMM for this family, pass
  `moe_kernel_only.csv` to `frontier.training moe` with `--measurement_type KERNEL_ONLY`.
  When E2E uses kernel gaps, it pairs that time model with a kernel-count
  model on the same features.
- **CPU-overhead tables.** `skip_cpu_overhead_modeling` defaults to `False`, so
  CPU-overhead models train from present tables using the model, attention TP,
  and `sys_arch` selection described in `docs/profiling/README.md`. An absent file warns; a present
  table without matching rows stops. Pass
  `--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling`
  to skip these models.
  With CPU-overhead modeling on and `forward_launch` columns in the eager
  table, each eager step is priced as the slower of two streams: the device stream from the kernel-only tables
  and the host stream from `forward_launch`. That table then needs
  `pipeline_stage_id` rows for every pipeline stage of the replica, and PD-AF
  rejects it.
- **Kernel gap.** `kernel_gap.csv` (written by `frontier.profiling.other_overhead.kernel_gap`)
  holds measured values, not a trained model. When the file exists and dummy
  mode is off, a kernel-only step pays the gap once per kernel it launches.
  The row is selected by `execution_mode` and by `num_tensor_parallel_workers`
  equal to the replica's attention TP size. PD-AF, models with GDN layers, and
  speculative decoding stop with an error while the file exists; remove it for
  those runs. Without the file, a cluster gives one warning when it prices its
  first kernel-only step, and the gap is not modeled.

## Standalone Training Commands

### Linear operators

```bash
python -m frontier.training linear_op \
  --dataset_path data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/qwen2_dense_test/linear_op.csv \
  --output_dir cache \
  --measurement_type CUDA_EVENT \
  --model_name qwen2_dense_test \
  --device rtx_pro_6000 \
  --tensor_parallel_size 1
```

Use standalone `linear_op` training for dense linear operators and common
attention, normalization, and residual operations.

The standalone trainer resolves a TP key separately for each operator through
the operator registry and model architecture profile. Replicated operators use
TP=1; attention-owned operators use the effective attention TP; profile-owned
dense FFN operators use their declared TP domain. The command's
`--tensor_parallel_size` selects the requested runtime parallel size, while
each target loads the CSV row for its mapped TP key.

Standalone `linear_op --is_moe` trains common attention, normalization, and
residual operators while skipping dense MLP targets. Shared-expert predictors
are trained through the E2E predictor manager's typed linear-op path.

### Attention

Dense attention fits one model per measured kernel and measurement type. `attn_prefill`
uses total query tokens and query-key pairs. It also fits the request count when that
count varies, and total key tokens when the training rows contain cached context.
`attn_decode` uses the decode request count, their total cached context, and the
number of prefill tokens beside them. It also fits the longest cached context of
one decode request when the training rows hold decode calls whose requests differ
in context: such a call takes longer than a call with the same total context in
equal requests, and rows of equal context alone cannot show it. Scheduled counts
that match training rows return their mean measured time. Otherwise the model
applies its learned ratio to
the fixed time plus a non-negative time per unit of work. To price decode beside
prefill, profile true mixed rows and include them in the training table.

Layer-only attention training:

```bash
python -m frontier.training attention \
  --layer_dataset_path data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/qwen2_dense_test/attention.csv \
  --output_dir cache \
  --measurement_type CUDA_EVENT \
  --model_name qwen2_dense_test \
  --device rtx_pro_6000 \
  --tensor_parallel_size 1
```

Full attention training with compute-dependent models:

```bash
python -m frontier.training attention \
  --layer_dataset_path data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/qwen2_dense_test/attention.csv \
  --compute_dataset_path data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/qwen2_dense_test/linear_op.csv \
  --output_dir cache \
  --measurement_type CUDA_EVENT \
  --model_name qwen2_dense_test \
  --device rtx_pro_6000 \
  --tensor_parallel_size 1
```

When `--compute_dataset_path` is omitted, the CLI trains layer models only and skips compute-dependent attention models such as projections, RoPE, LayerNorm, and residual add.

### MoE

```bash
python -m frontier.training moe \
  --dataset_path data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/Qwen3-30B-A3B-tiny/moe.csv \
  --output_dir cache \
  --measurement_type CUDA_EVENT \
  --model_name Qwen3-30B-A3B-tiny \
  --device rtx_pro_6000 \
  --moe_tensor_parallel_size 1 \
  --expert_parallel_size 1 \
  --routing_runtime_path uniform_topk \
  --gating_runtime_context prefill_hot
```

The MoE trainer covers routed-expert gating, shuffling, and grouped GEMM. Its
`--moe_tensor_parallel_size` selects intra-expert TP, while
`--expert_parallel_size` selects routed expert placement. Shared-expert linear
work remains in `linear_op.csv` and uses its profile-owned TP semantics
independently of routed EP.

For `moe_grouped_gemm`, standalone and simulator training use all routes of
one TP/EP slice. If it records the padded counter and every row has a known
local padded count, both fit a fixed time plus a time per `domain_routed_rows`
and per `local_padded_rows`. A third count, `active_local_experts` (the
experts of the lane that received at least one routed row), is fitted as well
when the rows of the slice can separate it: the kernels read the weights of
every active expert whatever the number of its rows. The count is left out,
and training logs the omission, when the fixed time and the three counts are
not linearly independent over the trained rows, for example when every local
expert is active in every row. No option selects the form. The configured
regressor learns the ratio of
measured time to that fit. With the same slice and fit settings, standalone,
co-location and disaggregated training share one cache file. At runtime an
exact match of the fitted work counts returns the mean measured time of those
rows; other queries use the fit. A table that stops at small token counts
separates the time per active expert from the time per padded row poorly, so
measure the whole token range the simulated workload reaches. An undetermined time is an error. If some local counts
are unknown, all routes use the legacy routed/padded forest. Without the
counter the features remain the full load-imbalance set, or `num_tokens` for
a table without that set. Legacy cache keys remain specific to the training entry.

For `moe_shuffling`, a table that records the load-imbalance set is fitted as
a fixed time plus a time per `domain_routed_rows`: the tokens of the EP domain
times their top-k, computed from the `num_tokens` and `router_topk` columns.
The configured regressor learns the ratio of measured time to that fit from
the same count and the load-imbalance set, so the spread of a lane's rows over
its experts changes the time at equal rows. Standalone, co-location and
disaggregated training share one cache file. At runtime a lane without routed
rows of its own costs nothing. A table without the load-imbalance set keeps
`num_tokens` as its only feature. A backend that fuses the permutation into
grouped GEMM trains no shuffling model.

Keep `--routing_runtime_path` and `--gating_runtime_context` aligned with the
CSV metadata. A missing match stops training with an error. When
`typed_operator_contracts` is present, the MoE trainer validates every row
before applying scalar filters.

### Standard GDN

Standard GDN profiling uses a separate `gdn.csv` input and the `DEVICE_EVENT`
measurement family. The GDN path is phase-aware and trains six estimators:

```text
gdn_input_projections_prefill
gdn_core_prefill_prefill
gdn_output_projection_prefill
gdn_input_projections_decode
gdn_core_decode_decode
gdn_output_projection_decode
```

Train the fixture or a collected standard GDN profile with the direct CLI
dispatch:

```bash
python -m frontier.training.cli gdn \
  --dataset_path tests/fixtures/pr31_hybrid/gdn.csv \
  --output_dir outputs/gdn-fixture-models \
  --measurement_type DEVICE_EVENT \
  --model_architecture_profile qwen3_5_moe \
  --quant_signature none \
  --device cpu \
  --tensor_parallel_size 1 \
  --runtime_stack_signature synthetic_cpu_v1
```

The dataset is filtered by model/profile identity, quantization signature,
device, TP, measurement family, and runtime stack. The remaining rows must
describe one runtime contract, including the GDN backend, rank aggregation,
prefill/decode backends, layout flags, dtypes, and GDN dimensions. `CUDA_EVENT`
and `DEVICE_EVENT` rows are separate measurement families and are never mixed.

The standard ROCm producer writes this input at
`data/profiling/vllm/<version>/compute/<device>/<model>/gdn.csv`. The trainer records the
CSV's SHA-256 `dataset_fingerprint` in the manifest identity. When the
simulator's model manager loads an existing artifact, it recomputes the
fingerprint for the configured `gdn_input_file` and rejects an artifact made
from changed CSV bytes. This prevents a stale six-task cache from silently
serving a different dataset.

For a collected profile, pass the simulator's cache directory
(`--metrics_config_cache_dir`, default `cache`) as `--output_dir`. The
simulator reads `gdn_manifest.json` directly from that directory and stops
with `FileNotFoundError` when it is missing. Each cache directory holds one
`gdn_manifest.json`.

The standard feature contract contains physical batch features:

```text
batch_size, batch_num_tokens, max_query_len, query_len_cv,
num_stateful_requests
```

The producer writes `query_len_cv` and `num_stateful_requests`. When importing
rows with explicit `query_lens`, the loader derives dispersion from those lengths
and validates any supplied `query_len_cv`; this also preserves exact feature
keys across CSV serialization. Legacy rows may omit both `query_lens` and
`query_len_cv` only when the batch token total and maximum query length establish a uniform batch. Ragged
rows without either lengths or dispersion are rejected.

Decode prediction does not use context length or request history as a cost
feature. Profiling and training rows must contain a single phase; mixed rows
remain rejected. During simulation, a batch containing both prefill and decode
uses the **prefill estimators for the entire batch's GDN work** and emits a
`RuntimeWarning`. This is a temporary approximation, particularly relevant to
**co-location**: a scheduler can combine a running request's decode token with
a newly admitted request's prefill chunk. For example, 31 prefill tokens plus
one decode token are queried as a two-request, 32-token GDN prefill workload.
All scheduled query lengths and the true number of stateful requests are
preserved. The scheduler, request phases, KV allocations and GDN slot ownership
remain unchanged; only the GDN prediction phase is approximated. Full-attention
layers retain their normal prediction path and still require matching mixed
attention profiles containing decode beside prefill. Pure-prefill and pure-decode
prediction remain unchanged, including a one-token final prefill chunk.

No native mixed-batch timing parity has been established. The approximation can
affect predicted latency and throughput, and ragged or partly stateful batches
may lie outside the prefill profiling coverage. GDN core timing is reported
under `gdn_core_prefill`, with `gdn_core_decode` zero for this approximation.
The standard Python warning filter limits repeated messages at the same call
site; a warning does not convert the profile into native mixed-batch evidence.

`gdn_layer_e2e` may be present in a raw CSV
for diagnostics, but it is deliberately ignored by training and prediction;
runtime cost is the sum of input projections, the phase-specific GDN core, and
the output projection.

Each successful run writes six immutable `<task>.<generation>.pkl` estimator
files, then atomically replaces `gdn_manifest.json` to publish the complete
set. An interrupted retraining leaves the previous manifest and generation
usable. Readers retain the files named by their original manifest even when
a concurrent writer publishes a new generation. Old generations are retained;
publication does not delete them. The manifest records the complete identity, task-to-file
mapping, feature names, and target columns. The simulator loads these files
from the configured predictor cache; `GDNPredictor` never fits at runtime.
Exact profiled feature rows are used first. An out-of-range query emits a
warning and uses the estimator without clipping or cross-TP scaling.

GDN artifacts are standard training inputs only when they satisfy this schema.
Graph replay, rank JSON, routed-count, and GDN trace artifacts remain
experimental outputs and are not discovered by the standard trainer.

### Experimental SGLang artifacts

SGLang primitive replay under `frontier/profiling/experimental/sglang/` uses
the `HIP_GRAPH_REPLAY` measurement label and emits rank/shape/correctness
artifacts. The Kineto importer emits `gdn-trace-summary.csv/json` with
`experimental_trace=true` and `measurement_source=sglang_kineto_trace`.
These artifacts are diagnostic and remain outside the standard
`DEVICE_EVENT`/`gdn.csv` training path. Routed replay receives deterministic
counts from Frontier's shared routing helper or an explicit expert-count JSON;
it never infers a training row from a live router trace.

The training and loading checks can run on CPU with a synthetic fixture. They
do not execute vLLM HIP kernels, AITER/MXFP4 paths, RCCL collectives, or
SGLang graph capture. Those checks remain **SKIP: AMD/MI355X hardware unavailable**
in Frontier's checks.

## E2E On-Demand Cache Training

When dummy predictor mode is disabled, E2E simulation initializes execution-time predictors from the configured CSVs. The predictor path works as follows:

1. Resolve profiling CSV paths and the model architecture profile from CLI/config values. Default paths are in the directory of the selected `--vllm_version`. If a compute table that the active predictor families read is missing, startup stops before any training. The error lists each missing path with the profiler command that writes it, and names the dummy-mode flag. It never reads another version's table instead.
2. Validate `model_architecture_profile` against the active model profile when the CSV carries that column.
3. When `typed_operator_contracts` is present, parse every typed row and select exact operator, TP, EP, and width identities where the predictor path requires them. Legacy CSVs use the scalar compatibility path.
4. Build the cache identity from predictor settings, architecture profile, typed contract signature, and profiling inputs.
5. Check `metrics_config.cache_dir` for the matching cached model file.
6. Load an existing match, or train the missing model during simulator initialization and save it to cache.

This means a normal E2E command can train missing predictors automatically:

```bash
python -m frontier.main \
  --simulation_mode offline \
  --sys_arch co-location \
  --cluster_config_num_replicas 1 \
  --replica_config_model_name qwen2_dense_test \
  --replica_config_attn_tensor_parallel_size 1 \
  --replica_config_num_pipeline_stages 1 \
  --cc_backend_config_type analytical \
  --replica_scheduler_config_type vllm_v1 \
  --request_generator_config_type synthetic \
  --synthetic_request_generator_config_num_requests 1 \
  --length_generator_config_type fixed \
  --fixed_request_length_generator_config_prefill_tokens 8 \
  --fixed_request_length_generator_config_decode_tokens 2 \
  --interval_generator_config_type poisson \
  --poisson_request_interval_generator_config_qps 1.0 \
  --no-random_forrest_execution_time_predictor_config_enable_dummy_mode \
  --random_forrest_execution_time_predictor_config_linear_op_input_file data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/qwen2_dense_test/linear_op.csv \
  --random_forrest_execution_time_predictor_config_atten_input_file data/profiling/vllm/v0.10.2/compute/rtx_pro_6000/qwen2_dense_test/attention.csv \
  --random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling \
  --metrics_config_output_dir outputs/examples/profiling-simulator \
  --metrics_config_run_id training_on_demand_smoke \
  --metrics_config_write_metrics \
  --metrics_config_store_request_metrics \
  --no-metrics_config_store_plots \
  --no-metrics_config_enable_chrome_trace \
  --no-metrics_config_write_json_trace
```

The profiling smoke scripts in `examples/profiling/` use this path for downstream CSV validation.

### Historical allowlist admission

For historical profiling files, [allowlist.py](../../frontier/provenance/allowlist.py)
checks the manifest path and reads `data/profiling/vllm/historical_allowlist.json`
on every load. The process reuses the last parsed inventory only when the entire
text matches. A change triggers parsing and validation even if the size and
modification time stay the same. Profiling file size and SHA-256 checks still apply.

## Cache Management

| Setting                               | Default | Use                                      |
| ------------------------------------- | ------- | ---------------------------------------- |
| `--metrics_config_cache_dir`          | `cache` | Cache root used by E2E simulation.       |
| `--output_dir` in `frontier.training` | `cache` | Output root used by standalone training. |

Use the same cache directory when you want standalone training and E2E simulation to share artifacts.

Do not copy cached model files between incompatible CSVs or predictor settings. Cache filenames include a hash, but the safest workflow is to regenerate cache files from the CSVs used by the target run.

### Single-row prediction

On a cache miss, direct cost and per-unit ratio queries can evaluate a sequential,
single-output random forest one tree at a time. The [prediction code](../../frontier/execution_time_predictor/random_forest_prediction.py)
uses scikit-learn's forest input validation and native tree predictions, with
the same tree order and one final division. Training and the model files stay
unchanged. Other estimators and multi-row queries use their normal `predict`.

When upgrading scikit-learn, check the internal `_validate_X_predict` and
`tree_.predict` calls against native forest prediction. Run
`python -m pytest tests/unit/test_operator_cost_source.py tests/unit/test_per_unit_times.py -k single_row_forest`
and compare the [online PDD example](../../tests/performance/README.md) with the previous revision.

## Troubleshooting

| Symptom                                      | Cause                                                                                               | Fix                                                                                                 |
| -------------------------------------------- | --------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Standalone training reports missing dataset. | The CSV path is wrong or the profile was not generated.                                             | Check `data/profiling/vllm/<version>/compute/<device>/<model>/`.                                                   |
| Training fails with missing columns.         | The CSV schema does not match the selected predictor path.                                          | Regenerate the profile with the matching example script and measurement family.                     |
| MoE training has no matching rows.           | `routing_runtime_path`, `gating_runtime_context`, TP, or EP settings do not match the CSV metadata. | Align CLI settings with the CSV.                                                                    |
| E2E training reports a profile or typed operator mismatch. | The CSV profile, operator owner, TP/EP domain, or selected width does not match the runtime model contract. | Regenerate the CSV for the active model profile and parallel settings; keep the failure visible. |
| E2E startup stops with "Required compute tables are missing". | The selected version's directory lacks a table that the run reads. | Run the profiler command printed for each table, pass an explicit input path, or enable dummy mode. |
| E2E run spends time training at startup.     | Predictor cache was missing.                                                                        | Pre-run standalone training if startup time matters.                                                |
| E2E run uses fixed latencies.                | Dummy predictor mode is enabled.                                                                    | Pass `--no-random_forrest_execution_time_predictor_config_enable_dummy_mode` and provide CSV paths. |
