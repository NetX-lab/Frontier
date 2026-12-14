D31.13 P1 decode sequence measurement and admission
=================================================

This optional profiling mode implements the November 2, 2026 design v2. It
uses the existing ten-call control first, then full timed/plain/spin-only
CUDA graphs. Without `decode_sequence`, the existing benchmark outputs and
execution remain unchanged. GPU validation is required on the Item 5 image;
CPU tests exercise planning, capture orchestration and the admission boundary.

Start with the Item 5 benchmark configuration, replace `grid.native_call_names`
with the following ten entries, and provide all seven graph widths. Every DP
rank must have positive uniform token and logits rows; all eight DP rails must
participate. Control settings are `warmup_calls=3`, `repeats=30`,
`calls_per_repeat=5`, `passes=3`.

```json
{
  "grid": {
    "cuda_graph_batch_sizes": [1, 2, 4, 8, 16, 24, 32],
    "native_call_names": [
      "embedding_all_reduce", "attention_all_reduce",
      "dense_down_proj_all_reduce", "shared_expert_down_proj_all_reduce",
      "moe_dispatch_all_gatherv_fp8", "moe_dispatch_all_gatherv_bf16",
      "moe_combine_reduce_scatterv", "routed_expert_all_reduce",
      "logits_all_gather", "dp_batch_sync_all_reduce"
    ]
  },
  "decode_sequence": {
    "template": "decode_sequence_template_dp4_b16.json",
    "cases": [
      {"scenario": "graph_decode_b1"},
      {"scenario": "graph_decode_b2"},
      {"scenario": "graph_decode_b4"},
      {"scenario": "graph_decode_b8"},
      {"scenario": "graph_decode_b16"},
      {"scenario": "graph_decode_b24"},
      {"scenario": "graph_decode_b32"},
      {"scenario": "graph_decode_b16", "spin_scale": 0.5},
      {"scenario": "graph_decode_b16", "spin_scale": 2.0},
      {"scenario": "graph_decode_b16", "expert_gap_scale": 0.5},
      {"scenario": "graph_decode_b16", "expert_gap_scale": 2.0}
    ]
  }
}
```

This is the DP4 fragment. For DP2, select DP2 in `engine`, and change the four
sensitivity scenarios to `graph_decode_b32`. Legacy `grid.scenarios` entries
can also supply the named scenarios. Template paths are relative to the
benchmark configuration file, and absolute paths are accepted. Copy the
approved template next to that file; its original is in
`tests/fixtures/vllm_versions/step-5-preview/decode_sequence/decode_sequence_template_dp4_b16.json`.

```bash
python -B -m frontier.profiling.collectives.vllm_collective_benchmark \
  --config /path/to/benchmark.json --list-cases
```

Each geometry prints 70 distinct control cases and 11 sequence cases: seven
widths and four sensitivity cases. Every sequence has 450 positions, with
273 TP reductions, 85 FP8 dispatches, three BF16 dispatches, 88 combines and
one logits gather. The baseline template gap total is 19,979.47 microseconds.
The four-call Item 5 filter fails before CUDA initialization.

`SequenceRunner` calls the global vLLM `parallel_state.graph_capture(device)`
for all three variants. The mandatory external-event preflight runs before
any control case. It checks five changing outer delays and refreshed captured
event offsets, and has no fallback. Sequence timing reuses `gpu_repeat` with
one full forward per replay, an instance-wide EP-group device alignment, and
an enqueue-budgeted sleep. All unprofiled timings finish before any sequence
profiler starts. There are five profiled plain replays per baseline case, then
numerical checks on every configured case.

No validation verdict stops the job. Each rank records its preflight, queue,
export and numerical results and still reaches every gather, so one failing
rank cannot leave the others waiting until the job timeout. Rank 0 records
`statistics_error` on replays whose offsets or profiled sequence fail
validation and lists them under `errors` in `sequence_checks.json`; the CPU
analyzer rejects such evidence. CUDA, capture and I/O failures propagate as
before.

The new files beside the control outputs are:

- `sequence_measurements.jsonl`: one record per case/variant/pass/replay,
  containing every rank's outer total and six event offsets per MoE layer,
  critical-rank statistics, and measured/programmed sleep diagnostics.
- `sequence_summary.csv`: one sample-standard-deviation row per exported
  call/case/pass; raw durations use `decode_sequence_critical_rail`.
- `sequence_totals.csv`: timed/plain/spin-only medians, baseline profiled
  medians, perturbation, event-free collective and attributed DP totals.
- `sequence_profiled.jsonl`: compact native-readable per-rank exports with
  absolute Kineto timestamps and per-layer P1/native selections and prices.
- `sequence_checks.json`: per-rank preflight, numerical checks, observed
  communicator policies and recorded validation errors.

The existing `plan.json` gains model/template SHA-256 hashes and the sequence
plans, only when this mode is configured. The CPU analyzer can use local copies
of those two inputs if the original job paths are unavailable; their bytes
must match the recorded hashes.

Analyze both geometry jobs together. Provide the Item 5 runtime reference
JSON, with `dp2` and `dp4` entries containing `image` (immutable image digest)
and `communicator_selection` (one existing `collective_runtime_policy` result
per rank). Each measured job also needs its platform image receipt JSON with
an `image` field. The collector's Python runtime policy is observed inside the
job; the separate platform receipt supplies the launched image identity.
Preparing/retrieving those receipts belongs to the stage owner.

Each base summary is one job's measured summary. The checked-in
`data/profiling/vllm/step-5-preview/network/h200_dgx/summary.csv` pools the
DP2 and DP4 jobs: every line is the job's source line behind its `job` value,
and `summary_provenance.json` beside it names the job of each geometry. A base
summary is that job's lines with the `job` value and the header's `job,`
removed.

```bash
python -B -m tests.integration.step5_pd.decode_sequence_admission analyze \
  --job dp4=/path/to/dp4/collectives --job dp2=/path/to/dp2/collectives \
  --runtime-reference /path/to/item5_runtime_reference.json \
  --image-receipt dp4=/path/to/dp4_image_receipt.json \
  --image-receipt dp2=/path/to/dp2_image_receipt.json \
  --base-summary dp4=/path/to/dp4_base_summary.csv \
  --base-summary dp2=/path/to/dp2_base_summary.csv \
  --model-config data/config/models/stepfun-ai__Step-5-Preview.json \
  --template /path/to/decode_sequence_template_dp4_b16.json \
  --output-dir /path/to/new/admission_output
```

The analyzer validates input coverage and recomputes sample statistics from
raw rank-local intervals. A1–A7 are the sole price-admission boundary. A2's
profiled/plain comparison is per baseline case, using the median over all 90
unprofiled plain replay totals and the five profiled totals. A5 uses
the median over all 90 timed replay call means, compared with the five profiled
plain replay means; A6 compares the two raw profiler-rule medians. A7 takes
the maximum sensitivity over all four variants at DP4/b16 and DP2/b32 and all
three calls. A7 failure admits no partial width range.

It always writes `admission.json` after reading valid CLI inputs; exit 0 means
admitted and exit 1 means rejected or incomplete evidence. Valid exports also
produce `sequence_profiled_analysis.jsonl`, including the unchanged native
analyzer's per-step phases, waits and closure. Malformed evidence is recorded
as an input error and produces no new candidate. Use a fresh output directory
so previous successful candidates cannot be mistaken for a new result.

When admitted, `dp2/summary.csv` and `dp4/summary.csv` replace every pooled row
at the graph uniform DP points up to b32, including `graph_idle_*`. The builder
normalizes `reduce_scatterv_into_output` to `reduce_scatterv`, retaining the
entry point in `source`. It loads both candidates before publishing either,
checks all 42 exact points and unchanged TP/eager/unequal curves, and reports
non-monotone points and the dominant-width component deltas. Scenario names
do not restrict backend consumption; matching graph dummy/PIECEWISE lookups
receive these prices too. G/E reruns remain with the lead after GPU admission.

The same CPU rule path can evaluate the native counterpart:

```bash
ulimit -v 31457280
timeout 900 env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
  python -B -m tests.integration.step5_pd.decode_sequence_admission native \
  /data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}_dp{0,1,2,3}.json.gz \
  --model-config data/config/models/stepfun-ai__Step-5-Preview.json \
  --dp-size 4 --tp-size 8 --max-clock-offset-us 6000 \
  --output /path/to/native_counterpart.json
```

Native windows load separately. Native matching excludes mixed-prefill groups;
P1 raw prices retain native host skew and expert imbalance and are diagnostic,
not candidates. Both rules report raw and native-overlap-free clipped values.
Sleep/resource behavior, TP fusion differences and one template across widths
remain the design's limitations; GPU gates bound the observed proxy, not every
native compute pattern.
