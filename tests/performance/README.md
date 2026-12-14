# Measuring simulator speed

Use **wall time inside `Simulator.run()`** as the primary measurement. It
includes the event loop and configured output. Report `Simulator.__init__()`
(initialization), `Simulator._write_output()`, `event_processing_loop`, peak
resident memory, and the full command wall time separately. Check the simulated service
results separately in `request_metrics.csv` and `system_metrics.json`.

## Compare two revisions

1. Pin the baseline and candidate in separate checkouts. Use the same
   interpreter, CPU allocation, thread limits, input, seed, predictor,
   cache state, and output settings. Use fresh output directories. Keep
   **cold-cache** runs (first-time predictor training into an empty
   `--metrics_config_cache_dir`) separate from repeated **warm-cache** pairs
   that reuse an already populated cache.
2. Alternate **pair order** so neither checkout runs first consistently (for
   example baseline then candidate on even pairs, candidate then baseline on
   odd pairs). Record both times in each pair, the per-case medians, and the
   median paired speedup (baseline time divided by candidate time). Include
   slowdowns and noisy cases.
3. Check completed requests, token counts, per-request timings, and system
   metrics. Check batch membership, placement, and ordering of dependent
   operations in a separate diagnostic trace run
   (`--metrics_config_write_json_trace`). Across separate worktrees, compare
   all non-config output files byte for byte and compare path-specific
   `config.json` with a path-aware check. Because provenance admission hashes
   absolute input paths (`requested_path` and `resolved_path`) into predictor
   cache identities, checkouts at different paths produce different `.pkl`
   cache filenames even for identical inputs; for clean fidelity comparisons
   that check cache filename equality, run both revisions from the **same
   absolute checkout root** with fresh empty cache and output directories.
4. Use a profiler separately to attribute CPU time. Report event counts,
   time spent writing results, and peak resident memory alongside run time.

## Choose cases

- [Online MoE PDD](../../examples/architecture/pdd/online/moe_model_basic_online.sh)
  and [PD-AF MoE EP](../../examples/architecture/pd-af-disagg/offline/moe_model_ep.sh)
  exercise disaggregated scheduling, EP waves, KV/M2N transfers, and per-stage
  accounting (see [stage and request metrics](../../frontier/metrics/README.md)).
- [Roofline examples](../../examples/architecture/run_roofline_matrix.sh)
  cover dense and MoE, online and offline, across the three sequential
  architectures. Increase request and token counts beyond the smoke defaults
  to exercise sustained decoding, queue pressure, and long prompts.
- [Dense](../../examples/profiling/smoke_simulator_dense_csv.sh) and
  [MoE](../../examples/profiling/smoke_simulator_moe_csv.sh) examples use
  measured operator profiles. Keep first-time training separate from reuse
  (see [training user guide](../../docs/training/README.md)).
- [Paired runs](measure_pr33_paired.py) use fixed operator times and disable
  metrics output. They isolate scheduling and event costs. Use the other
  cases to measure prediction and normal result generation.

## Online MoE PDD with measured profiles

Run from the repository root with the checked-in H800 profiles. This example
uses 48 requests, two attention DP lanes and two expert ranks. It disables
modeled CPU overhead. Keep this setting and the log level fixed across
revisions. Use a fresh output directory on every run.

```bash
mkdir -p outputs
FRONTIER_LOG_LEVEL=WARNING \
ENABLE_DUMMY_MODE=false \
MODEL_NAME=Qwen3-30B-A3B-tiny \
PREFILL_DEVICE=h800 \
DECODE_DEVICE=h800 \
TOTAL_EXPERTS=16 \
ROUTER_TOPK=8 \
MOE_ROUTING_DISTRIBUTION_TYPE=random \
NUM_REQUESTS=48 \
PREFILL_TOKENS=128 \
DECODE_TOKENS=32 \
QPS=500 \
MAX_TOKENS_IN_BATCH=256 \
LONG_PREFILL_TOKEN_THRESHOLD=64 \
LOKY_MAX_CPU_COUNT=4 \
METRICS_OUTPUT_DIR="$(mktemp -d outputs/pdd.XXXXXXXX)" \
bash examples/architecture/pdd/online/moe_model_basic_online.sh -- \
  --replica_config_attn_dp 2 \
  --cluster_config_prefill_replica_config_attn_tensor_parallel_size 1 \
  --cluster_config_decode_replica_config_attn_tensor_parallel_size 1 \
  --random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling \
  --metrics_config_cache_dir cache
```

`PREFILL_ATTN_TP` and `DECODE_ATTN_TP` stay at the script default (`2`,
matching `MOE_TP=1` and `MOE_EP=2`) so the script's preflight
`ATTN_TP == MOE_TP * MOE_EP` check succeeds, while the pass-through flags after
`--` override attention TP to `1` alongside `--replica_config_attn_dp 2`.

Warm each checkout's cache before timing. Add `--metrics_config_write_json_trace`
for a separate diagnostic run. Check 48 completed requests, 48 request rows,
1,536 generated tokens, and 48 matching KV transfer starts and ends.

For this model, the [PDD predictor](../../frontier/execution_time_predictor/sklearn_disaggregation_execution_time_predictor.py)
prices the first layer of an attention-only stage separately. The first layer
owns stage overhead. When all layers have the same dense attention variant
and communication, later layers can share one finalized prediction. Each
layer retains its global ID and contributes to the total in order. INFO
and DEBUG logging keep individual predictions for the per-layer records.
Repeat the comparison without `FRONTIER_LOG_LEVEL` to measure default logging.
