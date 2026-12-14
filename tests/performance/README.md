# Measuring simulator speed

Use **wall time inside `Simulator.run()`** as the primary measurement. It
includes the event loop and configured output. Report initialization and
the entire command separately. A change in simulated request latency or
throughput is a behavior change to investigate.

## Compare two revisions

1. Pin the baseline and candidate in separate checkouts. Use the same
   interpreter, CPU allocation, thread limits, input, seed, predictor,
   cache state and output settings. Use fresh output directories.
2. Alternate which checkout runs first. Record both times in each pair,
   the per-case medians and the median paired speedup (baseline time
   divided by candidate time). Include slowdowns and noisy cases.
3. Check completed requests, token counts, per-request timings and system
   metrics. Check batch membership, placement and ordering of dependent
   operations in a separate trace run. Investigate any numerical differences
   before accepting a speedup.
4. Use a profiler separately to attribute CPU time. Report event counts,
   time spent writing results and peak resident memory alongside run time.

## Choose cases

- [Roofline examples](../../examples/architecture/run_roofline_matrix.sh)
  cover dense and MoE, online and offline, across the three sequential
  architectures. Increase request and token counts beyond the smoke defaults
  to exercise sustained decoding, queue pressure and long prompts.
- [Dense](../../examples/profiling/smoke_simulator_dense_csv.sh) and
  [MoE](../../examples/profiling/smoke_simulator_moe_csv.sh) examples use
  measured operator profiles. Keep first-time training separate from reuse.
- [Paired runs](measure_pr33_paired.py) use fixed operator times and disable
  metrics output. They isolate scheduling and event costs. Use the other
  cases to measure prediction and normal result generation.
