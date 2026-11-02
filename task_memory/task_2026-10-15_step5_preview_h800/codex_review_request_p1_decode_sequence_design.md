# Review request: P1 decode-shaped DP collective measurement design (D31.13)

Report language: English findings.

This is a design review. Do not edit files.

## Scope

- Design under review: `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-02_p1_decode_sequence_collective.md`
- Frontier repository (LLM inference discrete-event simulator): `/data/ycfeng/Frontier/.worktrees/step5-preview`
  - Benchmark to extend: `frontier/profiling/collectives/vllm_collective_benchmark.py`, plan source `frontier/profiling/collectives/vllm_forward_collectives.py`
  - Consumer of the result: `frontier/cc_backend/backends/measured_cc_backend.py`, config `frontier/cc_backend/cc_backend_config.py` (`MeasuredCCBackendConfig.summary_csv_path`)
  - Current measured tables: `data/profiling/network/h200_dgx/step5_tp8_dp4/summary.csv`, `data/profiling/network/h200_dgx/step5_tp8_dp2/summary.csv`
  - Native critical-path analyzer that defines the native comparison numbers: `tests/integration/step5_pd/native_decode_critical_path.py`
- Native vLLM source used by native and by the benchmark: `/data/ycfeng/tmp/d29_published_sources01/source/vllm` (for example `distributed/parallel_state.py` `graph_capture`, the DP all-gather/reduce-scatter entry points, FlashInfer TP all-reduce communicator)
- Evidence: `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_13_p1_decode_sequence/` (scripts, `decode_sequence_template_dp4_b16.json`, `lane_width_histogram.json`, `t036_step_sums.json`); native trace exports `/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}_dp{0..3}.json.gz`
- Prior GPU stage that the new runs will copy: `/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective04/` (`before5/benchmark.json`, `sequence.json`)
- Task records: `requirements.md` (D31.5, D31.10, D31.13), `progress.md` (last section), `test_report_2026-10-29_item5_device_timeline.md` in the same task directory.

## Background

Frontier vs native vLLM on 64 H200 (P32 + D32, DP4/TP8/EP32): Frontier TPOT is 11.5% too fast. Frontier prices DP dispatch/combine from a five-call CUDA-graph statistic. Native decode pays more per call once rail waiting is included. The user approved a profiling-side measurement that replays the native decode collective order and compute gaps on 32 + 16 H200; the result may enter Frontier only as rows in the existing `summary.csv` format (no Simulator core change), with CV ≤ 5%.

## Questions

1. **Correctness of the measurement.**
   - Can `torch.cuda.Event(enable_timing=True, external=True)` recorded during stream capture be read with `elapsed_time` against an outer, non-captured begin event after `graph.replay()`? Is the in-job preflight (§3.3) sufficient to catch a wrong timing path?
   - Is capturing the whole forward under `parallel_state.graph_capture(device)` with all groups correct for the vLLM version in the source tree, including the FlashInfer TP all-reduce (Lamport buffers reused across 273 calls inside one graph) and the DP all-gatherv / reduce_scatterv entry points? Any buffer-reuse or ordering hazard when the same tensors are reused for every layer?
   - Is the critical-rank rule (§3.6: largest `r1 − ref` within a TP group; `ref` right after a TP all-reduce) a sound counterpart to the native critical-path analyzer? Is the mean over layers of the critical rank's dispatch/combine the right per-call value for Frontier's per-layer pricing, or does it double count or miss rail waiting that Frontier already prices elsewhere (for example in the TP all-reduce or stage sync)?
   - Do in-graph event nodes change the collective timing enough to matter (the 2% `timed/plain` gate)?
2. **Use in Frontier.**
   - Check `measured_cc_backend.py`: will the candidate table rows (op relabel `reduce_scatterv_into_output` → `reduce_scatterv`, removal of `graph_idle_b8` and `graph_decode_b1..b32` rows at replaced keys/sizes, new `sequence_decode_b*` scenarios, extra `spin_scale`/`cv` columns) load and be looked up exactly where decode dispatch/combine is priced for G and E? Is anything else keyed on these rows (prefill, idle lanes, logits)?
   - Does replacing the price of DP dispatch/combine with a critical-rail value interact with how Frontier composes DP lanes (max over lanes, stage sync), so that waiting is counted twice?
3. **Plan coverage.** Are the widths (b1–b32 for DP4 and DP2), spin-scale sensitivity (0.5, 2.0), passes/repeats, and the same-allocation five-call control enough to decide admission? Is anything required by D31.5 or D31.10 missing?
4. **Admission and limitations.** Are A1–A4 the right gates? Are the limitations in §8 complete and correctly stated? Is the expectation in §4 (sequence values between five-call and native) justified?

## Expected output

Concrete errors with file:line evidence, severity, and a recommended correction for each. Also list design points you confirmed as correct, with evidence.
