# Task: P1 decode-sequence DP collective measurement mode, post-run admission analyzer and candidate builder (D31.13)

## Goal

Implement the approved P1 design so that one GPU job per geometry (DP4 on 4 × 8 H200, DP2 on 2 × 8 H200) can measure Step-5 DP dispatch/combine inside a CUDA-graph replay of the native decode collective order with native compute gaps, and so that a CPU analyzer can decide admission and build candidate `summary.csv` tables for the measured CC backend.

The specification is the second version of the design (read it fully):
`/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-02_p1_decode_sequence_collective.md`

It already incorporates a Codex design review (`.../codex-review-3fe2c025-7fc4-4d47-9318-393f42052d8a/review.md`, findings F001–F005); read that review for the evidence behind §3.2, §3.3 preflight, §3.5, §3.7 and §4.

Acceptance (CPU only; no GPU is available to you):

1. With a `decode_sequence` section in `benchmark.json`, the benchmark builds, for every configured case, a 450-position replay mapped onto the planned calls (§3.2), with all fail-fast checks of §3.2, and on GPU would run: preflight (§3.3), timed/plain/spin_only passes (§3.3–3.4, §3.6), profiled plain replays exported in the compact per-rank kernel format that `tests/integration/step5_pd/native_decode_critical_path.py` reads, with absolute profiler timestamps (§3.5), the numerical output check (§3.6), and the outputs of §3.8. Without the section, behavior and outputs are unchanged.
2. `--list-cases` prints the sequence plan without CUDA (position counts per call, gap total per case), and fails for the four-call Item 5 `native_call_names` list.
3. A post-run CPU analyzer under `tests/integration/step5_pd/` reads the job outputs and applies A1–A7 exactly as §4 states, reusing `native_decode_critical_path.py` for the native rule; it writes an admission JSON and, only when admitted, the candidate tables of §5.1 (row drops including `graph_idle_*` at replaced keys/sizes, `reduce_scatterv_into_output` → `reduce_scatterv` with the entry point kept in `source`). The P1-rule computation must also run on native compact exports, so the native counterpart of §3.7 (last bullet) comes from the same code.
4. Unit tests (§6 list) pass, including: four-call list rejected; critical-rank statistics with unequal references, near-tied arrivals and combine/TP overlap; P1 vs native rule on a synthetic profiled timeline; A5 rejecting Codex's equal-total/changed-DP counterexample (review F001 Evidence); A7 rejecting low-CV rows with large sensitivity; candidate rows load in `MeasuredCCBackend` and resolve at the replaced keys while TP and eager DP curves stay identical.
5. Existing suites keep passing: `tests/unit/test_collective_benchmark_helpers.py`, `tests/unit/test_vllm_forward_collectives.py`, `tests/unit/test_measured_cc_backend.py`, `tests/unit/test_native_decode_critical_path.py`.
6. Native counterpart computed: run the P1-rule path on the Item 5 DP4 native exports `/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}_dp{0..3}.json.gz` (compact per-rank kernel format, decode-only steps have `context == false`) and report per-call FP8 dispatch, BF16 dispatch and combine (raw and clipped) under the P1 rule and the native rule. These files are large (tens of MB gzip each): run with `ulimit -v 31457280` and a finite `timeout`.

## Approach

- Reuse the existing benchmark machinery in `frontier/profiling/collectives/vllm_collective_benchmark.py` (`CollectiveRunner`, `prepare`, `gpu_repeat` queued timing, `call_record`, `pass_order`, sleep calibration, kernel-name pass) and the plan from `vllm_forward_collectives.py` (`forward_collectives`, `ModelShape.moe_layer_ids()`, `fp8_moe_layers`). Put the new sequence logic in a new module in the same package; keep `vllm_collective_benchmark.py` under 2,000 lines. Keep CUDA-dependent code thin and put template mapping, statistics, rules and admission logic in pure functions that CPU tests cover.
- Capture under vLLM's global `parallel_state.graph_capture(device)` (design §3.2; review §2 point 2). In-graph timing uses `torch.cuda.Event(enable_timing=True, external=True)`; there is no fallback timing path, and the preflight stops the job when the API or the outer-relative read fails.
- The sequence template is data, not code: `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_13_p1_decode_sequence/decode_sequence_template_dp4_b16.json` (format: `{"positions": [{"op", "gap_before_us"}], ...}`). The stage will copy it next to `benchmark.json`; the config gives its path. Use it in tests with the real model config `data/config/models/stepfun-ai__Step-5-Preview.json`.
- Name things in the existing vocabulary (`sequence`, `dispatch`, `combine`, `critical_rank`, `admission`, `candidate`); no filler names. No magic numbers in code paths: thresholds of §4 (5%, 2%, 3%, 2%, 5%), preflight values and run settings belong in config or named module constants that cite the design section.
- Decided already (do not reopen): ten-call `native_call_names` (§3.2); P1 rule is an approximation bounded by A6; exported durations are raw; A7 disposition; no Simulator, backend or config-schema change in `frontier/` outside `frontier/profiling/collectives/`.

## Scope and context

- Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`, branch `feat/step5-preview`, HEAD `950e52c8`.
- Task records: `task_memory/task_2026-10-15_step5_preview_h800/requirements.md` (D31.5, D31.10, D31.13), `plan.md` (last section), the design above.
- Writable paths: `frontier/profiling/collectives/`, `tests/unit/`, `tests/integration/step5_pd/`.
- Existing work to preserve: do not touch `tests/integration/step5_pd/attention_census.py` (untracked, owned by another task), `.pi/`, `.cortexkit/`, or any `task_memory/` file. Do not modify `native_decode_critical_path.py` behavior; import it.
- Environment: CPU only. Python `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (3.10.6, no torch); run tests with `PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1 ... -m pytest ... -q -p no:cacheprovider`. Temporary files under `/data/ycfeng/tmp`, not `/tmp`. No GPU job submission, no network writes, no git commits (the lead commits after review).

## Expected return

- Report language: English.
- Changed and new paths with their behavior; the `benchmark.json` `decode_sequence` example you used for `--list-cases`; checks with commands, expected and actual results; the native counterpart values of acceptance item 6.
- Anything in the design you found unimplementable or wrong for this code base, with evidence and a recommended correction; continue the rest of the work meanwhile.
