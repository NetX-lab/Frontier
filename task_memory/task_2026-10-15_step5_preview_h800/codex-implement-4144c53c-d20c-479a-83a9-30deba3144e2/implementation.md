**1. Assignment and outcome.**

Implemented D31.13 against the November 2, 2026 design v2 and Codex review F001–F005. Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`. Project writes were confined to `frontier/profiling/collectives/`, `tests/unit/`, and `tests/integration/step5_pd/`; temporary inputs, outputs and test artifacts used `/data/ycfeng/tmp/codex-implement/4144c53c-d20c-479a-83a9-30deba3144e2`.

The assigned implementation and required CPU checks are complete. Final review, acceptance, commits, staging and execution remain with Claude. No GPU operations, dependency changes, Git operations, task-record updates or remote writes were performed.

The implementation preserves the complete ten-call control, excludes host DP synchronization from the device sequence, exports raw candidate durations, treats the P1 critical-rank rule as an A6-bounded approximation, and admits no candidate when A7 fails. Simulator, measured-backend and simulator config-schema source were not changed.

The scope snapshot reports eight changed paths, no removed files and no bytecode changes. The pre-existing `attention_census.py` and the imported `native_decode_critical_path.py` remain byte-identical to their initial snapshots. No task-memory files were edited.

**2. Changes.**

- Modified [vllm_collective_benchmark.py](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/profiling/collectives/vllm_collective_benchmark.py:498). `gpu_repeat` accepts an optional repeat divisor and completed-event reader. `main` adds optional sequence planning, SHA-256 input receipts, CUDA-free listing and mandatory preflight before controls. Control timings finish before sequence execution; the control kernel-name profiler runs afterward. Logits issue inputs are exposed for numerical checking. The module is 894 lines. Without `decode_sequence`, the existing execution path and output schema remain unchanged.
- Added [decode_sequence.py](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/profiling/collectives/decode_sequence.py:94). `map_sequence` validates geometry, uniform participation, complete call selection, identical TP layouts/bytes, planned multiplicities, native order and template gaps. `sequence_cases` resolves configuration and relative template paths. Pure functions implement rank-local statistics, sample CV, summary rows, preflight validation and FP8/BF16-weighted step deltas. Design thresholds and run settings are named constants.
- Added [decode_sequence_runner.py](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/profiling/collectives/decode_sequence_runner.py:48). `SequenceRunner` captures timed/plain/spin-only variants under global vLLM `parallel_state.graph_capture(device)`, uses six external events per MoE layer, reuses queued timing and calibrated sleeps, exports absolute Kineto timestamps, runs numerical checks and writes the five specified sequence outputs. All sequence timing finishes before profiling starts. Baseline cases receive five plain profiles; every configured case receives a numerical check.
- Added [decode_sequence_profile.py](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/profiling/collectives/decode_sequence_profile.py:75). Pure profiler analysis computes P1/native selections, raw and overlap-free clipped prices, reference spreads and TP diagnostics. Kernel identity checks use token boundaries so `RING_LL128` cannot satisfy the required `RING_LL` identity.
- Added [decode_sequence_admission.py](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/decode_sequence_admission.py:188). The CPU CLI streams measurements, checks model/template receipts and coverage, recomputes statistics and totals, applies A1–A7, and reuses unchanged native matching and phase accounting. Candidate generation removes every pooled row at replaced keys/sizes, including graph-idle rows, normalizes `reduce_scatterv_into_output` to `reduce_scatterv`, and preserves the entry point in `source`. Both candidates are staged and loaded before publication; checks cover exact lookups, unchanged TP/eager/unequal curves, non-monotone points and dominant-width component deltas. The `native` subcommand computes the counterpart through the same profiler-rule code.
- Added [decode_sequence.md](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/decode_sequence.md:1). Documents configuration, outputs, runtime/image receipts, portable input overrides, admission semantics, candidate lookup scope and native analysis commands.
- Added [test_decode_sequence.py](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/unit/test_decode_sequence.py:1). Covers 70 geometry/width/scale planner scenarios, fail-fast checks, CLI listing, unequal references, near-tied arrivals, overlap accounting, capture orchestration, external-event preflight, absolute timestamps and numerical output validation.
- Added [test_decode_sequence_admission.py](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/unit/test_decode_sequence_admission.py:1). Covers gate failures, F001's equal-total/changed-DP counterexample, low-CV/high-sensitivity rejection, candidate integration and a complete synthetic job-output/CLI path using the real model and 450-position geometry.

A4 requires an explicit Item 5 runtime reference and platform image receipts for the measured jobs. The collector records communicator selection inside the job; the platform receipt provides the launched immutable image digest. This is an implementation interface needed to establish the design's runtime equality, because the existing Python collector cannot independently prove its launched image digest. The receipt preparation remains a stage-owner prerequisite.

A2's profiled/plain comparison runs once per baseline case, using the median of all 90 unprofiled plain replay totals against the median of five profiled totals. Timed/plain remains per case/pass. A5 similarly uses all 90 timed replay call means against the five profiled replay call means. Local model/template overrides are accepted only when their SHA-256 hashes match the measured plan.

The runnable listing examples are `benchmark_dp4.json` and `benchmark_dp2.json` under the scratch root. Both use TP8, PP1, BF16, expert parallelism, `allgather_reducescatter`, seven graph widths, control settings 3 warmups/30 repeats/5 calls per repeat/3 passes, and the real Step-5 model config. The DP4 fragment used was:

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

The saved examples explicitly include both scale fields with their default values. DP2 changes the engine DP size to two and the four sensitivity scenarios to `graph_decode_b32`. The approved template was copied beside these scratch configurations.

**3. Verification.**

All commands ran from the working root. The interpreter was `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python 3.10.6, CPU-only and without Torch. Define the following paths for the commands below:

```bash
PY=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
S=/data/ycfeng/tmp/codex-implement/4144c53c-d20c-479a-83a9-30deba3144e2
```

**PASS — final required tests.** Executed on the final source:

```bash
env PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1 \
  "$PY" -B -m pytest \
  tests/unit/test_decode_sequence.py \
  tests/unit/test_decode_sequence_admission.py \
  tests/unit/test_collective_benchmark_helpers.py \
  tests/unit/test_vllm_forward_collectives.py \
  tests/unit/test_measured_cc_backend.py \
  tests/unit/test_native_decode_critical_path.py \
  -q -p no:cacheprovider --basetemp="$S/pytest-final-04"
```

Expected all required new and existing checks to pass; observed **398 passed in 42.00 seconds**. The four existing suites also passed separately earlier: **280 passed in 4.09 seconds**. No unresolved test failures remain.

Candidate integration tests loaded both tables through `MeasuredCCBackend` and verified 21 distinct replacement points per geometry, 42 total. Each synthetic candidate dropped 72 existing rows, including nine `graph_idle_b8` rows, and appended 63 baseline pass rows. TP and eager DP curves remained unchanged; the complete analyzer integration also exercised the unchanged unequal-row curve check. The complete synthetic job-file test reduces replay counts for test cost; separate gate tests retain the production coverage requirements.

**PASS — CUDA-free listing.** Re-executed on final source:

```bash
env PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 "$PY" -B \
  -m frontier.profiling.collectives.vllm_collective_benchmark \
  --config "$S/benchmark_dp4.json" --list-cases

env PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 "$PY" -B \
  -m frontier.profiling.collectives.vllm_collective_benchmark \
  --config "$S/benchmark_dp2.json" --list-cases
```

Both exited 0. Each listed 70 control cases, seven baseline widths and four sensitivity cases. Every sequence had 450 positions: 273 TP reductions, 85 FP8 dispatches, three BF16 dispatches, 88 combines and one logits gather. Baseline programmed gaps totaled **19,979.47 µs**. Logs are `list_final_dp4.log` and `list_final_dp2.log` in scratch.

**PASS — required four-call rejection.** Executed the same listing command with `--config "$S/benchmark_dp4_four_calls.json"`. Expected failure before CUDA initialization; observed exit 1 and `ValueError: decode_sequence requires all ten native_call_names`. Log: `list_final_dp4_four_calls.log`.

**PASS — native counterpart.** Executed with the required virtual-memory limit and finite timeout:

```bash
ulimit -v 31457280
timeout 900 env PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B -m tests.integration.step5_pd.decode_sequence_admission native \
  /data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01/load_t0{36,48}_dp{0,1,2,3}.json.gz \
  --model-config data/config/models/stepfun-ai__Step-5-Preview.json \
  --dp-size 4 --tp-size 8 --max-clock-offset-us 6000 \
  --output "$S/native_counterpart_final.json" \
  > "$S/native_counterpart_final.log" 2>&1
```

Observed exit 0. The final JSON was inspected and matches the earlier successful counterpart JSON exactly. Mean durations below are microseconds per call: first averaged over the call's layers, then TP groups per replay, then matched replay groups.

| Window | Rule | Duration | FP8 dispatch | BF16 dispatch | Combine |
| --- | --- | --- | ---: | ---: | ---: |
| t036 | P1 | Raw | 219.880202 | 146.044880 | 177.974823 |
| t036 | P1 | Clipped | 219.880200 | 146.044881 | 176.309806 |
| t036 | Native | Raw | 219.852363 | 146.050611 | 177.964859 |
| t036 | Native | Clipped | 219.852361 | 146.050614 | 176.315282 |
| t048 | P1 | Raw | 233.074128 | 155.836993 | 190.772076 |
| t048 | P1 | Clipped | 233.074126 | 155.836997 | 189.105627 |
| t048 | Native | Raw | 233.052198 | 155.863312 | 190.806528 |
| t048 | Native | Clipped | 233.052197 | 155.863315 | 189.151585 |

`t036` contained 27 matched decode groups and rejected two mixed-prefill groups. P1/native layer selection disagreement was 2.230640%; maximum native phase closure error was 0.006871 µs. `t048` contained 23 matched decode groups and rejected six mixed-prefill groups. Disagreement was 1.692194%; maximum closure error was 0.005789 µs. Neither window had unmatched rank steps. Native clipped combine exactly matched the unchanged native phase analyzer's aggregate combine result. The JSON also retains per-call medians.

These native prices include host skew and expert imbalance and are diagnostic. They were not used to build candidates.

**PASS — scope and size checks.** SHA-256 comparison against the initial file snapshot found only the eight listed changes, zero removals and unchanged protected files. The refreshed evidence is `changed_files.json` in scratch. All changed Python modules are below 2,000 lines.

**NOT_RUN — hardware and measured admission.** Actual external-event behavior, captured collective execution, profiler clock behavior, numerical results and A1–A7 on GPU measurements were not executed. CPU mocks and pure-function tests establish implementation contracts, not target-image GPU correctness. No actual measurement candidate or frozen-source G/E simulation was produced.

**4. Remaining work and decisions for Claude.**

No design requirement was established as unimplementable in this code base. The remaining prerequisites concern the separately owned GPU stage:

- Review and commit the implementation, then stage the new profiling modules, approved template and CPU analyzer dependencies from the reviewed source.
- Obtain Item 5 communicator-policy references and immutable image identities for both geometries, plus measured-job platform image receipts. These are required A4 evidence.
- Run stage listing/dry-run checks and the pinned-image GPU preflight, then the DP4 and DP2 measurement jobs under the agreed orchestration. Preflight deliberately stops unsupported or invalid event timing without a fallback.
- Run the admission analyzer into a fresh output directory. Failed gates produce no new candidate; a fresh directory prevents stale outputs from an earlier successful analysis being mistaken for the current result.
- Only after admission, review non-monotone points and run the frozen-source G/E checks with the candidate CSV paths. Commits, task records and final acceptance remain with Claude.

The implementation retains the design's limitations: one DP4/b16 gap template across widths and DP2, sleeps without native compute resource traffic, equal expert work, aligned starts, TP fusion differences and an approximate critical-rank rule. A7 does not establish portability across every possible native gap pattern. Scenario labels do not restrict backend consumption: matching uniform graph DP lookups, including dummy/PIECEWISE shapes, receive admitted prices.

**5. Review handoff.**

Inspect sequence mapping and capture boundaries, event offsets relative to outer events, the ordering that places profiling after timing, raw versus clipped attribution, A2/A5 pooled replay medians, A4 receipt equality and candidate replacement keys. Pay particular attention to the F001 rejection test and graph-idle row removal.

Rerun the six-suite test command and both listing examples after any source change. The native artifact is [native_counterpart_final.json](/data/ycfeng/tmp/codex-implement/4144c53c-d20c-479a-83a9-30deba3144e2/native_counterpart_final.json); rerun its bounded command if rule or native matching code changes. GPU validation and actual A1–A7 admission are the next acceptance evidence. Claude has not yet accepted these changes.
