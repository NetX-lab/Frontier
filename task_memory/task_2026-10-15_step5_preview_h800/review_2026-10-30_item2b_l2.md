# D31 Item 2b L2 implementation review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Complete one Codex implementation review of the specified L2 working-tree diff against 3f34d6c0; record Standards, Spec, invocation-order evidence, and verification limits. |

## Conclusion and scope

**This static implementation review found no identifiable L2 diff defects requiring correction. Standards: 0 findings; Spec: 0 findings.** This conclusion does not establish acceptance of runtime checks, GPU profiling, or new profiling rows.

Reviewer: Codex; Standards and Spec were checked in the same review, without additional agents. The completed L2 design and the 2026-10-29 design review were treated as settled requirements; the design was not reopened. The current plan's 2026-10-30 Item 2b status permits E/L2 to proceed alongside the original G run. The older design document's requirement to wait for G/E was not reinstated as a blocker for this review.

Worktree: `/data/ycfeng/Frontier/.worktrees/step5-preview`. The baseline and HEAD at inspection were both `3f34d6c01b573046b4f5c6ee9a40480faba96f21`; this review examined uncommitted working-tree changes. Line references below identify the working-tree version read during this review.

The review scope was limited to:

- `frontier/profiling/common/l2_cache.py`, a new, untracked file.
- `frontier/profiling/linear_op/linear_op_impl.py`.
- `frontier/profiling/linear_op/linear_op_wrapper.py`.
- `frontier/profiling/moe/moe_wrapper.py`.
- `frontier/profiling/moe/moe_vllm_kernel.py`.

## Sources and inspection method

Task-document paths are relative to `task_memory/task_2026-10-15_step5_preview_h800/`:

| Source | Requirements or evidence used |
| --- | --- |
| User-provided workspace instructions; root `AGENTS.md`, especially Profiling Contract Authority, Development Gates, and Contributing | Preserve existing boundaries, reuse mechanisms, avoid hard-coded logic and unrelated changes, and follow module-size and naming requirements. The current request overrides the usual testing, recordkeeping, and commit workflow and permits writing only this report. |
| `requirements.md:105–189`, continuation and D31 | The agreed execution route; D31.5 within-run CV ≤5%; D31.7 one ordinary review; D31.10 operator-profiling provenance constraints. D31 was reread before closing. |
| `plan.md:296–388`, active Item 2b | L2 eviction inside internal repeats, actual MoE observations, and repeated physical-cell traces; E is verified, the original G run continues, and L2 source/CPU work is the current step. |
| `design_2026-10-29_item2b.md:418–469` | One reusable byte buffer twice the device's actual L2 size; untimed eviction on the same stream; tracer-prime, hot-prefix, and measurement-boundary ordering; early return; actual samples and counts. |
| `review_2026-10-29_item2b.md:119–163`, L2 | Preserve GPTModel's internal repeat owner, outer embedding/residual setup, and MTP invocation counts; cover each collector; repeat physical-cell traces; do not fabricate a kernel count for the generic event collector. |
| `progress.md`, Item 2b E source correction verified (2026-10-30) | Used only for this review's scope checkpoint: E is recorded as complete, the lead is advancing L2 verification, and the original G must not restart. Its test results were not treated as L2 verification results. |

The following dependencies were traced read-only to establish the actual boundaries of the reviewed diff; no additional feature review was conducted on these files:

- `frontier/profiling/utils/record_function_tracer.py:28–47,95–174`: entry primes and synchronizes first; statistics find correlated kernels only from launches within `vidur_*` annotations and summarize duration and count per observation.
- `frontier/profiling/common/cuda_timer.py:1–15`, `device_timer.py:65–105`, and `timer_stats_store.py:13–55`: the start event is recorded or the annotation entered only at timer entry; warmup statistics are cleared, and actual sample counts are retained.
- `frontier/profiling/moe/moe_impl.py:185–229,337–351,434–468,587–628`: gating, shuffle, and loop-GEMM timers are inside their respective callables.
- Worker device-selection and wrapper-construction references in linear/MoE `main.py`: these establish calls within the worker's device context; no entry point was executed.

Principal read-only commands:

```bash
git rev-parse HEAD 3f34d6c0
git diff --no-ext-diff 3f34d6c0 -- \
  frontier/profiling/linear_op/linear_op_impl.py \
  frontier/profiling/linear_op/linear_op_wrapper.py \
  frontier/profiling/moe/moe_wrapper.py \
  frontier/profiling/moe/moe_vllm_kernel.py
nl -ba frontier/profiling/common/l2_cache.py
git log 3f34d6c0..HEAD --oneline -- \
  frontier/profiling/common/l2_cache.py \
  frontier/profiling/linear_op/linear_op_impl.py \
  frontier/profiling/linear_op/linear_op_wrapper.py \
  frontier/profiling/moe/moe_wrapper.py \
  frontier/profiling/moe/moe_vllm_kernel.py
```

Ordinary `git diff` excludes untracked files, so `l2_cache.py` was read separately in full. The commit interval was empty, while the working-tree diff was nonempty. HEAD, the four-file diff, and the new file were reread at closing; the reviewed implementation was unchanged. Other operations were path-scoped `rg`, `sed`, `nl`, `cat`, `wc`, and `git status` reads.

## Standards findings

**No actionable finding.** The new 18-line `profiling/common/l2_cache.py` centralizes buffer ownership, and the linear wrapper, MoE wrapper, and standalone collectors use the same implementation. Invocation remains in the existing producer loops. The general timer/tracer is unchanged, and the diff introduces no simulator-pricing, schema, or registry changes.

`2 * size` follows the approved requirement to use twice the actual L2 capacity; no H200 capacity is hard-coded. A nonpositive L2 size raises an explicit error rather than using an estimated-capacity fallback. All five reviewed files are below 2,000 lines. No newly duplicated abstraction or other code smell warranted a correction. Keeping a short call at each actual observation boundary matches this design.

## Spec findings and invocation-order evidence

**No actionable finding.** The following conclusions come from static control-flow inspection, not execution results.

| Requirement / actual path | Source evidence and conclusion |
| --- | --- |
| Reuse one buffer per worker device, sized to twice actual L2 | `l2_cache.py:8–18`: `lru_cache` retains the tensor by the index returned by `current_device()`. It reads that device's `L2_cache_size`, allocates `2 * size` elements of `uint8`, and returns the tensor's `sum` method. Repeated retrieval by wrappers and kernel collectors reuses the same tensor; allocation is outside observation loops and operator scopes. |
| Evict before every internal linear repeat | `linear_op_wrapper.py:80–94` passes the worker-owned callable to GPTModel; `linear_op_impl.py:1175–1178` invokes it before the embedding/block work in each repeat. RECORD_FUNCTION still uses 20 repeats within one model call; the event path still uses 20 outer model calls with one internal repeat each. There is no additional wrapper eviction. |
| Preserve linear warmup, setup, and MTP cardinality | Wrapper `:210–254` clears warmup statistics before entering the tracer or active loop. The outer embedding/residual setup at impl `:1162–1174` and once-per-forward MTP work at `:1198–1216` remain in place. Not every operator's sample count can be described as 20: the existing additional embedding observation is preserved. |
| Exclude eviction/prime from `vidur_*` duration and kernel count | Eviction does not call a timer and is not enclosed in a new annotation. Tracer entry completes priming before the call site evicts, then enters the specific operator's timer. The tracer attributes duration and count through CPU launch correlations inside the annotation, so source-level scope attribution excludes the preceding eviction/prime kernels. The event timer's start record also follows eviction. |
| Ordinary gating, local shuffle, and non-native loop GEMM | `moe_wrapper.py:519–546,608–655,831–858`: traced branches follow warmup → clear → tracer entry/prime → eviction → callable. Event branches evict in each active iteration before invoking the callable that contains the timer. All three direct entry points are covered. |
| Hot prefix must follow eviction | `moe_wrapper.py:293–320,528–529,542–543,991–995`: eviction precedes the entire `_run_gating_with_runtime_context` call, which executes the optional hot prefix before gating. No eviction was inserted between the prefix and router. The source-local physical-cell path retains the same order. |
| Initialize before the position early return | `moe_wrapper.py:230–235`: `_evict_l2` is set before the position constructor's early return. Subsequent physical-cell measurement can use the callable. |
| Repeat physical-cell observations and pair duration/count | `moe_wrapper.py:322–360`: statistics are cleared after two warmups. CUDA_EVENT performs 20 eviction + run observations, then switches to RECORD_FUNCTION for a separate set of 20 eviction + run observations. RECORD_FUNCTION directly performs 20 traced runs. The result retains the original duration statistics and pairs them with the kernel count from the same named traced scope; finally restores the method and clears statistics. One measurement is not copied into 20 samples, and counts from 20 calls are not summed into a purported single-call count. |
| Standalone native/fused collectors | `moe_vllm_kernel.py:645–699`: each event observation evicts before its start event; each traced observation evicts after tracer entry and before opening `vidur_{operation_name}`. Both the functional/native/MXFP4 branch at `:955–975` and the older low-level branch at `:1073–1088` enter these collectors after their own warmup, covering the actual measurement loops outside the wrapper. |
| Preserve measurement boundaries and existing inputs | The reviewed diff adds no stream switch; eviction and the invocation are submitted through the existing current-stream path. Duration/count classification, existing profile artifacts, and simulator input selection are unchanged. |

## Limits

- No tests, Python imports/probes, simulations, GPU profiling, job operations, or inspection/control of running processes were performed. No additional agents were started, and nothing was staged or committed. The lead's tests in progress were not inspected or claimed to pass. Actual H200 device properties, buffer allocation/reuse, GPU stream order, trace correlation, kernel names, positive durations/counts, and CV ≤5% remain for the lead's implementation verification and subsequent real profiling.
- The ordinary `profile_gating`, `profile_shuffling`, and `_profile_with_loop` RECORD_FUNCTION branches retain their existing single callable invocation. This design explicitly requires increased repetition for the physical-cell tracer pass, which is implemented. The existing ordinary single-sample paths' `std=0` cannot independently establish D31.5 stability; this report admits no new row on that basis.
- The generic `_collect_cuda_event_stats` at `moe_vllm_kernel.py:662–670` still removes sample `count` from the returned summary, as before, and does not measure `kernel_count`. This diff fabricates neither value. The event collector's result must not be described as having a paired measured kernel count; the physical-cell path obtains its count from a separate traced pass.
- The same-device cache and same-stream conclusions are limited to the inspected producers' calling patterns. No multi-device, other-accelerator, or additional concurrency scenarios were executed. New-table admission, A3/D coverage, and new G/E accuracy conclusions are outside this review.
- Only this report was written. Other-session `position_routing/`, `.pi/`, `.cortexkit/`, and `attention_census` files were untouched. The original G run described by the user was left unchanged; it was not queried, stopped, or restarted.

## Check-progress self-check for this review

The checkpoint window covers only this review. Reading the specified documents and five-file diff, checking Standards/Spec, and delivering the report are complete. The lead's tests, real profiling, and the original G result continue under the current plan and are not counted as completed by this review.

No execution drift was found under D1–D7: there was no expansion of test tooling, repeated patching, side work, out-of-scope implementation, or reopened design. The review ran alongside the lead's verification. Within this L2 review, S1–S6 revealed no requirement or dependency needing correction. The active plan's later status governs; no full-task or historical-ticket audit was performed. Branch A applies, with no task-document changes required.

The next step for the lead is to finish the L2 implementation verification already in progress, retain actual sample/count and trace-order evidence, and then handle new H200 rows under the agreed plan. The original G continues through its existing run.
