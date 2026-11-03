# Review: decisions and modeling on `feat/step5-preview` against the uniform-collective principle

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-03 | Section A: each group payload is now its own sample (commit `e7544abe`), replacing the largest-rows-only pooling. |
| 2026-11-03 | Created: principle statement, inspected artifacts, per-item findings, one fixed violation (collective pricing, option 4), flagged items and the DP finish check case. |

## Scope

- Component: Frontier modeling on `feat/step5-preview` (worktree `/data/ycfeng/Frontier/.worktrees/step5-preview`, HEAD `f1b67cc3` plus the uncommitted option-4 changes).
- Reviewer: Claude (lead agent), 2026-11-03. Read-only source review; no GPU run.
- Principle under review (YC, decision recorded in `requirements.md`, follow-up 3 Q&A 2):
  1. A collective with the same payload costs the same on every participating rank. Frontier does not give a rank, rail, node or engine its own collective time.
  2. Gaps caused by hardware or cluster instability, or found only through measurement and root-cause analysis (entry skew, slowest of N equal ranks, rare stalls, exit skew), are not modeled. They stay in the error budget as recorded residuals.
  3. The main simulation workflow must extend to other scales, models and settings without depending on such error sources.

Test applied to each item: does the term follow from the configuration and the payload through a mechanism in the engine's code, so that it carries over to another scale or cluster? Or does it encode a pattern of one measured cluster?

## Inspected artifacts

- `frontier/cc_backend/backends/measured_cc_backend.py` (curve loading, `concurrent_dp_rails` filter, DP and non-DP keys).
- `frontier/profiling/collectives/vllm_collective_benchmark.py` (`critical_path`, `last_entry`, `summarize`).
- `frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py:62-64, 157-185, 602-690` (DP dummy forwards and DP finish check).
- `frontier/scheduler/replica_scheduler/vllm_v1_dp_dispatch.py`, `frontier/execution_time_predictor/dp_dummy_step_host_time.py`, `tests/integration/step5_pd/dp_dummy_step_host_time.py` (commit `d5b11f63`).
- `frontier/execution_time_predictor/sklearn_execution_time_predictor.py:7060-7072` and `frontier/profiling/cpu_overhead/vllm_cpu_probe.py` (engine-idle CPU-overhead rows, commits `f1091cdb`, `9c104bc2`).
- `frontier/execution_time_predictor/kernel_gap.py`, `evidence/d31_h200_step5_kernel_gap_proxy.csv`.
- `frontier/execution_time_predictor/base_execution_time_predictor.py:150-159` (KV side-storage reset host time, commit `242028ef`), the NIXL READ profile path.
- `frontier/scheduler/utils/expert_parallel.py:255-285` (EP wave barriers), commits `1fbc99c5`, `4a93f30d` (measured EP rank of the last routed expert).
- `tests/integration/step5_pd/decode_sequence_admission.py` (P1, not admitted).
- G/E inputs: `evidence/d31_12_routing_estimate_20261102/ge08/run_ge08.sh`, `/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_h200_{32,64}_host{,_wave}.json`.
- A search of `frontier/scheduler`, `frontier/execution_time_predictor`, `frontier/events`, `frontier/entities` for injected noise (`jitter`, `gauss`, `random.normal`, `lognormal`, `noise`): no match.

## Findings

### A. Violation found and fixed in this change (option 4)

| Item | Before | Why it conflicts | Remediation |
| --- | --- | --- | --- |
| Measured collective price | `median_us`: per repeat, the longest participating rank (first entry to last exit), median over repeats. TP all-reduce pooled graph and eager calls. | The longest rank includes the measured ranks' entry skew and the slowest-of-N tail, a property of the benchmark cluster, and applies it to every call. | Price from `last_entry_median_us`: per repeat and group, the duration of the rank that entered last, pooled over the groups of one payload; each group payload is its own sample, because a TP group lies inside one DP rank and holds equal rows (commit `e7544abe`, after ge09 found the missing one-token eager point). `median_us` stays as a diagnostic. TP all-reduce curves are keyed by graph mode, an execution setting, not a rank property. |

### B. Consistent with the principle (no action)

| Item | Where | Reason |
| --- | --- | --- |
| EP wave barriers | `expert_parallel.py:263-280` | The dispatch and combine wait for the latest lane, but lanes differ only by their own scheduled tokens and routed load. Equal payloads arrive together; no per-rank delay exists. |
| Routed maximum and measured EP rank | `1fbc99c5`, `4a93f30d` | The partly filled EP rank under balanced routing follows from the token count and the expert placement, so it moves with the payload. |
| DP rows with unequal payloads | `measured_cc_backend.py` (`unequal` key, `_unequal_rows_bytes`) | The key is the payload shape, not the rank identity. |
| `concurrent_dp_rails` filter | `measured_cc_backend.py:163-175` | Keeps only rows where every DP rail runs at once, as in serving. Bandwidth sharing follows from the topology. |
| Collective timing start alignment | `a69fd960` | Removed CPU barrier exit skew from the device start; the measurement already followed the principle. |
| Kernel gap | `kernel_gap.py`, `d31_h200_step5_kernel_gap_proxy.csv` | One mean gap per kernel and execution mode, priced by kernel count. The proxy model (Qwen3-235B) is a fidelity limit of the input, not a rank term. |
| KV side-storage reset host time, NIXL READ cost | `base_execution_time_predictor.py:150-154`, NIXL profile | Priced from the batch's resetting requests and the transferred blocks. |
| DP dummy forwards and DP finish check | `vllm_v1_engine_replica_scheduler.py:157-185, 661-685` | Deterministic engine protocol (`run_busy_loop`, `_has_global_unfinished_reqs`); see section D. |
| `non_kv_cache_overhead_bytes` | memory planner | A memory term set per model and configuration; no timing gap. |
| CPU probe exclusion beside another engine's prefill | `vllm_cpu_probe.py` | The probe drops forwards whose time includes waiting for another engine's prompt, because Frontier prices that wait from the simulated lanes. This avoids counting a payload-driven wait twice. |

### C. Recorded residuals, intentionally not modeled (no action)

Dispatch-side decomposition (G, DP4; ms per step, two traces): rare events 1.85 / 1.82; slowest of 8 equal rails 1.25 / 2.21; layer-0 engine arrival 0.62 / 0.66; layer-0 pause 0.33 / 0.35; TP exit skew 0.22. Option 2 (DP stagger term) is withdrawn. These remain `declared_abstraction` items in the error budget.

### D. Flagged items (follow-up candidates; no change made)

1. **P1 decode-sequence candidate prices the critical rank.** `decode_sequence_admission.py:109` copies `median_us` into `last_entry_median_us`, and its gate A6 compares with the native critical-rank rule. P1 is closed and not admitted, so nothing uses it. If P1 is ever revived, its sequence price must exclude entry skew, as option 4 does for single calls.
2. **DP dummy-step host cadence (`d5b11f63`) is one measured number per topology.** The mechanism is real engine code: a CPU all-reduce plus input preparation on every forward. But the profile holds one mean (H200 DP4: 6.01 ms; p50 5.43 ms) that is valid only for the exact model, device, graph mode and TP/DP/EP/PP, and the loader rejects every other topology. It is opt-in (`*_host_wave.json`); ge08 and the option-4 reruns do not use it. Do not extend it to new scales. A general replacement would derive the cadence from host cost per forward and the CPU all-reduce cost.
3. **Engine-idle CPU-overhead rows (`f1091cdb`).** CPU cost is bucketed by the engine's idle time before the step, with bucket edges such as 0/100/500 ms. The underlying effect, launch time exposed when the device queue is empty, is structural. The bucket values also absorb host wake-up behavior of the measured machine. Step-5 runs set `skip_cpu_overhead_modeling=true`, so the rows are inactive here. Treat them as machine-specific when reused.
4. **The DP finish-check interval is keyed by attention family.** `VLLM_NATIVE_DP_FINISH_SYNC = {STEP5: (16, True)}` with a default of `(32, False)`. The interval is a vLLM build setting (`ParallelConfig.dp_sync_interval`, default 16 in the pinned build), not a model property. It is not a principle violation, but the classification key is wrong. Moving it to the engine-build configuration is a separate change that needs approval.

### E. DP finish check: what it does and why Frontier models it

Native code (`vllm/v1/engine/core.py`, `DPEngineCoreProc.run_busy_loop` and `_has_global_unfinished_reqs`, pinned build):

- Each loop iteration either runs a real step or, if the engine scheduled nothing while the DP wave is running, `execute_dummy_batch()`.
- After iteration 1 of a wave and every 16th iteration, all engines all-reduce a "has unfinished requests" flag. The wave ends only when every flag is false. Then every engine stops dummy steps and waits for input.

Case (DP2, EP spans both engines): engine A has one request with 3 output tokens left; engine B has no request.

| Iteration | Engine A | Engine B | Finish check |
| --- | --- | --- | --- |
| 1 | real decode, token 1 | dummy forward | A=1, B=0: continue |
| 2 | token 2 | dummy | none |
| 3 | token 3; request done | dummy | none |
| 4-15 | dummy | dummy | none |
| 16 | dummy | dummy | A=0, B=0: wave ends, both pause |

- Each MoE layer of A's step runs an all-to-all over all EP ranks, including B's GPUs. If B stopped after iteration 1 because B itself is idle, A's iteration 2 would wait in that collective for B forever. B cannot see A's queue, so it learns that A has finished only from the all-reduce.
- Necessity for Frontier: the dummy forward is required. Without it, an EP cohort that needs every lane never forms (the simulator would deadlock) or would be priced with fewer participants than native. Some global stop rule is also required; otherwise dummy forwards never end, or end too early. The exact cadence (iteration 1, then every 16) is protocol detail. In the G/E workload (QPS 1, about 50 decoding requests in flight), the DECODE wave does not end inside the formal window, so there the cadence adds only a short host wait every 16 iterations. The PREFILL engines are idle between prompts, so their waves end between requests. There the cadence sets up to 15 trailing dummy forwards (about 6 ms each at H200 DP4) after each prompt. A prompt that arrives during that window joins the running wave and waits at most for the dummy forward in flight. A prompt that arrives later starts a new wave, whose first iteration includes a finish check.
- The mechanism is engine code, not a measured gap, so it satisfies the principle.

## Verification limits

- The review covers modeling terms reachable from Step-5 G/E runs and the related opt-in paths listed above. It did not audit every legacy backend (collective-sim, aiconfigurator) or PD-AF transfer models.
- Numbers in sections C and D come from existing evidence files. No new measurement was taken.
