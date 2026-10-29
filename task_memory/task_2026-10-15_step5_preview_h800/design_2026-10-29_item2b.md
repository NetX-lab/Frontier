# D31 Item 2b: operator corrections after the PREFILL family fix

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Apply Codex review: E selection/count conditions, internal linear eviction, repeated physical samples, and the explicit A3/D coverage blocker. |
| 2026-10-29 | Verify 680 retained scope rows and identify the hidden linear profiler repeat loop before implementation. |
| 2026-10-29 | Prepare the ordered A3/B/E/D/C/L2 design from retained evidence while clean Item 4 G/E runs execute. |

## Status and scope

Preparation review is complete in `review_2026-10-29_item2b.md`. E is ready
under the selection/count conditions below, and L2 is ready with the existing
internal repeat owner. A3/D remains a separate design follow-up; it does not
block E/L2 after Item 4's verdict. No implementation or new profile is accepted
by this document. Source baseline is `c6526b39`; clean G/E `w02_wave` is
running from that immutable checkout. Its cadence decision precedes Item 2b
implementation and new profiling. This document does not accept a new price,
change D31.10, or reopen the completed Item 5 collective/queue campaign.

D31's existing measured operators and communication inputs remain the only
prediction inputs. The target is the source/count/scope errors in plan Item 2b,
not fitting an end-to-end residual. User authority is requirements.md D31.7,
D31.9's expert-load revisit condition and the 2026-10-29 continuation request.
One ordinary Codex design review precedes changes; each verified code step is
committed separately. The six deferred topics remain deferred.

## Evidence that sets the order

Read `review_2026-10-29_item5_kernel_counts.md` and the final Item 5 collective
and queue reports before using the older decode-slope report. The older
approximately 1,400-kernel premise and 41 ms combined prediction are withdrawn.

| Item | Current evidence | Design disposition |
| --- | --- | --- |
| E, duplicate shuffle | Complete native experts already include alignment/scatter. The retained DP4 sample adds 0.743193463 ms and 352 gap counts a second time. | Remove duration and count together, conditional on the selected measured expert implementation. |
| A3, expert assignment | Hamilton remainder in `balanced` fills low expert IDs; native assignment uses each request's position. Current source-based count implementation already exists. | Reuse immutable source intervals; do not invent a second count formula or spread heuristic. |
| D, routing/padding | Native position calculation has ten operations and padding adds four; the current top-k measurement is one fused kernel. | Measure the existing native router including its padding masks on the source lane. Never add 13 times a gap constant. |
| B, collective statistic | Max-group/min-rank summaries are diagnostic. Stage04 and queue01 do not establish a new admissible DP price. | Keep the current accepted curves and statistic. No new B price in this change. |
| C, kernel count | 2,654 explicit counts plus event-inclusive attention; only two small stage-owner omissions are separately established. | No total-count multiplier. Routing and shuffle counts follow their changed measured scopes. The two stage counts may be fixed in their existing owner after E. |
| L2 state | Attention flushes twice device L2 before a traced call. Linear and MoE producers repeatedly read the same weights without equivalent eviction. | Add untimed eviction to the actual linear/MoE measurement paths; new measured rows replace no old artifact in place. |

The DP4 native phase means (9–10 requests) remain 57.432239 ms versus a
50.666944 ms representative Frontier body. Native DP dispatch/combine include
peer waiting; their 6.92 ms difference is not a transferable communication price.
E removes a known positive error and can make G's negative TPOT error larger.
That outcome must be reported; retaining duplicate work to improve the total
would conceal the mechanism error.

## E: measured expert scope owns shuffling

Inspected modules:

- `frontier/profiling/moe/moe_vllm_kernel.py`: the native branch calls
  `NativeRoutedExperts.apply`, and emits `moe_native_backend` and
  `moe_native_experts_class` through `KERNEL_IDENTITY_COLUMNS`.
- `frontier/profiling/moe/moe_impl.py`: `MoETokenShuffler` separately times
  `moe_align_block_size`.
- `frontier/execution_time_predictor/step5.py:step5_operator_training_rows`:
  the generic measured Step model currently retains precision/source identity,
  but not those native-expert scope columns.
- `sklearn_moe_execution_time_predictor.py:_predict_moe_layer_time` predicts
  grouped GEMM and then calls `_get_moe_shuffling_time`; other ordinary MoE
  prediction paths call the same shuffle method in `moe_operator_times.py`.
- The existing source-bound position path already excludes shuffle through
  `get_moe_profiling_operators(context)` and must not subtract it again.

Retained metadata inspection (not a new measurement) checked 680 rows across
`merged04/moe.csv` and `moe_kernel_only.csv`. Each file has 170 FP8
`DEEPGEMM` / `TritonOrDeepGemmExperts` rows and 170 BF16 `TRITON` /
`TritonExperts` rows; none lacks the native backend/class fields. Neither file
contains `native_context`, `routing_input` or `native_facts`. Evidence is
`evidence/d31_item2b_design_20261029/profile_scope_inventory.json`; these facts
support E metadata propagation but do not make these rows source-bound A3/D
measurements.

Use the selected grouped-GEMM model's measured identity to decide inclusion.
Carry both existing native implementation columns into that model identity when
present. Reject a selected training group that mixes incompatible scopes, has
only one declared field, or is partially missing either field; use
existing model/cache identities rather than rescanning CSVs on every layer.
Do not infer inclusiveness merely from Step's name, the dtype, the presence of a
shuffle CSV column, or a class selected from the opposite role/family.

Place the conditional omission at `_get_moe_shuffling_time`, before reading its prediction
cache or recording a count, using the active measured Step layer's grouped model.
Keep existing public argument validation even when shuffle is omitted.
Resolve that model through the existing selector; do not require a prior grouped
prediction, because some current callers query shuffle before grouped GEMM.
The known measured classes are `TritonOrDeepGemmExperts` and `TritonExperts`;
confirm their inclusive producer branch and represent the scope in one existing
metadata/classification owner. Legacy rows without this producer identity retain
their current separate-shuffle semantics. Two currently unbound helper callers
also retain legacy behavior; the reviewed production callers establish the
active measured-layer context. No new binding refactor is justified for the
unbound helpers, whose observed callers are tests. A new unknown native implementation
requires classification, not a silent assumed scope. Do not add a runtime flag.

Verification must exercise the public prediction result, both FP8/BF16 and
PREFILL/DECODE captured families, and an eager control. Distinct fixture values
must prove that the active model determines the result. The inclusive case must
neither query nor record shuffle; duration and gap contributions both disappear.
The noninclusive case preserves both. Existing source-based position and default
synthetic cases retain results. Inspect an actual short DES component sum before
fresh full G/E; no inference from a zero-returning unit stub alone.

Expected core write scope: `step5.py` for measured identity and
`moe_operator_times.py` for omission; change the caller only if the inspected
count lifecycle requires it. The source already has the necessary metadata and
count collection. This earns its place by eliminating charged work absent from
the native execution, without a new predictor model or configuration surface.

## A3 and D: one source model, separately measured scopes

Current limitations are broader than `validate_position_routing_scope`:

1. `moe_routing_policy.py` already constructs `WaveRoutingSource` from actual
   request-owner batches and computes position residues, excluding masked rows.
   Physical widths remain separate from live assignments.
2. `_materialize_layer_ep_workload` already passes this source to canonical
   expert ownership and includes it in the workload cache key.
3. `_step5_position_queries` currently matches exact source frames, including
   request context positions, to `_frontier_moe_physical_rows`. It also requires
   a matching collective plan with an exact compute context.
4. `_predict_step5_ffn_operator` requires an exact paired feature key for every
   source-based query. `_build_grouped_gemm_features` requires the native point
   context when `lane.routing_source` is present. General arbitrary-position
   inference does not result from merely widening the geometry check.
5. `MeasuredCCBackend` consumes TP/DP scalar curves through the existing domain
   mapping. It does not implement the old `collective_profile_bytes`/exact-plan
   path. The D31 run uses this measured backend, not the qualified D29 plan file.

The intended implementation is to use source counts with operator curves and
the existing D31 communication prediction, while retaining the separately
supported D29 exact-physical path. Table measurement scope must select the
appropriate prediction path explicitly; an unavailable exact point must never
silently fall back to another model. Prefer the existing model identity and
backend interface over a new user flag or policy label. Count policy stays
`position_cyclic`; `balanced` behavior remains unchanged for other callers.

Codex identified the reuse point at the operator/communication selection in
`_predict_step5_position_execution`: share its local norms/shared/merge,
attention and stage assembly while retaining the existing exact branch. The
remaining design decision is one explicit coverage contract that distinguishes
operator curves from exact physical measurements across model registration,
constructor backend binding, feature construction and operator queries. There
is no current discriminator joining those owners. Backend type alone, a missing
exact point or `context=None` must not select a different estimator.

The current load schema also lacks gathered physical `num_tokens`, so identical
local assignments can hide different launched widths. A new source-count curve
must retain that width and validate joint shape/load coverage. Existing native
schemas need actual Triton padding or DeepGEMM capacity receipts and cannot be
filled with inferred neighboring-point facts. `_profile_position_cell` measures
`apply_prepared` after source preparation; merged04 measures full `apply`.
Prepared and complete scopes must not be mixed or charge preparation twice.
This is the focused A3/D follow-up; no new coverage schema has been approved or
implemented. The required result is concrete:

- Runtime expert assignments come solely from `WaveRoutingSource` intervals and
  the existing position-count policy. Expand only Step P/D, PP1, MoE-TP1,
  EP=TP×DP, MTP-off geometries supported by the selected profiles/backend.
- Grouped-GEMM features use actual global/local counts and the already supported
  load-imbalance or native padding schema for the selected implementation. No
  one-size Triton padding formula may be applied to DeepGEMM. Existing merged04
  rows have load features but lack position native-context rows; they are not
  relabeled as new measurements.
- Query the router on each source lane's physical/live rows. The shared expert,
  norms and merge use source-local physical width; gathered experts use gathered
  physical width and actual local assignments. These counts must not be mixed.
- Empty expert lanes and all-dummy forwards retain physical native launch work
  when measured; zero live assignments do not justify the generic zero-time
  shortcut. Profile reachable empty shapes explicitly.
- Run communication through existing measured DP rows for the unchanged
  native activation/weights/IDs/scales payload and graph mode. Preserve all
  collective waits and scheduler ownership. Do not synthesize an exact native
  context or collective receipt from a representative point.
- Price arbitrary in-range positions via actual load/shape features. Coverage
  failures identify the missing feature shape before a formal E2E run. Do not
  key a latency table on a full step or use a nearest source-frame substitute.

The existing `_profile_position_cell` executes the native router under
`set_forward_context(..., is_padding=mask)` and `set_routing_positions`, so it
already includes the two out-of-place padding masks. Reuse that producer and
its routing source input. The focused H200 plan must cover source-local and
gathered scopes, each real routed layer group, FP8/BF16, active and empty ranks,
DP2/DP4 and all physical capture widths reached by the fixed workload. Derive
shapes from existing source descriptors/plans, not from a guessed request-count
cutoff. Native sample rows and feature coverage must be verified before switching
the E2E runner/comment from `balanced` to `position_cyclic`.

This A3/D slice is a design candidate, not permission to remove the existing
physical-source checks wholesale. A large interface or schema expansion would
need the user approval required by AGENTS.md after a concrete reviewed proposal.

## L2: eviction before an observation, outside the observation

Use the device's actual `L2_cache_size` and the existing attention approach:
one reusable byte buffer of twice that size, an untimed read immediately before
the measured invocation, on the same stream. Allocate once per profiler worker,
never inside an operator scope. The eviction kernel and profiler-prime kernels
must contribute neither duration nor kernel count to any `vidur_*` operator.

Cover the actual call graph, not only `MoEWrapper.profile`:

- `linear_op/linear_op_wrapper.py` owns the reusable eviction operation;
  `linear_op/linear_op_impl.py:GPTModel.forward` owns its per-repeat invocation.
  Its RECORD_FUNCTION constructor currently gives `GPTModel` 20 internal repeats;
  `linear_op_impl.py:1173` performs those repeats within one outer model call.
  One outer eviction therefore leaves 19 block observations warm. Codex's
  selected correction keeps that loop and supplies the worker-owned eviction
  operation to `GPTModel`, calling it at the start of each repeat before repeated
  embedding/block work. Use the same internal hook for the one-repeat event
  path; add no second wrapper eviction. This preserves the outer embedding/
  residual setup and once-per-forward MTP observations. Keep their cardinality
  and the existing warmup-stat clearing behavior unchanged.
- `moe/moe_wrapper.py:profile_gating`, the local shuffle/non-native grouped
  branches if used, and `_profile_cell_callable` for source-bound cells.
- `moe/moe_vllm_kernel.py:_collect_record_function_stats` and
  `_collect_cuda_event_stats`, which execute the real fused/native grouped
  expert loop independently of wrapper-level timing.

A shared small cache-eviction implementation belongs under profiling/common
if these actual callers need it. Keep the timer/tracer's general behavior intact;
put invocation order at the profiler call sites. For PREFILL hot gating, evict
before the existing hot-prefix-plus-router invocation so the prefix can establish
its intended cache state; never insert eviction between the prefix and router.
CUDA_EVENT and KERNEL_ONLY require their own observations; preserve duration/count
pairing. For tracing, order is warmup, tracer entry/prime, eviction, optional hot
prefix, then the operator. For events, eviction is before the start event on the
same stream. Initialize the MoE wrapper buffer before its position-cell early
return. Its `_profile_cell_callable` currently traces only one physical call;
repeat that pass with the existing active-step count so single-sample `std=0`
cannot stand for D31.5 stability. Preserve actual sample/count evidence and add
no fabricated count to a collector that does not measure one. The general
attention wrapper is only the buffer-size reference; the separate native Step
attention producer is outside this L2 slice. Do not rename or relabel a previously collected table as flushed.

Focused checks observe invocation order with fake device/timing objects, then a
small real H200 profile validates kernel names, positive times/counts, samples
and CV ≤5%. Failure of an auxiliary check marks the output unverified; it does
not terminate a healthy large GPU job. Reprofile only consumed shapes in a fresh
stage and output generation. The operator staging owner is
`frontier/profiling/step5/job.py:describe_p0_profiles` with
`frontier/profiling/common/step5_job.py:describe_job/stage_package`;
`canonical_stage.py` stages native workloads and is not the operator producer.
The unchanged H200 plan uses the base image and standard top-k, so a position
profile must explicitly bind the routing image/source and position inputs.
A focused linear/MoE package may compose the existing producer commands and
stage package without rerunning the completed attention campaign. CPU verification
and an inert dry run precede Pi submission. H200/step_main/non-preemptible, at most 64
session GPUs; no new job is submitted while the Item 4 result is pending.

## B and C disposition

B remains diagnostic. Its suggested statistic may be inspected from retained
raw samples but cannot be admitted from a favorable number. No new collective
measurement is part of this design. The existing Item 5 no-price review stands.

C has no general lost-count defect. E and D change their own paired counts.
For the two known stage-boundary operators, `StageExecutionTime` already consumes
their durations, and the boundary owner already collects their counts. Carry
only their boundary-owned gaps into stage aggregation once, using the selected
measurement family. Do not add the entire copied owner's gap: it starts as a
copy of the first layer and can contain unrelated layer/communication content. Verify
both event-inclusive and kernel-only paths, and avoid touching the 92 attention
root scopes. The observed effect is about 0.86 microseconds, so this is a small
accounting correction rather than the 7–9 ms device-body explanation. SWA prepare
scope stays diagnostic unless an attention residual specifically requires it.

## Execution and acceptance

Dependency: `Item4 G/E verdict -> E code/reviewed checks -> L2 producer checks`;
then `A3/D coverage design/review + L2 producer -> focused operator profiling
-> covered A3/D integration -> clean G/E -> residual judgment`. The A3/D design
follow-up is independent of the running G/E jobs; E/L2 do not wait on it. No
A3/D implementation starts without its missing coverage contract being settled.
Design preparation is independent of the running E2E jobs. E, A3/D and L2 remain
separate verified commits; do not mix mutable input files into a running job.
The small C change can follow E in its own scope. B does not block any slice
because no new B price is admitted.

Use existing Step measured-family/FFN, routing-source, predictor and profiler
checks. Baseline the affected failing set; preserve the seven deferred failures.
Run `tests/e2e/refactor_fidelity/run_matrix.py` with frontier-py310 and the explicit
clean-cache option on fresh baseline/candidate checkouts after runtime changes;
verify that both checkout cache directories and output labels are absent before
starting so the harness performs no deletion. Reuse no retained matrix directory;
required numerical result is 77/77. Tests use unique `/data/ycfeng/tmp/d31_pytest/`
paths, `-p no:cacheprovider -p no:logging`. Scope-specific tests must verify actual
output count/duration ownership and covered arbitrary positions, not duplicate
the production formula.

Full G/E uses the frozen native references and `frontier_workload.py compare`
at both 0.3 and 0.1. Record predicted/actual values, signed and absolute errors
for every row. Formal cadence adoption remains the separate Item 4 condition;
new operator correctness cannot be inferred from compensating total errors.
If the device residual remains, identify it without a fitted scale, whole-step
table, additional host delay or unverified collective statistic.
