# D31 Item 2b: operator corrections after the PREFILL family fix

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Verify C ordinary review, public5/5 and clean77/77 with519/519 cache equality. |
| 2026-10-29 | Specify C boundary-gap consumption through stage totals, collective completion and the component ledger. |
| 2026-10-29 | Replace the rejected exact-vector proposal with ordered-count domain admission for operator curves; complete the ordinary follow-up review of producer, selection, construction and accounting scope. |
| 2026-10-29 | Apply Codex review: E selection/count conditions, internal linear eviction, repeated physical samples, and the explicit A3/D coverage blocker. |
| 2026-10-29 | Verify 680 retained scope rows and identify the hidden linear profiler repeat loop before implementation. |
| 2026-10-29 | Prepare the ordered A3/B/E/D/C/L2 design from retained evidence while clean Item 4 G/E runs execute. |

## Status and scope

Preparation review is complete in `review_2026-10-29_item2b.md`. E is ready
under the selection/count conditions below, and L2 is ready with the existing
internal repeat owner. A3/D's coverage design is approved by the dated follow-up
in `review_2026-10-29_item2b_coverage.md` for the stated shared-manager scope.
Its native measurement readiness does not block E/L2 after Item 4's verdict.
No implementation or new profile is accepted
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
reviewed design below specifies one explicit coverage contract that distinguishes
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
This is the focused A3/D follow-up. The design below is reviewed; no runtime schema or measurement
has been implemented or admitted. The required result is concrete:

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

### A3/D operator-curves contract (2026-10-29 follow-up)

The exact-vector proposal is withdrawn before implementation. Darwin's review
`review_2026-10-29_item2b_coverage.md` found that its finite lookup acceptance
would not satisfy useful inference at previously unmeasured source loads.
The proposed contracts are **`physical_point` and `operator_curves`**. There
is no intermediate exact-vector capability. The dated ordinary follow-up review
accepts this design for the stated scope; no schema, dataset or runtime switch
has been implemented or admitted.

The CPU probe in `evidence/d31_item2b_coverage_20261029/load_domain.json`
settles one design choice. At fixed gathered widths 32/64, the convex hull of
14 nonlinear load statistics accepted only 1/30 and 0/29 unseen query rows,
respectively, despite 101/100 constructed training rows. The hull of ordered
local counts accepted 30/30 and 29/29, with zero reported scaled equality
residual. Query rows are not claimed to be distinct. A wider source-valid
launch was outside each fixed-width count domain. The vertices and queries
are constructed CPU inputs, not GPU measurements or a canonical trajectory.
The result supports a domain in count space; it proves no latency accuracy.

**Domain and estimator have different jobs.** Keep the existing load-feature
builder and RF duration/count training. Its curve features are explicit
`num_tokens` (gathered physical width) followed by the existing
`MOE_LOAD_IMBALANCE_FEATURES`, derived from validated runtime source counts.
The support domain is the joint convex hull of the *ordered local count
vectors of admitted training observations*, within one fixed physical width,
topology, role, measurement family, routed layer group, precision and actual
native binding. Constants and model dimensions must match exactly. Do not
admit a query from independent min/max checks on counts or statistics.

For observed count vectors c_i and query q, membership requires weights w_i
with w_i >= 0, sum(w_i) = 1 and sum(w_i*c_i) = q. Reuse SciPy's existing
`linprog` dependency to test affine feasibility after exact constant-column
checks and per-coordinate scaling. Independently inspect the returned
weights and equality residual against the solver's documented tolerance;
an unsuccessful or numerically indeterminate solve grants no coverage.
Dependent count coordinates do not require a full-dimensional geometric hull.
No coordinate is discarded merely to enlarge the domain. Cache a resolved
membership only under the existing selected model identity, physical width
and complete ordered-count query; cache hits must perform the same partition
validation. This cache avoids a repeated solver call across repeated layers;
it does not replace the source or operator prediction cache.

The domain is explicitly in count space, so nonlinear summary features need
not lie inside their own feature hull. Consequently an inside-domain RF result
is an **estimated operator cost**, not a convex interpolation guarantee.
Equal-statistics cases can still differ in token ordering, mask placement and
remote assignments. Measure source-valid variants in held-out validation;
do not assume invariance. Failure of that validation leaves the relevant
curve unadmitted and requires a cause-specific feature decision before use.
The Step curve wrapper must also stop supplying observed rectangular
`_feature_bounds` for the nonlinear load statistics to the generic on-demand
query: those bounds can reject a count-domain member. Supply only exact
partition/physical constraints and valid feature-domain limits after count
membership; retain generic schema/finite-value/identity checks and count/cache
handling unchanged. Physical-point and other models retain their current
bounds. Add an accepted count-domain query outside the observed statistics
bounds to the implementation checks. Whole-step timings are excluded from
training, domain construction and prices.

Keep exact measured duration/count lookup for empty-local-expert and
all-dummy launches, at each physical width and selected native binding. A
zero-count hull vertex alone cannot supply an unmeasured empty-launch price.
Source-local router and applicable preparation use exact measured
`(num_tokens, live_routing_token_count)` pairs under the compatible gathered
binding and gating context. Their finite grid includes masked and all-dummy
rows. Norms/shared/merge retain their ordinary linear contracts. Gathered
experts use `apply_prepared`; source preparation is charged once separately.

**One declaration through the actual producer.** Add the proposed
`moe_prediction_coverage` declaration to `MoERoutingProfileInput`, carry it
through `MoERoutingProfileCell` serialization and executor reconstruction,
and emit it from `_profile_position_cell` into each source-local/gathered row.
The chain is staged plan/input -> `read_routing_profile_inputs` -> input/cell
serialization -> producer row -> `position_moe_operator_facts.row_metadata`
-> `selected_native_metadata` -> registered duration/count models. Validate
unknown, partial and conflicting declarations before row filtering. Merely
adding a plan field or attaching it after collection is insufficient.

Use one classification table in the existing CPU-safe feature owner for the
two contracts and their feature/domain rules. Existing artifacts lacking the
declaration mean `physical_point` when interpreted; do not insert a synthetic
field into old identity mappings, serialized inputs or cache keys. Preserve
absence through the new input field's round trip; a dataclass default must not
cause `asdict` to add a declaration to old physical-point records. New explicit
declarations participate in the full existing normalized identity. The
registry key mechanism and public CLI/config schema do not change.

A fixed-width partition is also a training/registration partition, not only
a runtime domain check. For new curve rows, derive
`gathered_physical_rows` from the validated routing input for both source and
gathered scopes; retain it alongside coverage in `row_metadata` and therefore
`selected_native_metadata`. Split `position_moe_operator_facts` by those values
as well as its existing group/native binding. Train/register separate pairs
per partition so different widths cannot overwrite one another or produce a
mixed-count RF. Source-local models inherit that same gathered-width binding.
The existing physical-point grouping and identities remain unchanged.

Remove the two independent EP16 assumptions in `_routing_inputs_for_model`
and final producer validation only for selected Step/MoE-TP1 TP8/DP2/EP16 or
TP8/DP4/EP32 geometry. Pass the actual selected EP size into output facts and
`_position_profile_cases`. Stage separate DP2/DP4 and P/D packages, each with
one geometry; do not combine topologies under source-local uniqueness keys
that omit topology. Keep actual routing image/source checks, typed layer
contracts, per-row source counts and native layout/padding/capacity receipts.
The producer has real `prepared_context` evidence for every observed row;
merged04's complete `apply` rows cannot be relabeled as these measurements.

**Construction scope and owner.** New `operator_curves` support is limited to
D31's existing shared `ExecutionTimePredictionModelManager` construction. It owns all
registered native bindings and family models. This design makes no new claim
for predictor construction with `model_manager=None` or standalone
`frontier.training.MoETrainer`. The inspected independent native training
merges by operator name, can overwrite groups, and leaves the manager absent;
repairing that lifecycle is outside this slice. Reject an explicitly requested
new curve contract on that unsupported construction path with a clear error,
without changing existing legacy behavior or silently using the last group.

Resolve coverage after the parent constructor has trained/attached the shared
models. Every required role/family/group/operator pair must declare one
compatible coverage contract. Only `physical_point` invokes
`bind_collective_profile_inputs`; preserve its geometry, source-frame, native
padding, exact local-linear and collective-plan checks. `operator_curves`
validates D31's existing measured communication capability and never asks
for an exact collective file. Backend type, missing points and `context=None`
are not coverage selectors. Both constructors used by actual D31 P/D replicas
must resolve their own selected family rather than reusing the other role.

**Select one actual native binding before source operators.** In the shared
registry view, select the gathered expert binding from current role, family,
routed group, precision, topology, gathered width and declared coverage.
Require uniqueness before looking at durations; do not choose a model by
its speed or independently choose router/preparation and experts. Constrain
source-local selections to the gathered binding and their gating context,
then check their physical/live pairs. Keep complete normalized
`native_context`, actual recorded `native_source` and
`selected_native_metadata`, including the coverage declaration, in the
existing lookup. `_step5_ffn_model` must not rebuild a reduced mapping that
fails registry equality. Retained measurement provenance identifies a model;
it is not a native receipt for a new runtime history.

Filter contract candidates before `_step5_model_points` or any legacy
source-frame lookup. Curve audit rows must never masquerade as physical-point
coverage. `_build_grouped_gemm_features` uses the count-feature schema only
for the declared curve contract; actual native padding features stay on the
physical-point branch. No Triton formula is generalized to DeepGEMM, and no
padding receipt is synthesized from a nearby measurement.

**Paired count and communication accounting.** A curve partition must have a
constant positive integral measured kernel count for each included operator;
its paired count model retains that constant target. A nonconstant count is
an admission failure until an actual native branch condition is identified
and reviewed. Do not round an RF count or partition by a desired latency.
Preserve duration/count identity, feature ordering, training support and target
names; reject conflicting counts for equal features. Validate membership
before both exact feature reuse and RF evaluation. Pass estimates through
the existing on-demand prediction and `_record_kernel_count` owner on fresh
and cached queries. An early raw `model.predict` return would lose gap costs.

At binding, compare actual invariant quant dtype, `defer_input_quant`,
activation/scales and IDs/weights layouts with `step5_dispatch_row` and the
selected `allgather_reducescatter` configuration. Require the corresponding
measured backend topology/graph-mode coverage. At runtime also require
`dp_forward_shape.num_tokens_across_dp` to equal the source physical-row
vector. Use existing DP dispatch/combine and routed/shared TP pricing. Return
ordinary communication times; never fabricate `CollectivePlanCost`, whose
presence changes kernel-gap ownership. Scheduler waits remain unchanged.

Share `_predict_step5_position_execution`'s local/attention/stage assembly.
Whether merge was already added must be decided from the actual assembled
operator set, not from `physical_frame` truthiness. Attach the selected
operator costs and coverage kind to both public prediction results; curve
evidence must not claim an exact physical frame or collective proof. Included
native experts already own shuffling, so E's duration/count omission applies
without a second subtraction. Source-linear operators use source physical
width; experts use gathered physical width even when local assignments vanish.

**Measurement cost and useful coverage.** The source-count period is 44, but
that does not reduce all expert loads to 44 measurements. At 128 global
decode requests an EP16/EP32 rank can have 12,082,785 / 366,145 domain-valid
local count vectors. These are not canonical schedule counts. The 2,380
retained curve-ledger rows lack source context arrays and DP physical shapes;
no complete canonical input census is claimed from them.

The CPU construction uses at most five/four local-domain vertices at one
DP2/DP4 width and rank, plus 96 interior training rows. This is a feasibility
example, not a measured campaign count: native binding changes, other ranks,
PREFILL long intervals, widths, families and source-local pairs still need
coverage. Prepare the actual finite measurement plan from supported source
inputs and capture widths; list cells and held-out queries per partition
before submission. Derived source counts may inform a plan, never prices.
Do not run an exhaustive exact-vector campaign or assume that this one
rank/width example covers canonical G/E.

After L2, collect actual vertices/interior observations, exact source-local
pairs and empty launches in fresh role/topology packages. Use existing
producer repeatability admission (CV <=5%); independent-second-median
agreement stays diagnostic under D31.5. Verify held-out source-valid non-exact
queries are accepted, report per-operator predicted/actual latency and count
errors, and inspect same-statistics/order/mask variants. Only admitted rows
form a model's count domain; rejected vertices cannot provide coverage.
Before changing the runner, report coverage of the intended P/D inputs and
all gaps. Profile missing operator cells or leave their shapes unsupported;
do not substitute a whole-step table or extrapolate silently. Canonical
coverage remains an implementation/measurement acceptance obligation.

**Implementation checks and limits.** Exercise the actual shared-manager
PREFILL/DECODE paths, both public prediction results, new-contract rejection
in unsupported independent construction, native-binding ambiguity, exact
source-local/empty queries, unseen admitted active loads, out-of-domain
rejection, count-cache ownership and merge-once assembly. Preserve old
physical-point source/native/collective equality and local-linear exact
behavior, as well as default 77/77 fidelity. Native implementation selection,
repeated timing quality, held-out operator accuracy, complete canonical
coverage and G/E accuracy are all unverified today. E/L2 retain their prior
review disposition and can proceed after Item 4 independently of these
measurement gates. No new profile, price or runner switch is accepted here.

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
then `reviewed A3/D producer/identity implementation + L2 producer -> focused
operator profiling -> covered A3/D integration -> clean G/E -> residual judgment`.
The A3/D coverage design/review is complete. Its implementation and measurement
follow the Item 4 verdict; E/L2 do not wait on A3/D profile admission. E, A3/D and L2 remain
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


## C implementation detail — 2026-10-29

Source inspection confirms one additional consumer beyond stage aggregation:
`collective_timing.py` explicitly schedules the final residual after the last
layer, while the first-layer attention scope includes the input cast. Updating
only `model_time_ms` would leave event completion unchanged. The implementation
therefore carries the same boundary gaps through these existing consumers.

Keep measured `input_cast_time` and `final_residual_time` unchanged. In
`ExecutionTime.add_kernel_gap`, take only their two measured counts out of the
layer count map and retain their gap durations as two stage-owned scalar values.
Initialize them to zero and expose `input_cast_kernel_gap_time` and
`final_residual_kernel_gap_time`. Existing `kernel_gap_time` stays layer-only;
no copied owner attention/MLP/communication gap enters a stage-owned scalar.
The existing KernelGapPricing family selection continues to decide whether
add_kernel_gap runs, so event-inclusive measurements add no boundary gap.

`StageExecutionTime` delegates the two stage-owned gap values, includes them
once in its stage model sum, and adds the input-cast gap to the existing first
attention-scope accessor. Direct `ExecutionTime.model_time` includes the same
stage-owned values once. The PREFILL and DECODE final timing functions add the
final-residual gap alongside its existing measured duration, including that
scope in the device span used to hide host launch time. Metrics emit each
positive stage gap under its own name; zero values introduce no default ledger
columns. Layer roots, operator prices and stage boundary proof durations remain
unchanged.

This small capability is needed because the existing generic layer gap map
charges all dense counts to its MLP, while stage aggregation intentionally
ignores that copied owner layer. It cannot distinguish those two boundary
counts without extracting them before phase accumulation. No new timing input,
configuration field, fitted factor or stage-price table is introduced.

Verification uses real public Step P/D constructors for first/last/interior and
no-attention slices, eager event-inclusive and FULL kernel-only compute.
Assert exact count-derived boundary gaps, unchanged measured operator duration
and all attention roots, once-only stage model/ledger closure, and PREFILL and
DECODE completion consumption. A copied owner with unrelated positive layer
and communication gaps must not copy those into stage cost. Keep the existing
finalized-stage and generic collective tests, then compare a fresh clean
77-case candidate against the already completed runtime baseline. Retain the
one known generic collective-spec assertion failure; no deferred selector work.

### C design review correction

Ordinary reviewer Volta found that actual dummy forwards bypass both final timing
helpers. `advance_dummy_forward` also omits the selected final residual duration,
so adding its gap alone would retain incomplete boundary timing. Its final branch
will use the existing last-layer prediction, as real PREFILL finalization does,
and schedule BatchStageEndEvent at the current time plus final residual duration
and its gap. BatchStage elapsed times use the same completion. No additional
host, sampling, pipeline transfer or serving metric is added. No timing cache
or new caller parameter is needed. Actual dummy completion is part of the
public P/D regression.

MetricsStore is the only touched module above 2000 lines. Inspection finds one
stage component owner and one layer loop, with no redundant boundary-gap path
to remove. Four lines extend that existing owner; extracting a parallel ledger
would duplicate ownership. The existing later metrics split in
`docs/general/module-size-exceptions.md` remains the proposed boundary.

## EP32 constructor correction — 2026-10-29 UTC

The failed first finite operator job exposed a third EP16-only validation in
MoEWrapper.__init__, after the producer's input and CLI validation already
accepted the reviewed DP4 geometry. Align only that existing guard with EP16/32;
retain resolved Step routed-group and MoE-TP1 requirements. This restores the
approved producer path without changing operator scopes, measurements, routing
prediction, or simulator numbers. A direct CPU constructor check executes actual
model/group/precision setup with GPU allocation boundaries replaced, covering
both FP8/BF16 groups and both EP sizes. It reproduces two EP32 rejections before
repair. Runtime CUDA execution remains the next stage's acceptance boundary.
