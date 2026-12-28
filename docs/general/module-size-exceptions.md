# Module Size Exceptions

AGENTS.md keeps each Python source file at or below 2,000 lines as a soft
limit. A critical module above the limit needs a cleanup pass, a concrete
reason for its current boundary, and a planned functional split. This record
covers the four modules that the calibration changes of PR 44
(`calibration/t43-combined`) touch while they are above the limit. They are
also the only Python files under `frontier/` above 2,000 lines on `main` at
`7039060` (the merge of PR 47), where each still has its "After" line count.

## Inventory

D33 (2026-12-09) changes `sklearn_execution_time_predictor.py` from 6,742
lines at `75faeb5c7` to 6,814. The measured dense predictor owns both the
active training family and the batch's runtime dispatch. It must select the
same named norm at training, lookup and cost adjustment. The stage assembles
one first layer, shares one interior layer's prices, and adds the terminal
price to the existing stage owner. No new predictor, model loader or stage
type is needed. The shared layer prediction reuses kernel counting, stage
assembly and precision handling; an unused family import was removed. Move
the measurement-family state with its lookups during the functional split
below; moving only these three targets would split that ownership. Roofline
continues to use its existing architectural operators.

D26-PREFILL-TARGET (2026-10-22) changes `frontier/entities/request.py` from
2,020 lines at `ebd5baf` to 2,049. Cleanup inspection found no duplicate or dead
target/completion implementation in the touched lifecycle methods. The added
scalar remains beside semantic prompt length and the existing D recompute cursor:
moving it alone would split shared P/D request mutation across two owners. Only
the registered measured Step NIXL/PP1 path selects a shorter P target; client
lengths, legacy structural timing and other attention contracts remain unchanged.

A later movement-only split can move thinking-round affinity, hidden/final round
timing and requeue methods together into a request thinking-round module, retaining
public delegates and the shared state. Derived request timing accessors can move
separately after the lifecycle boundary is stable. Neither split is required for
this approved correction; it would expand unrelated regression scope. The parent
owns independent review and the unchanged strict 77-case fidelity gate before
integration acceptance. This exception authorizes no further Request growth.
Ticket 12 (2026-11-25) brings the module to 1,998 lines; see the last section
of this record.

D5 T1 (2026-10-20) extends the existing request metric exporter in
`frontier/metrics/metrics_store.py` with PD-only `client_ttft`. The CSV is in
milliseconds, from request arrival to `first_decode_token_completed_at` (the
first D output); optional ground-truth rows expose `client_ttft_s` and
`client_ttft_ms`. Historical `ttft`, `ttft_statistics` and trace `ttft_ms` remain
arrival to P-prefill completion for existing comparison/gate consumers. No
proxy/HTTP delivery or host overhead is invented; this is the simulator's
client endpoint, not evidence of native client accuracy. Non-PD exports are
unchanged. The existing request distributions own its storage and unit
conversion; moving this field alone would introduce a second metrics owner.
The planned metrics-ledger split below remains independent. `request.py` stays
below 2,000 lines by replacing the old TTFT docstring rather than growing its
lifecycle logic. There is no execution, token-accounting or event-order change.

"Before" is PR 42's head (`17f8088`). "After" is PR 44 with the review fixes.

| Module | Before | After | What PR 44 adds |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 8,273 | 8,464 | Per-step measurement-family binding, stage-keyed CPU-overhead terms, the `forward_launch` and `forward_drain` host terms, the attention KV-cache extract term, the measured KV-send slowdown term |
| `frontier/execution_time_predictor/sklearn_disaggregation_execution_time_predictor.py` | 2,985 | 3,006 | Passes the pipeline stage and the new terms into its timing records; prices layers through the base predictor's kernel-gap wrapper and step binding |
| `frontier/metrics/metrics_store.py` | 5,586 | 5,593 | Two fields in the stage batch component ledger |
| `frontier/profiling/attention/main.py` | 2,157 | 2,161 | The memory filter counts KV blocks instead of tokens |

## Cleanup done in PR 44

- New table logic lives in its own modules rather than in the predictor:
  `kernel_gap.py` loads and validates the kernel-gap table, and
  `measurement_input_paths.py` decides two-stream eager pricing, including
  the model, TP and pipeline-stage coverage check.
- The CPU-overhead model names and feature columns come from
  `frontier/profiling/cpu_overhead/validation.py`, the same functions that
  validate the table. The predictor's hard-coded name and feature lists and
  its second exact-lookup builder are removed.
- Kernel-only attention training reuses the event-family training block. The
  duplicated decode and decode-in-mixed training copy (52 lines) is removed.

## Why each boundary remains

**Main predictor.** The added code reads and rebinds the predictor's
measurement-family state: `_active_measurement_type`, the per-family model and
prediction maps, and the active input files. Every operator-time method of the
class, and of `SklearnDisaggregationExecutionTimePredictor` and
`SklearnMoEExecutionTimePredictor`, prices through that state on `self`.
Moving only the new lookups out would leave two owners of one state, or pass
the state into every call. The subclasses also override and call the touched
private methods, and unit tests bind them directly, so a split has to move the
state with its methods in one step.

**Disaggregation predictor.** It gains no responsibility. The added lines pass
`stage_id` and the new timing fields through records that the base predictor
defines. They shrink to one call each once the CPU-overhead terms move out
(step 1 below).

**Metrics store.** The two ledger fields extend the existing stage batch
component ledger, which already owns every per-component time of a stage batch.
A separate owner for two fields would split one ledger across two modules.

**Attention profiler.** The change corrects an existing memory filter: vLLM
allocates KV cache in blocks, so the capacity check now counts blocks. No new
responsibility is added.

## Planned split

Each step is a movement-only change. It passes when the 77-case fidelity
matrix (`tests/e2e/refactor_fidelity/run_matrix.py`) is identical, the
predictor cache file names are unchanged, and the class keeps its public and
subclass-facing method names as delegates until their callers move.

1. **CPU-overhead pricing** to `execution_time_predictor/cpu_overhead_terms.py`.
   One object owns the per-family CPU-overhead models and predictions,
   `_lookup_cpu_overhead_prediction`, the required and optional term policy,
   and the stage-keyed term getters (`schedule`, `sampler_e2e`,
   `prepare_inputs_e2e`, `process_model_outputs`, `ray_comm_time`,
   `forward_launch`, `forward_drain`). Rows stay keyed by `model_name`,
   `tensor_parallel_degree`, `pipeline_stage_id` and batch shape.
2. **Measurement-family binding** to `execution_time_predictor/measurement_family.py`.
   One table keyed by `MeasurementType` replaces the `_activate_measurement_type`
   branch ladder and holds each family's input files, models and predictions.
   The step selector (`_select_measurement_type_for_batch`,
   `_activate_measurement_type_for_batch`) moves with it. This depends on step 1,
   which removes the CPU-overhead state from the families.
3. **Metrics store**: move the stage batch component and diagnostic ledgers
   (`_build_frontier_stage_batch_component_ledger` and its neighbors) to
   `frontier/metrics/stage_batch_ledger.py`. Independent of steps 1 and 2.
4. **Attention profiler**: move argument parsing (`parse_args`) and the
   GPU worker tasks to `frontier/profiling/attention/cli.py` and
   `frontier/profiling/attention/workers.py`. Independent of the other steps.

Steps 1 and 2 were scheduled after PR 44's merge, so the split would not mix
with the calibration review. PR 44 is merged (`9a650fb`), but no step has
started: the target modules named above do not exist yet. Steps 3 and 4 can
run at any time.


## Step controlled request path on `feat/step5-preview`

The Step structural slice extends two modules covered above. Counts use baseline
`1bde1999af07a41651bb025d92e95bf14ad9e1ca` and the current source on
2026-10-19.

| Module | Baseline | Current | Added responsibility |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 8,491 | 8,536 | Select existing Step attention scopes for the actual phase, context, graph policy and padded rows in controlled timing mode |
| `frontier/metrics/metrics_store.py` | 5,658 | 5,763 | Preserve source layer/tensor identity and the existing stage and EP-wave cost owners; include model input and terminal scopes once |

The cleanup inspection found no dead copy of the new Step pricing or ledger
paths. Layer geometry uses the existing metadata caches in the predictor and
metrics store; stage and EP-wave traces share the store cache instead of
rebuilding each layer for every operator. FFN merge trace enumeration uses the
existing operator-family contract. The new once-only scopes use the existing
operator-to-time attribute map rather than a second timing registry. No second
scheduler, event path or model graph is introduced.

Step pricing reads the predictor's resolved batch, block, parallel and dummy
policy state and returns the existing attention component. Moving this small
extension alone would split that state from all adjacent family pricing. The
metrics changes extend the store's existing trace emitter, catalogs and stage
component ledger; a separate Step ledger would create two cost owners. The
functional split above remains the appropriate later sequence: measurement
binding moves with its pricing state, and the stage ledger moves with its
consumers. This capability does not require that core refactor. Any such future
refactor follows the task's material-architecture approval policy and must
preserve legacy numeric/intermediate fidelity and the same operator ownership.

## Scoped V4 cache-zero metric admission, 2026-10-19

At `b5120e6`, `frontier/metrics/metrics_store.py` has 5,703 lines. The
cache-zero change adds two lines to the existing operation-metric admission
filter, bringing it to 5,705 lines. The corresponding enum entry is required
by actual structural execution; excluding that entry for models without the
V4 structural attention family preserves their existing output files instead
of creating an empty cache-zero table.

The cleanup inspection found this filter already owns the exclusion of absent
structural operations. Extending it avoids a second metrics owner or an
additional model classifier. Cache allocation metadata and timing remain in
their existing scheduler, Batch and V4 predictor modules; no cache algorithm
or new ledger responsibility is added to the metrics store. Moving unrelated
ledger code during this correction would expand the regression surface
without improving cache-zero representation.

The functional split remains step 3 above, as a separate movement-only change.
This exception covers only the two-line filter extension, with focused metric
checks and the unchanged 77-case artifact and predictor-cache filename
comparison required before acceptance. It does not authorize further growth
of the metrics store or claim that the planned split has been performed.

## GLM sequence-parallel MoE wiring, 2026-10-20

At `98416de`, the main predictor has 8,583 lines; the SP-MoE changes bring it
to 8,596. The additions pass DP/PP to the existing typed contract, delegate
input-norm row selection to `sequence_parallel_moe.py`, select dense FFN rows
through the architecture profile, and register operation-level measured
precision through `profiling_metadata.py`. No new width or precision classifier
lives in the main predictor. The metadata registration replaces its previous
file-wide precision registration rather than adding a second path.

Cleanup inspection found the affected methods own predictor binding and the
existing subclass-facing getters. Moving their state here would overlap the
pending measurement-family split above and the independently implemented DSA
consumer. Those splits remain separate movement-only work; this exception is
limited to the local contract wiring, with the unchanged 77-case matrix gate.

## V4 grouped-transfer tracing wiring, 2026-10-21

The grouped NIXL tracing fix changes `frontier/metrics/metrics_store.py` from
5,742 to 5,744 lines. The two added arguments forward the existing transfer
record and scheduler block size to `build_kv_cache_transfer_meta`. Without
them, the actual tracing callback attempts to bind V4's mixed compression
variants as one scalar attention layout and raises before returning the
transfer-end event.

Cleanup inspection found that the caller already owns transfer accounting and
trace emission. Grouped layout interpretation, snapshot validation and component
byte descriptions remain in `op_trace_utils.py`, which grows from 1,003 to
1,089 lines and reuses the existing grouped payload calculation. No new ledger,
allocation state or model classifier is added to the metrics store. Moving
unrelated ledger code would enlarge this correction without fixing another
part of the actual failing call chain.

This exception covers only those two forwarding arguments. The functional
split remains the existing stage-batch ledger extraction in step 3 above.
Acceptance requires the real MetricsStore/TraceStore lifecycle regression,
unchanged GLM metadata, and the unchanged 77-case artifact/cache comparison.
It does not authorize additional metrics-store growth or claim that the
planned split is complete.

## V4 graph and measured-scope dispatch, 2026-10-21

The main predictor keeps only V4-specific delegates at its existing attention
loader and execution dispatch boundaries. Workload geometry, source validation,
isolated exact measured selection and typed coverage errors live in the existing
model-specific `attention/deepseek_v4.py` and
`execution_time_predictor/deepseek_v4.py` modules. Removing the previous dummy-only
check replaces blanket rejection with a specific missing phase/TP/critical-path
error; it does not admit a native V4 forward or add prediction state.

Cleanup inspection found no redundant owned implementation to remove at these
delegation points. Moving unrelated predictor state would overlap the pending
measurement-family split above and expand this approved slice. That split and
its ordering remain unchanged. The exception covers only these delegates and
requires focused V4/GLM/reader checks and one clean 77-case comparison.

The runtime import allowlist explicitly permits V4 to reuse only the existing
CPU-only row schema, composite scope plan and identity format. It still forbids
profiling runners and native main modules. This avoids a second runtime copy of
the producer's scope ownership or fingerprint algorithm.

## V4 PD stage routing to the MoE predictor, 2026-10-25

`sklearn_disaggregation_execution_time_predictor.py` grows from 3,050 to
3,060 lines. Its `predict_stage_execution_time` sends V4 `PREFILL` and
unified `DECODE` stages to the MoE parent, which owns the V4 layer path. The
disaggregated layer path has no V4 branch and would otherwise price V4
through GLM-shaped sequence-parallel operators.

Cleanup inspection found no redundant code at this boundary, and the module
gains no prediction state. The exception covers only this routing check. The
planned splits above are unchanged.

## V4 trained operator and runner dispatch, 2026-10-29

Before stage 3, at `d6ea9661`, `sklearn_execution_time_predictor.py` has
8,666 lines and `metrics_store.py` has 5,744 lines (confirmed with `git show`).
After B15 and B16b the counts are 8,640 and 5,768 respectively. B17 adds no
lines to the predictor and 5 lines to the metrics store, which are
registration only: the existing non-V4 exclusion of `kv_cache_block_zero`
now excludes every operator of the KV-cache and V4 runner families, giving
5,773 lines.

The scoped cleanup inspection found that the predictor's old V4-specific
attention training and registration branches were superseded by the shared
`dsv4_training.py` entry point. Workload construction, exact operator and
runner lookups, activity-count gaps and stream composition reside in the
existing V4 modules, rather than extending the main predictor. B15/B16b's
metrics changes route the existing component ledger and attention trace
offsets; they do not create a second ledger or timing owner. B17 removes the
superseded cache-zero rejection and synthetic-only scope block from the V4
module and uses that same operator/gap path for the runner scopes.

These boundaries preserve the predictor's subclass-facing training and
measurement state and the metrics store's ownership of stage attribution.
Moving unrelated state during runner coverage work would couple this change
to the pending functional split. Predictor registration and routing remain
part of steps 1 and 2 above (CPU-overhead pricing, then measurement-family
binding); metrics routing and trace offsets remain part of step 3 (stage batch
ledger extraction). The split is still movement-only work, with public
delegates retained and the 77-case artifact/cache comparison required before
its acceptance. This record does not claim that split or fidelity matrix has
been performed and does not authorize additional growth.

## Step structural PD handoff on `feat/step5-pd-structural`, 2026-10-20

The Step PD slice touches three modules above the limit. Counts use the merge
base `c14e642` and the current source on 2026-10-20.

| Module | Baseline | Current | Added responsibility |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 8,628 | 8,639 | Price the request-free attention-DP dummy forward of Step layers from existing scopes |
| `frontier/execution_time_predictor/sklearn_disaggregation_execution_time_predictor.py` | 3,006 | 3,019 | Route Step PREFILL and unified DECODE stages to the existing co-location structural pricing |
| `frontier/metrics/metrics_store.py` | 5,802 | 5,803 | Pass the resolved transfer payload to the existing transfer trace builder |

The cleanup inspection found no duplicate Step role pricing to remove: PD
roles run complete Step layers, so the disaggregation predictor delegates to
the base pricing instead of copying it. The page payload itself lives in the
attention family modules (`memory.py`, `step5_memory.py`, `families.py`),
all below the limit, so the large modules only route to it. Moving the role
routing alone would separate it from the stage pricing it selects. The
functional splits planned above are unchanged and are not performed here.

## Measured inclusive attention root projection, 2026-10-22

D23-ROOT-METRICS touches the existing metrics/trace projection at baseline
`61cbac9`. `frontier/metrics/metrics_store.py` initially grew from 5,817 to
5,825 lines; the P1 owner correction below reduces it to 5,803 lines.
The cleanup moves the per-family ledger projection from the stage loop to the
existing layer ledger, removing the duplicate projection and allowing both
layer and stage consumers to retain a scalar-free measured root. Stage-owned
work keeps its existing owner filter; the scalar-attribute map is not a total
operator registry.

The remaining wiring serializes the existing per-layer OperatorCost into trace
metadata and excludes absent structural operators through the family registry.
Root classification, validation, and source tensor boundaries live in the
existing attention modules below 2,000 lines. No separate Step ledger, scalar,
predictor, or child cost is introduced. Moving this wiring alone would split
the same ledger/trace owner, while a broad store split would expand the fix's
regression surface. The planned movement-only ledger split (step 3 above)
remains deferred; this exception authorizes only this root projection fix.

The P1 follow-up removes recursive layer projection of the stage-only owner.
Measured first/last boundary prediction retains the owner's attention duration
but intentionally does not preserve a layer OperatorCost there. The owner's
layer payload is not authoritative and must not be projected or validated as
one. Existing scalar/canonical stage fields are now projected once before
layer aggregation, using the same names and stage-owned classification as
before; their old later projection is removed. Authoritative layers still use
the strict measured root projection. No new flag, module, owner proof, or
predictor replacement behavior is added. The correction is net minus 22 lines
and stays within the existing ledger split exception.

## Step measured fixed-binding reuse, 2026-10-22

D23-MRV2-CONTRACT-REUSE replaces repeated physical-layer metadata and operator
precision/contract construction at baseline `74980bb`. The implementation stays
in the existing `frontier/execution_time_predictor/step5_cost.py` (220 to 263
lines), shared by measured attention batch features and the active measured FFN
layer context. `sklearn_moe_execution_time_predictor.py` only delegates fixed
binding construction and shrinks from 1,814 to 1,791 lines. Neither touched
module exceeds 2,000 lines; the large base predictor, disaggregation predictor,
metrics store and event modules are unchanged.

The cleanup removes the former per-query precision/contract block and duplicate
layer description at the two consumers, rather than retaining a second binding
path. Predictor-instance tables hold physical-layer metadata and fixed
`(physical layer, operator)` precision/serialized contract identity. The existing
measurement-family registry still chooses the current estimator on every query;
dynamic features, duration/count lookups, bounds, source proofs and costs stay
with the existing measured query. Nested active-layer context and cost records
retain their original owner and restoration behavior. A new global/model/output
cache or a broad predictor split would add lifetime ownership without removing
the measured fixed construction. The functional splits above remain deferred
and are not prerequisites for this bounded correction.

## D29 position routing and fixed collective plan, 2026-10-23

Inventory is restricted to `scope.json` and its effective scope overlays: 98 changed superproject Python paths, five changed collective-sim Python paths and four changed native-image Python paths. Superproject counts compare `1aee0af` with frozen `1be91bad`; collective-sim compares baseline gitlink `d28fe917` with the pinned separate checkout `3dac53c`. The two additional catalogue test paths change the inventory count, not the five module sizes below. Native counts compare the locked image export with the four-file `native_source/` candidate, verified against `image_publication/derivation_manifest.json` in the D29 task records. Only the following five touched modules exceed 2,000 physical lines. These remain exceptions, not size compliance; this note performs no production cleanup or split and establishes no runtime qualification. Possible movement boundaries below are separate future work, not additions to D29 scope.

| Module | Baseline | Frozen source | Actual D29 hunks and boundary rationale | Possible later split and sequence |
| --- | ---: | ---: | --- | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 8,680 | 8,686 (+6/-0) | Lines 6280–6285 dispatch a registered `plan_builder`, require a matching `CollectivePlan` phase and return the existing backend's plan duration. Tensor/group construction stays in the registered builder; there is no copied scalar-payload model or cleanup deletion here. This branch belongs to the existing communication-context dispatch used by the base and disaggregation predictors; moving it alone would create a second dispatcher. | After the CPU-overhead/measurement-state movements above, communication pricing can move together with its backend context and existing subclass-facing delegates into `execution_time_predictor/`; retain one registry-dispatched path for scalar collectives and plans. |
| `frontier/execution_time_predictor/sklearn_disaggregation_execution_time_predictor.py` | 3,019 | 3,015 (+14/-18) | The import at line 2 replaces the baseline enum at 59–67; baseline resolver 83–90 becomes 74–75, removing its local valid-values/error branch in favor of the count registry. New lines 90–94 bind and validate the actual role config before parent setup; 352–354 and 456–458 retain replica-keyed empty maps for source-required routing instead of fabricating dummy/ordinary ratios. Role availability, initialization and legacy allocation remain one predictor-owned boundary. | After shared predictor initialization/state boundaries are stable, move role routing-map construction and expert-allocation methods together under `execution_time_predictor/`, passing role configs/replica IDs explicitly and retaining the existing method delegates. The enum/resolver consolidation is the inspected reduction, not a completed broad cleanup. |
| `frontier/scheduler/cluster_scheduler/base_cluster_scheduler.py` | 1,993 | 2,002 (+10/-1) | Lines 906 and 916 thread actual source batches to the existing layer-workload builder; line 929 and 937–943 retain the built EP batch and apply its validated DP/TP source-local physical width. Workload math stays in `layer_workload.py`/the count policy. Ticket 12 (2026-11-25) removed the scheduler's second width assignment and its source/EP association call: `build_ep_lane_batch` in `scheduler/utils/batch_builders.py` sets the width from `EPLaneWorkload.routing_source_lane`, which checks the association through `source_lane_index_for_ep`. The module is at 1,994 lines. Keeping source binding beside lane construction preserves request ownership without a new scheduler or request mutation. | Source association and width assignment are consolidated in `scheduler/utils/batch_builders.py` since ticket 12. A separately approved movement would move related EP batch/workload construction delegates together, preserving batch/global IDs, graph widths and scheduler-owned state. D29 does not perform that cleanup. |
| `frontier/cc_backend/backends/collective-sim/htsim_runner.py` | 2,722 | 2,772 (+52/-2) | Line 45 carries the plan; 533–571 lower ordered tensor/root stages with exact element-channel stripes; 618–625 route admitted TP8/DP2 plans through the existing layout/groups, `FlowDef`/`TriggerDef` and TM writer. Lines 1496, 2125, 2432 and 2492 connect spec/CLI admission. All eight DP groups share one matrix, preserving group-local barrier release; scalar payload lowering cannot represent these physical sizes/stages. No duplicated runner/writer is added and no broad cleanup is performed. | First move shared flow/trigger records and TM serialization into the submodule's `collective_sim_core/`, then move collective lowering together, including legacy kinds and the plan; retain CLI/process/metrics orchestration in the runner. Preserve exact bytes, trigger IDs/start/done relations and the combined eight-group matrix before moving callers. |
| `native-image/vllm/models/step5/nvidia/model.py` | 2,469 | 2,478 (+10/-1) | Lines 35–39 import the four-file patch's forward-context setter; 2414–2418 bind the actual `positions` tensor around the existing `Step5ForCausalLM.forward` model call only for `position_cyclic`. The setter restores the prior field in `finally` without replacing the native context; router mathematics/masking stay in the router module. No model graph, weight path or per-layer position construction is copied or cleaned up. The outer forward is the single lifetime boundary covering every reached MoE layer. | In a separately approved native movement, first extract fused QKV/indexer projections with their shard loaders, then attention implementations with their geometry helpers under the Step NVIDIA package. Preserve registered `Step5ForCausalLM`, parameter/prefix identities and outer routing-context binding; this source-pinned image change is not part of D29's size note. |

## vLLM-version integration on `integrate/vllm-versions`, 2026-11-11

Two integration commits edit
`frontier/execution_time_predictor/sklearn_execution_time_predictor.py` while
it is above the limit. Neither adds a branch, a field or predictor state.

| Commit | Before | After | Change |
| --- | ---: | ---: | --- |
| `83961fe0` | 8,786 | 8,778 (+2/-10) | Reads the batch's declared `forward_start_descriptor` and its runtime-mode accessor directly; the `getattr` and `hasattr` fallbacks go away. |
| CUDA Graph capture rule (item 6.2) | 8,778 | 8,778 (+1/-1) | The decode CUDA Graph trace record derives `capture_hit` from the runtime mode, because `DecodeCudaGraphMetadata` drops the field that always equalled it. |

The capture sizes of each vLLM version are built in
`frontier/config/graph_policy.py`, below the limit; the predictor only records
the metadata the scheduler attached. Both edits stay inside the existing trace
and family-selection code they replace, so moving them alone would add a
second owner. The planned split above is unchanged and is not performed here.


## P7 CPU-overhead layout selection (D56, 2026-11-14)

Against `cbed76ee`, `frontier/execution_time_predictor/sklearn_execution_time_predictor.py`
shrinks from 8,753 to 8,692 lines. Cleanup removes its duplicate CPU-table loader and
its repeated absent-file warnings; missing predictions no longer repeat the
file-absence warning. `profiling_dataframe_loaders.py` now owns the shared loader; `cpu_overhead/validation.py` selects model, attention TP, and
`sys_arch` rows before either predictor training or two-stream stage checks.
The selected frame drops the layout key and resets its index, so table-derived
cache identities, models and idle buckets use only the run's rows.

The predictor retains its measurement-family early return and training calls,
which depend on the active family and cluster role. Moving that state alone
would split ownership across the subclasses. The existing CPU-overhead pricing
and measurement-family split above remains the next boundary; this change adds
no module and does not perform that split or claim its fidelity acceptance.

## Profiler version input, startup table check and MTP input discovery (I-09, I-06, 2026-11-14)

Against `c6854a7a`, two modules above the limit change.

| Module | Before | After | Change |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 8,692 | 8,643 (+14/-63) | I-09 adds one import and one five-line call: before its first family is trained, an independent predictor checks that the tables of the families it loads exist. I-06 removes the unreachable draft-model branch of MTP input discovery and its `mlp.csv` fallback; discovery returns the target model's inputs. |
| `frontier/profiling/attention/main.py` | 2,162 | 2,168 (+13/-7) | `--vllm_version`, the selected version's default output root and the installed-vLLM check before measuring. The workers read the resolved root instead of keeping their own default. |

The check lives in `frontier/execution_time_predictor/required_compute_inputs.py`,
below the limit, and the shared prediction model manager calls the same module. The
predictor keeps only the call, at the point where it chooses its measurement
families; moved elsewhere, the call would no longer see that choice. The
attention profiler's argument parsing stays in place until step 4 of the
planned split moves it. I-06 only removes code. Neither split is performed
here.

## GLM removal on `integrate/vllm-versions` (ticket 03, 2026-11-22)

Against `778ec07d`, two modules above the limit change. Both changes only
remove code.

| Module | Before | After | Change |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 8,643 | 8,641 (+1/-3) | The two shared-expert checks stop reading `dense_layers_use_shared_expert_rows`. The removed GLM profile was the only profile that set it to false. |
| `frontier/metrics/metrics_store.py` | 5,894 | 5,893 (+1/-2) | The embedding and logits operators are always absent from the operation metrics. The removed GLM profile was the only profile that priced them. |

The removed profile fields leave no branch behind. The planned split above is
unchanged and is not performed here.


## Merge of `profiling/utils` into `profiling/common` on `integrate/vllm-versions` (2026-11-25)

Against `381605ef`, one module above the limit changes.

| Module | Before | After | Change |
| --- | ---: | ---: | --- |
| `frontier/profiling/attention/main.py` | 2,168 | 2,172 (+12/-8) | The imports name the modules that now define the names: one import block of `frontier.profiling.utils` becomes three blocks, and the backend selection is imported from `backends/factory.py`. |

Only import statements change. The planned split above is unchanged and is not
performed here.

## Retirement of collective plans and point pricing (ticket 16, 2026-11-25)

| Module | Before (`099ef805`) | After | Change |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 8,641 | 8,635 | Removes the collective-plan dispatch from scalar communication pricing. |
| `frontier/execution_time_predictor/sklearn_disaggregation_execution_time_predictor.py` | 3,072 | 3,068 | Both source-routing initializers call the existing geometry check without selecting coverage. |

These edits remove branches in their existing owners. The planned module splits above are unchanged.

## Routing-source lane pick and request reset (ticket 12, 2026-11-25)

Two modules that had grown past the limit are back below it.

| Module | Before | After | Cleanup |
| --- | ---: | ---: | --- |
| `frontier/entities/request.py` | 2,049 | 1,998 | Four `latest_*` timestamp properties and the field `_latest_iteration_round_number` had no reader and are removed. The restart path and the next-thinking-round path share one `_reset_runtime_state()` instead of two copies of the same assignments. |
| `frontier/scheduler/cluster_scheduler/base_cluster_scheduler.py` | 2,001 | 1,994 | The EP lane batch is returned as built. The repeated source-lane width assignment is removed; `build_ep_lane_batch` already sets it. |

The source lane of an EP lane is picked in one place,
`EPLaneWorkload.routing_source_lane`, through `source_lane_index_for_ep`. The
batch builder, the expert-parallel result and the two predictor call sites read
that property. No module split is performed; the planned splits above are
unchanged.

## Removal of the measured V4 step table (ticket 10, 2026-11-26)

| Module | Before (`5d58bf08`) | After | Change |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 8,625 | 8,620 | Model loading and profiling-metadata registration no longer test for a measured V4 step table. |

The edit removes a branch in its existing owner. The planned module splits above are unchanged.

## Engine-step table paths (D107, 2026-11-26)

The main sklearn predictor goes from 8,620 to 8,621 lines: its existing path
loop also binds the three configured engine-step inputs. The metrics store
stays at 5,893 lines; its trace filter reads the same four operators from three
families. Neither module owns new parsing or pricing logic. The splits above
remain independent of the table move.

## Roofline pricing of the Step5 layers (`operator-cost-models`, 2026-11-30)

| Module | Before (`da9fe191`) | After | Change |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 6,601 | 6,604 | The Step5 attention call of the layer predictor moves unchanged into its own method, which the roofline predictor overrides. |

The method holds the call that was inline; no pricing logic moves into the
module. On this branch the module is already 2,022 lines shorter than at
`integrate/vllm-versions` `8195f99a` (8,626 lines): dense attention priced from
work counts (`8b8e9aae`) and the operator cost source (`e5d62a86`, `5ba9d66b`)
removed most of that code. The planned splits above are unchanged.

## Measurement type bound at construction (ticket 30, 2026-11-30)

The main sklearn predictor goes from 8,626 to 8,628 lines: its constructor
resolves the DeepSeek-V4 measurement type once, and the six functions that
resolved it for every call read the stored value. The planned splits above are
unchanged.

With both changes merged on `operator-cost-models` the module has 6,606 lines.

## Consumer Admission Gateway Routing (Ticket 15, 2026-12-03)

Against trunk (`02df635d`), one module above the limit changes.

| Module | Before (`02df635d`) | After | Change |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 6,626 | 6,701 | Forwards `_admission_policy` and `_admission_snapshot` across predictor initialization and helper calls, and routes the remaining raw `pd.read_csv` and `os.path.exists` profiling input checks through `frontier.utils.admitted_io.read_admitted_csv` and `frontier.provenance.admission.has_admitted_or_present_input`. |

The edit keeps all admission logic in `frontier/provenance/admission.py` and `frontier/utils/admitted_io.py`; no new parsing or validation responsibility enters the predictor. The planned splits above remain unchanged.

## Per-Role SKU Uniformity and Cache Keys (Ticket 16, 2026-12-03)

Against trunk (`44f29391`), one module above the limit changes.

| Module | Before (`44f29391`) | After | Change |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 6,701 | 6,742 | Propagates `_has_explicit_admission_policy`, `_uniformity_report`, and `_uniformity_digest` from the shared manager, adds a minimal `_get_provenance_cache_identity` delegate to `cache_io.resolve_provenance_cache_identity_for_inputs`, and threads optional `provenance_cache_identity` into `_get_model_hash` and `_train_model`. |

All provenance canonicalization, cache-identity hashing, and uniformity checks stay in `frontier/provenance/uniformity.py` and `frontier/execution_time_predictor/cache_io.py`. The planned splits above remain unchanged.

## Homogeneous stage-ledger projection reuse (PR #87, 2026-12-14)

Against `main` (`6bf5e3412`), one module above the limit changes.

| Module | Before (`6bf5e3412`) | After | Change |
| --- | ---: | ---: | --- |
| `frontier/metrics/metrics_store.py` | 5,895 | 5,910 | `_build_frontier_stage_batch_component_ledger` reuses the first projected layer ledger when `StageExecutionTime.is_homogeneous_layer_expansion` is true (`c14292d90`), preserving the per-layer addition and `_round_ledger_ms` rounding order, stage-owned terms, per-layer records, and checks while keeping heterogeneous layers independent. |

Keep component accounting in the existing ledger builder so both paths use
the same stage ownership and reconciliation checks. For the planned split,
move component projection, rounding and their tests to
`frontier/metrics/stage_batch_ledger.py` first. Move row serialization and
summary functions next. Leave event hooks and mutable state in `MetricsStore`.

## Online MoE PDD pricing (PR #87, 2026-12-24)

| Module | Before (`6bf5e3412`) | After | Change |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 6,814 | 6,827 | Resolve dense attention roles once per predictor and avoid building disabled log records. |
| `frontier/execution_time_predictor/sklearn_disaggregation_execution_time_predictor.py` | 3,068 | 3,125 | Expose MoE-gated `supports_retained_stage_attention` and marked `predict_stage_attention_layer_execution_time` so scheduler-managed non-speculative MoE forwards retain each layer's single-layer attention timing (charging stage-owned work once on `stage_layer_start`) and assemble stage completion views without re-predicting the stage's layers. |

Role lookup belongs with the predictor that consumes it and uses the existing
operator registry. For a later split, extract the trace formatting and its
tests first, then separate stage composition from the model-specific pricing
functions. Keep measurement selection and kernel-gap accounting with the
predictors.

## Unified DP forward-start rendezvous and measurement inputs (PR #81 port, 2026-12-28)

Against `main` (`a3a63989`), two modules above 2,000 lines change.

| Module | Before (`a3a63989`) | After | Change |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 6,827 | 6,886 | Resolves manager-injected `_vllm_spec` before `super().__init__`, consumes `forward_families` and `replica_graph_mode` to skip unreachable metadata/model families (selecting one family per operator group for metadata registration and fitting dense `attn_kv_cache_save` inside `_train_attention_layer_models`), renames `requires_forward_start_agreement` to `uses_step5_role_measurement_families`, and includes `ClusterType.PREFILL` in `_build_cuda_graph_activation_records` when `config_mode != "none"`. |
| `frontier/execution_time_predictor/prediction_family_trainers.py` | 2,112 | 2,133 | Splits `_train_attention_projections` out of `_train_attn_models_for_cluster` with independent provenance-suffixed projection and core-attention signatures so core-only families train without requiring linear projection inputs or leaking projection bindings. |

All reachable-family calculation lives in `frontier/execution_time_predictor/forward_measurement_families.py`, shared by both the standalone predictor and `ExecutionTimePredictionModelManager`. The planned split for `sklearn_execution_time_predictor.py` above remains unchanged.

For `frontier/execution_time_predictor/prediction_family_trainers.py` (now 2,133 lines): it currently keeps attention-family trainers, linear/residual trainers, and MoE/FFN trainers on one mixin because they share `_train_single_model`, `_cluster_training_scope`, and `_signature_provenance_suffix`. When splitting it next, extract (1) the attention-family trainers (`_train_attention_projections`, `_train_attn_models_for_cluster`, MLA/DSA/DSV4/Step5 attention helpers) into an attention-trainer module first, followed by (2) the MoE/FFN and linear/residual trainers, keeping shared single-model training and signature-binding mechanics on the base trainer mixin.

## Ranked collectives and scaled launch-overhead stripping (PR #86, 2026-12-28)

Against `main` (`32ce9593`), one module above 2,000 lines changes.

| Module | Before (`32ce9593`) | After | Change |
| --- | ---: | ---: | --- |
| `frontier/execution_time_predictor/sklearn_execution_time_predictor.py` | 6,886 | 6,899 | Routes ranked EP collectives in `_predict_comm_operator_with_context` through `supports_ranked_collectives` / `ep_rank_tensor_bytes` -> `predict_ranked_collective`, and scales the AllReduce launch-overhead term via class-level `_scaled` inside `_strip_collective_sim_allreduce_launch_overhead_if_needed` so stripping applies before collective scaling (`s * max(T - L, 0)`). |

All ranked-collective operand construction and backend pricing live in `frontier/operators/sequence_parallel_moe.py` and `frontier/cc_backend/backends/collective_sim_cc_backend.py` (both under 2,000 lines). The planned split for `sklearn_execution_time_predictor.py` above remains unchanged.
