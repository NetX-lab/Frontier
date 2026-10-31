# D31 Item 2b: select measured input files by cluster role

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Verify the original lowercase role examples against normal initialization and BaseIntEnum.__str__. |
| 2026-10-31 | Apply independent design review: complete five-file caller scope and preserve existing model-ownership limits. |
| 2026-10-31 | Reproduce the shared P/D input conflict and propose cluster-role substitution through the existing path resolver. |

## Problem and evidence

The original H20064 PREFILL and DECODE KERNEL_ONLY packages each contain a qualified `moe_gating_routing_topk` source observation at gathered width4, FP8 layers3–87. Each original row independently passes `step5_operator_training_rows`. The two rows have the same native binding, physical width and operator partition, but different original `native_facts.shared` generations. Selecting their union fails with `Step selected scope mixes installed source receipts`. The source identity must remain intact. Independent review confirms only `profile_generation` differs inside their native source records; this does not establish different installed source code.

The existing `ClusterRoleConfigBuilder._create_execution_time_predictor_config_for_cluster` returns the same predictor configuration for P and D when no calibration-scale override is requested. It exposes no role-specific input-file field. `ExecutionTimePredictionModelManager.get_training_file_paths` receives a role but the canonical path resolver currently substitutes only device, model and network-device placeholders. The role recorded in a fitted model cannot separate the original CSVs before training.

Actual read-only reproduction: `/data/ycfeng/tmp/d31_input_binding_20261031_01/inspect_binding01.py`, result `binding_result01.json`, retained two original rows `selected_original_rows.csv.gz`, and `combined_error.txt`. It reads the72-row PREFILL file and one DECODE source row, fits no model and runs no support query. The first attempt assumed the first72 DECODE rows contained both routed groups; their ordering disproved that assumption. The corrected check derives the common native contract from the complete small PREFILL input and selects the matching original DECODE source row. Both execution logs are retained. Existing L2 and H20064 support results are unchanged.

## Proposed behavior and smallest interface

Add the literal `{CLUSTER_TYPE}` to the existing profiling-path substitution function. Resolve it to `str(ClusterType)`, such as `prefill`, `decode`, `decode_attn`, `decode_ffn` or `monolithic`. Supply an optional keyword-only `cluster_type` through `substitute_input_path`, `resolve_measurement_input_paths` and `resolve_training_file_paths`. A path containing this token without a supplied role raises a clear error. Paths without this token retain their current values and precedence.

For example, one configured KERNEL_ONLY input `/profiles/{CLUSTER_TYPE}/moe_kernel_only.csv` resolves independently to the two original-role input generations. This adds no config field, registry mechanism, row-label mutation, fallback or role inference from a filename. Standalone calls that do not need role substitution remain valid.

All existing owners with a real cluster role pass it: shared-manager family/CPU path resolution and its public file dictionary, predictor initialization and family reads, cross-role Step attention reads, and the shared-manager GDN path. The tests-only coverage entry passes its already known role. The original running support process retains its frozen entry and clean source.

Five core files are required: `measurement_input_paths.py`, `shared_prediction_model_manager.py`, `sklearn_execution_time_predictor.py`, `step5.py` and `prediction_family_trainers.py`. The final file passes the already known role through the CPU/send_recv/all_reduce callers; even a token used only by MoE is reached when those callers resolve the full input tuple. The large predictor change is limited to passing its initialized role at two existing calls; no new logic belongs there. The gain is a required simulation capability: preserve separate native measurement identities when one P/D run consumes different measured files. Existing per-field standalone overrides do not supply this capability to the CLI-created shared manager.

The capability added here is path binding for the existing role-aware Step MoE `operator_curves` models. CPU/send_recv/all_reduce input files remain shared: legacy model deduplication and registry ownership do not implement arbitrary independent per-role sources, and modifying signatures alone would not implement it. This change makes no such model-isolation claim. Existing Step MoE signatures, native/source identities and role selection already distinguish the two count-domain generations. No signature, cache or registry change is required.

## Acceptance and verification

1. Existing configured fields, explicit overrides, aliases, empty paths and DEVICE_EVENT derivation keep their precedence. Reuse `tests/unit/test_measurement_path_precedence.py`.
2. Both P and D use their own resolved paths through the actual shared-manager and predictor owners. Include a regression that would fail if either side accidentally reused the common or other-role path. Missing role rejects an explicit role token.
3. The two original source rows still pass separately, and their combined source remains rejected. No fitting, changed source identity or altered admission is needed for path selection.
4. Run affected path/Step selection checks, then a fresh clean77-case fidelity comparison against the unchanged source. Default metrics and cache inventories must match; do not rerun unrelated deferred failures or measurements.
5. Keep new options unpublished until numerical input preparation, remaining source/L2 coverage, actual position-priced schedule coverage and routing review are complete. This capability alone neither closes those gaps nor produces a new G/E result.

## Module boundaries

The isolated implementation changes five core files by42 additions and11 removals. The existing base predictor grows from8,707 to8,709 lines solely to pass its initialized role to two canonical resolver calls. Inspection found no redundant path-resolution body to remove: that body already lives in `measurement_input_paths.py`. Moving these two owner arguments elsewhere would obscure initialization order. The staged CPU-overhead/measurement-state split recorded in `docs/general/module-size-exceptions.md` remains the appropriate later functional split; this input-binding change adds no new logic to that large module. The other four touched core modules remain below2,000 lines.

## Order and authority

This is the input-integration portion of the user's existing Item2b implementation request. The change preserves D31.5 and D31.10, uses five core files and the unchanged config schema, and needs the requested ordinary Codex design/code review. Prepare/review -> implement and affected checks -> clean fidelity -> commit/integrate. Original H20064 support and its independent result review proceed in parallel. No GPU job, upload or deletion is needed.

## Review

Independent Codex/Goodall review is complete: `/data/ycfeng/tmp/d31_input_binding_20261031_01/design_review01.md`. The parent accepts both findings: add the fifth trainer file and confine the capability to D31 role-aware MoE inputs, leaving legacy CPU/communication model ownership unchanged. The parent also adopts the complete caller checks, uses the actual manager dictionary key during eager pre-checks, and preserves cross-role attention compatibility rules. Implementation is authorized by the existing Item2b request and follows this corrected design.
