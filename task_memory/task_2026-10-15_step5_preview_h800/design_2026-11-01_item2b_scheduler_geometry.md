# D31 Item 2b: source geometry before prediction coverage

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Diagnose the actual DP4 scheduler rejection and specify the existing geometry validator at source materialization. |

## Actual failure

The unchanged H20064 observer on clean `cabcff41` completes normal Simulator initialization before the scheduler failure. The observer records finished_at_utc as 2026-10-31T21:16:43.652620Z (November 1, 2026, 05:16:43 HKT); the launcher finishes at21:16:45.283945Z and records runtime exit1. There is no separate constructor-return timestamp. All 318 cache loads match the accepted normal call list. The successful prefix has 84 CUDA_EVENT operator calls, 34 unique queries and no source forward or position call. The first PREFILL MoE wave fails in `scheduler/utils/layer_workload.py:61` because its call to `validate_position_routing_scope()` supplies no selected prediction coverage. The default declaration is `physical_point`, so it rejects DP4/EP32. This is a reached scheduler validation error, not a timeout or a newly established profiling query gap. Terminal evidence is `evidence/d31_init_recovery_20261101_01/runtime_complete01/h200_64/`.

## Cause and smallest correction

Source materialization constructs immutable request-position intervals, masks graph padding and counts assignments. It has no operator model or measurement family selection. It should use `validate_position_routing_geometry()`, which already owns the Step P/D, PP1, TP8, DP2/DP4, MoE-TP1, EP16/EP32 and MTP-off geometry contract. Replace the imported/called scope validator with this existing geometry validator in the one scheduler module.

Prediction coverage remains owned by `Step5MoEOperatorCurves._initialize_step5_moe_coverage()`: each actual role/family selects its measured grouped-expert models, validates all paired source models and dispatch inputs, and calls `validate_position_routing_scope(..., prediction_coverage=coverage.name)`. The physical-point and dummy paths keep their DP2 restriction there. This constructor completes before the scheduler obtains its predictor. Per-query model selection, physical/live and ordered-count checks remain in their existing prediction owners.

Passing a prediction declaration from a scheduler field would require choosing a model family before the scheduler has that selection. Reusing the geometry validator avoids a second coverage selector or new field. The correction restores the approved A3/D DP4 source path without changing an operator feature, model/cache identity, input generation or pricing formula.

## Verification and continuation

Extend the existing actual P/D operator-curves regression to build request-owner Batch and DummyForwardBatch sources and call `materialize_layer_workload()` before prediction, with both DP2 and DP4. Its existing shared predictors provide the real initialized coverage. Verify padded width, live rows, assignment conservation and downstream per-operator results. Record the DP4 failure on unchanged source, then rerun after the scoped correction. Reuse relevant existing position/coverage/Step curve tests, including legacy geometry rejection. Run a fresh required 77-case fidelity comparison in a clean candidate against the pre-change source; unchanged default numeric results must remain identical.

Consume one ordinary Codex design review before the code edit and one ordinary Standards/Spec review before committing the verified code step. Preserve the current H20032 observer and all accepted normal/model/support results. A corrected H20064 runtime uses a new output generation and the existing exact cache after the code and affected checks pass. It does not rerun normal initialization or the completed standalone numerical/support checks. Actual compatible-input gaps take priority after the source gate is reached. Routing review and clean G/E remain after compatible inputs and complete actual position coverage; `balanced` remains the E2E runner default. The conditional masked-source diagnostic remains unreleased, and D31.10 remains mandatory.

## Authorization and write scope

This is an ordinary in-scope A3/D correction under requirements D31.7, the 2026-10-29 continuation and the 2026-10-31 direct-Codex/review instruction. Core write scope: `frontier/scheduler/utils/layer_workload.py`. The existing runtime regression and task records accompany it. No new interface, schema, configuration, pricing policy, GPU run or gate threshold is proposed.

Status: DESIGN_ACCEPTED. Feynman accepts terminal interpretation and design with no blocking findings; the sole P3 timestamp precision finding is corrected above. The original-core regression reproduces the DP4 scheduler ValueError (1 failed,1 passed;69.84s), and the scoped implementation passes79checks/1existing skip plus fresh77/77 fidelity. Ordinary Standards/Spec reviews have no actionable findings. Review: evidence/d31_scheduler_geometry_20261101_01/design_review01.md.
