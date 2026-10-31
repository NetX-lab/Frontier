# D31 Item 2b: gate projection features follow the executed matrix

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Synchronize completed candidate numerical/state reviews and fidelity; preserve the two original support runs. |
| 2026-10-31 | Record the reviewed physical-gate implementation and pending real candidate/fidelity verification. |
| 2026-10-31 | Propose a source-backed gate feature correction for independent design review; implementation and numerical admission remain pending. |

## Problem and evidence

The Step position dataset currently assigns every source-local operator the features `num_tokens` and `live_routing_token_count`. The exact support check therefore rejects a gate projection at a measured physical matrix size when that particular live count has no qualified observation. The completed width64 support run has 1,739 such failures: FP8 layer group `3-87`, physical16/live15 (1,146 queries), and BF16 group `88-90`, physical16/live11 (593 queries). Their sole training observations have CV 5.889537% and 7.385513%; both remain excluded.

The frozen producer calls `GateLinear` on the full physical hidden-state tensor before routing receives padding or positions. The installed native dispatcher accepts the hidden states and weights; its shape/dtype/backend branches do not accept live count. Native `Step5MoE.forward` also performs the gate projection before masked routing. The source inspection binds fourteen retained files/inputs to the actual installed/staged generation. Details and exact paths are in `/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/gating_feature_analysis01/report.md` and `diagnostic.json`.

At fixed physical16, the maximum observed cross-live train/heldout median differences among jointly qualified observations are 2.470730% (FP8 group) and 2.528090% (BF16 group). These are descriptive comparisons of correlated observations, not an equivalence test. FP8 live15 has two jointly qualified heldout observations; BF16 live11 has none. There is no global all-dummy observation in this width64 slice. Kernel count is one in all 288 retained gate observations. These facts support a matrix-workload hypothesis, not measured accuracy at every live count or context.

## Proposed behavior

Use physical `num_tokens` as the feature of the Step position gate projection. Preserve physical/live features for routing and input quantization. Keep the selected native binding, measurement family, role, routed layer contract, gating runtime context and gathered width as existing model partition identities. Do not combine FP8/BF16 layer groups, measurement generations, PREFILL/DECODE contexts or widths.

This is an operator feature correction: a reached gate invocation multiplies the physical matrix regardless of how many resulting routing entries will later be masked. It changes neither the scheduler's decision to execute a forward nor source-frame construction, dummy generation, routing counts, expert loads or collective inputs. Source-empty observations are not evidence about whether a global all-dummy forward is reached. Preserve the existing execution boundary; this change makes no new claim about it.

Place the source-local feature classification beside the existing MoE feature schemas and use it from training and query construction. Prefer the existing operator classification if it expresses projection versus routed source work; otherwise use one explicit operator-to-feature table, without changing the public OperatorSpec/config schema. Every source-local caller must use that same classification. Do not add a new model, selector, fallback or configuration option.

The existing production manager must fit both duration and kernel count from the unchanged jointly qualified input files. Its existing exact-feature reduction handles repeated qualified observations at the selected physical key. No hand-written average, measured whole-step price, CV override or old model relabeling is permitted.

Pre-implementation inspection found that the current cache cannot distinguish this change automatically: `_fit_single_model` hashes the full unchanged frame, config, selected layer and measurement identity, without `feature_cols`. The Step MoE measurement identity also lacks feature columns. A gate feature change alone can therefore load the old two-feature estimator. Bind the new gate feature columns explicitly through the existing Step training identity, following its existing attention feature identity convention; preserve non-gate and legacy/default identities. Verify a different duration/count cache identity with an actual small fit. Do not alter the general hash mechanism or relabel an existing estimator. The new prediction feature field must be distinguished from the original observation identity when evaluating frozen heldout values: compare every original physical/source field exactly, then separately validate the expected candidate feature schema. Missing or conflicting original fields remain unpaired, never silently dropped.

Source-local support still requires an exact measured feature key within the selected partition. For the gate that key becomes physical rows. Routing and quantization still require both physical and live rows. Unknown physical sizes, missing native partitions and mismatched model identities remain rejected. Original CV-rejected observations and all heldout observations remain outside training, even if a new model can predict their geometry.

## Implementation boundary and order

1. Obtain one independent Codex design review of this evidence and exact proposal. In particular, distinguish a justified predictive feature from a promise of numerical equivalence at every missing live count. Do not create a new per-live qualification campaign.
2. If accepted, change the shared source-local feature selection, Step position training/feature identity and runtime query construction, plus the task's finite evaluation/support callers. The expected core files are `moe_load_imbalance.py`, `execution_time_predictor/moe_dataset_training.py`, `execution_time_predictor/moe_routing_workload.py`, `execution_time_predictor/step5.py`, and the active curve query builder in `execution_time_predictor/step5_moe_curves.py`. The chosen classification may reduce this list. No changes to the large shared trainer or general cache registry are intended.
3. Continue both already-running qualified fits against frozen core `359e142a`; do not stop, restart or silently change their source. Their results establish the unchanged-feature comparison. A later candidate uses a separate clean worktree and fresh output/cache, retaining these original results.
4. Fit only the affected gate models with the normal manager after implementation checks. Preserve all original numerical outcomes, including unsupported or quality-rejected ones, in the comparison. Unchanged operator models retain their selected generation and cache identities.

## Verification and acceptance

- Exercise the production fact binding and runtime query path for FP8/BF16 groups, active and local-empty source frames. Gate features contain physical rows; routing/quantization retain live rows. Native context, role, width and layer identity remain unchanged.
- Use a production-manager fit to show different gate cache identity and unchanged non-gate identity for identical qualified inputs. The gate must reject an unmeasured physical size and a mismatched width/native identity. Routing must continue rejecting an unmeasured live key. Measured kernel-count consistency checks remain active.
- Reuse the frozen heldout actual/quality rows; do not collect or promote heldout training observations. Report actual, predicted, absolute and relative error for every evaluable row, and retain every missing/unpaired/rejected outcome. Qualified, supported gate predictions must remain within the existing 10% numerical comparison threshold, with zero kernel-count mismatches. Missing BF16 live11 direct accuracy and global all-dummy evidence remain explicit limitations even if support improves.
- Run affected regressions, one ordinary code review, and the required default fidelity matrix: 77/77 identical metrics and unchanged cache names for unaffected default paths. Use the established bounded runtime and pytest scratch conventions. Do not rerun checks for the already-completed core359e142a baseline.
- Recheck affected support only after the new gate models are verified, recording complete-group changes as well as query counts. This step cannot admit the routing switch on its own. Compatible inputs, actual position-priced schedule coverage and routing review still precede clean G/E; the final D31 gate is unchanged.

## Current disposition

DESIGN_ACCEPTED by independent Codex/Ohm. The reviewed implementation is integrated as `cabcff41` with the shared feature classification, explicit gate cache identity and both runtime query builders. The strict original-observation/candidate-schema evaluation boundary and seeded unchanged-cache reuse are verified by the retained CPU checks. The ordinary code review reports zero actionable findings. All six real candidate numerical/state reviews are complete (2,205/2,219 qualified/supported outcomes, maximum error 7.347796%, zero kernel-count mismatch); the fresh candidate fidelity is 77/77 identical with 519/519 cache names. Only 39 gate partitions are fitted anew and all 99 unchanged estimator/source states match. Both original support02 runs and full saved-result review are complete. All complete groups remain unchanged; lost routing/quantization keys trace to qualified whole-frame exclusions, and19/10 missing demand keys remain. Exact-config production initialization continues separately; no finite fit, baseline or support replay is restarted. This verified numerical and code milestone does not admit routing or G/E. Missing direct accuracy and closed measurement restrictions remain explicit.
