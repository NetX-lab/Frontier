# A3/D operator-curves producer and identity review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Record the parent's completed regression05 result (166 passed, 142 skipped) and latest registration/schema/physical-point assertions without rerunning them; review verdict unchanged. |
| 2026-10-29 | Complete one ordinary Codex Standards + Spec review of the uncommitted producer/identity slice, including the parent's latest schema correction, physical-point guard and test updates. The artifact filename follows the requested October 30 checkpoint label. |

**Disposition: Standards — 0 findings. Spec — 0 findings in the assigned slice.** No outstanding source-review blocker was identified. This disposition covers producer/serialization, fixed-width facts and shared registration, unsupported-trainer rejection, and the guard against treating curve rows as physical-point evidence. It does not complete A3/D or admit any new prediction, measurement, dataset, GPU run or runner switch. Parent-reported regression results are recorded below; this static review does not assert full fidelity or GPU acceptance.

## Review basis and scope

Reviewer: Codex, one ordinary review with separate Standards and Spec assessments. No subagents were used, as explicitly requested.

Repository: `/data/ycfeng/Frontier/.worktrees/step5-preview`, branch `feat/step5-preview`. Base and HEAD both resolved to `90f74790608b5cfcf2719784a27cd50ecc7e5076` at the final source check. The comparison was the working-tree diff against that base, rather than an empty committed-only diff:

```bash
git diff --no-ext-diff 90f74790608b5cfcf2719784a27cd50ecc7e5076 -- \
  frontier/moe_load_imbalance.py frontier/moe_routing_runtime.py \
  frontier/profiling/moe/inputs.py frontier/profiling/moe/main.py \
  frontier/profiling/moe/moe_wrapper.py \
  frontier/profiling/collectives/step5_dispatch_probe.py \
  frontier/execution_time_predictor/moe_dataset_training.py \
  frontier/execution_time_predictor/prediction_family_trainers.py \
  frontier/execution_time_predictor/moe_routing_workload.py \
  frontier/training/moe_trainer.py \
  tests/integration/step5_measured_compute_fixture.py \
  tests/unit/test_step5_moe_profiling.py
```

The new, untracked `tests/unit/test_moe_prediction_coverage.py` was read directly in full. The latest version additionally checks that the earlier width's models remain retrievable after the next partition is registered, and that a curve model is rejected by physical-point indexing. The six-line guard and the two source-producer propagation cases were included following the parent's scope update.

`T` below denotes `task_memory/task_2026-10-15_step5_preview_h800`.

| Basis | Inspected evidence |
| --- | --- |
| Standards | User-supplied workspace instructions; root `AGENTS.md:783–801`; `docs/general/module-size-exceptions.md`; code-review skill's smell baseline. No more-specific AGENTS/CLAUDE file was found in the reviewed source tree. |
| Spec | `T/requirements.md:105–193`, especially D31.5, D31.7 and D31.10; `T/plan.md:330–389`; `T/design_2026-10-29_item2b.md:200–418`; authoritative dated follow-up in `T/review_2026-10-29_item2b_coverage.md:139–192`. |
| Producer dependencies | `frontier/profiling/step5/job.py:160–279`, input/cell reconstruction, all three profiling executor paths in `moe/main.py`, and the native `prepare_source`/`prepared_context`/`apply_prepared` boundaries in `moe/fp8_block_experts.py:100–179`. |
| Facts and identities | `moe_dataset_training.py:52–154`; `moe_routing_runtime.py:62–173`; `moe_routing_workload.py:40–66`; `step5.py:521–561`; `profiling_dataframe_loaders.py:624–741`, under `frontier/execution_time_predictor` where applicable. |
| Shared registration | `prediction_family_trainers.py:125–181,260–417,1618–1692,1745–1793`; `prediction_model_registry.py:341–456,515–550,670–727`; shared manager training and family views. |
| Deferred runtime boundary | Existing predictor constructor, `_step5_ffn_model` and public query dependencies were read to identify what this slice does not implement. |

## Standards

**No findings.** The two coverage contracts use one classification table in the existing CPU-safe feature owner. Curve features reuse `MoELoadImbalanceInput`; no parallel estimator framework, routing algorithm, arbitrary correction factor or whole-step price table is introduced.

Serialization is owned by the input/cell types, and affected producer/probe/fixture callers use that serialization. Width and coverage extend existing `row_metadata`, measurement identity, cache hashing and native registry keys. The registry mechanism is unchanged. The rejection and guard additions implement explicit supported-scope boundaries from the approved design.

The changed core modules remain below the repository's 2,000-line soft limit. No actionable documented-standard violation or smell finding was identified in these hunks. Formatting details and pre-existing unrelated code were not elevated into findings.

## Spec

**No findings within the assigned implementation boundary.** Static tracing supports the following conclusions:

- **Absent legacy declaration:** `MoERoutingProfileInput.to_json()` omits the new field when absent; cell serialization delegates to it. File loading, executor reconstruction, dry-run output, the dispatch probe and fixture manifest retain that distinction. Legacy facts retain their original metadata keys; explicit declarations enter the existing identity.
- **Declaration and features:** row validation precedes group/native filtering and rejects incomplete, unknown or row/input-conflicting declarations. Curve width is checked against reconstructed source frames. Gathered features use physical width plus the existing 14 load features; source-count and actual native padding/capacity checks remain in the selection path.
- **Both EP16 assumptions:** input validation permits one selected Step/MoE-TP1 TP8/DP2/EP16 or TP8/DP4/EP32 geometry, requires its complete source-frame count, and final facts/cell-inventory validation uses the selected EP size. Mixed topology lists are rejected. This does not change simulator geometry admission.
- **Fixed-width registration:** coverage and gathered width partition facts and enter metadata for both source-local and gathered operators. Training signatures, the normalized native measurement identity and existing registry distinguish those partitions. The actual producer's retained native source flows through `step5_operator_training_rows`; duration and count models use the same selected context. A name-only result merge does not remove models already stored in the contract registry.
- **Latest corrections:** the post-fit schema call passes explicit coverage through the same classifier. `_step5_model_points` reads the model identity through `PredictionModelRegistry` and rejects curves before accessing retained rows or returning a cached point index. Both unsupported trainers explicitly reject curve declarations before their MoE fitting path; their legacy branch remains available.

Full constructor behavior, query selection and admission are not inferred from these source-level conclusions.

## Validation evidence and limits

This reviewer performed only local source/document reads and Git metadata/diff inspection. No test, profiler, simulation, feature probe, process inspection/control, GPU operation, network read, commit or staging operation was performed.

The parent reported **19 new checks passing across retained runs**, **21 existing padded-feature checks passing**, and **2 actual source-producer propagation checks passing with Torch on CPU**. These are attributed parent results: their raw logs were not inspected or rerun here. The subsequent parent update reports **regression05 completed: 166 passed, 142 skipped**, with the latest shared-registration, schema and physical-point guard assertions passing. These totals are recorded separately, without assuming that checks across runs are disjoint. Skipped cases are not claimed as validated. No new 77/77 result is asserted by this report.

The shared-registration test calls real training and registry methods on a test-constructed manager and covers two widths in one DP2 DECODE/group slice. That is narrower than complete shared-manager initialization, all role/family/topology combinations, both public prediction callers, or native execution. Its rows are explicitly CPU fixtures, not admitted GPU measurements.

Ordered-count hull construction and membership, admission before every exact/RF/cache query, constant-count curve admission, complete runtime binding selection, generic bounds handling, exact empty/source-local query behavior, communication compatibility, and count/merge ownership remain subsequent implementation or admission work. The physical-point guard supplies rejection only. Existing physical audit rows and newly registered curve estimators do not establish that any curve price may be used. Native L2 timing, CV, held-out accuracy, workload coverage and G/E comparisons remain outside this review.

## Review checkpoint and handoff

The bounded check-progress self-check maps this assignment to the approved Item 2b producer/identity step. Source/spec review and the requested report are complete. The parent reports scoped regression completion; final slice verification disposition and subsequent inference/admission work remain with the parent. D1–D7 show no drift in this review window, and S1–S6 reveal no new defect in the assigned review boundary. The earlier approved design and the parent's explicit scope update resolve the sequencing; no additional design round is requested.

Next: the parent archives the existing regression results, records and commits the producer slice after its required verification, then continues the approved count-domain/query/runtime implementation and later measurement admission. Existing E/L2 conclusions and deferred work are not reopened. Only this report was written; source, tests, other-session files and running work were left untouched. Requirements D31 were reread before completion.

Standards: 0 findings, no worst issue. Spec: 0 findings in scope, no worst issue.
