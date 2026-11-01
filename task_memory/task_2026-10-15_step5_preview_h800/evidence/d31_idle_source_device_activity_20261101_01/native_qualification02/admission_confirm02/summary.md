# Native PREFILL Candidate Numerical Admission Confirmation

## Modification History
| Date | Change |
| --- | --- |
| 2026-11-01 | Independently confirm both native02 candidate packages under unchanged D31/D31.11 policy, with explicit evaluation and downstream limits. |

Task ID: `D31.11a-native-admission-confirm02`.

## Decision

**H20032: CONFIRM. H20064: CONFIRM. Combined dataset/model eligibility: CONFIRM.**

Admit each package's measured training data and seven duration models with seven paired count models, only within the retained native PREFILL CUDA_EVENT binding and measured support. This is an analyzer recommendation for candidate numerical admission. It is not a pricing publication, runtime release, routing switch, whole-ticket completion, or clean G/E acceptance.

No candidate-output change, threshold change, new measurement wave, fit, or prerequisite rerun is required for this admission. The limitations already recorded by both authors must accompany downstream use.

## Governing policy and evidence

- Parent `requirements.md:110–117,193–197`: CV <= 5% OR exactly one kernel AND median < 0.010 ms AND exact std <= 0.001 ms. CV is std/mean; 20 samples are retained. An independent second median is diagnostic, not an admission prerequisite.
- Parent `requirements.md:221–228`: D31.10 requires operator-based prediction; no real-run whole-step time table is permitted for prediction.
- Parent `plan.md:243–245` and `tickets/10-full-path-compute-profiles.md:29,65`: candidate admission precedes complete actual position coverage, routing review, and clean G/E. Successful CSV admission alone does not establish full-path coverage.
- Accepted source is the supplied clean `step5-d31-11a-verify` commit `604385e0447c5d8bbe177ca941439f8b5b8b9a93`, with clean initialized collective-sim `3dac53c`; the already accepted 345/36,77/77,519/519 and provenance checks were not repeated. No cleanliness claim is made about the main worktree.
- Accepted source `frontier/execution_time_predictor/step5_moe_pricing.py:17–21,24–46`: only configured PREFILL/CUDA_EVENT/ep_agnostic/live-zero rows select own-scope device activity, including copies. Other rows select event median. Raw fields survive target materialization.
- Accepted source `tests/integration/step5_pd/moe_curve_analysis.py:81–129`: exact selected/raw statistics, sample counts and quality branches remain separate.
- Accepted source `frontier/execution_time_predictor/prediction_family_trainers.py:1663–1675,1697–1708`: binder targets/features and duration/count support are retained; the existing warm pair writer can reserialize duration pickles.

All paths below are relative to `../`, except the explicitly named parent task/source paths.

## Observed numerical eligibility

| Check | H20032 | H20064 |
| --- | --- | --- |
| Training physical frames | 36/36 jointly qualified | 72/72 jointly qualified |
| Training applicable observations | 42/42 qualified | 84/84 qualified |
| Retained heldout observations | 84 | 168 |
| Supported heldout queries | 84/84 | 168/168 |
| Qualified heldout observations | 84/84 | 167/168 |
| Jointly qualified heldout frames | 72/72 | 143/144 |
| Qualified maximum relative error | 6.703928356% | 4.569892473% |
| Predicted count mismatches | 0 | 0 |
| Duration/count models | 7 + 7 | 7 + 7 |
| Training/heldout overlap or promotion | 0 | 0 |
| Former idle-source support | 5/5 unique width-6129 keys | 60/60 saved queries, 5 unique width-6131 keys |

H20032's three R2-only rows are idle gating heldouts: median 3.072 us and exact std 0.260013–0.283022 us. H20064 has one training and five heldout R2-only idle gates, with maximum exact std 0.380686942 us. These satisfy the approved single-kernel rule; high CV on these small rows does not create a new exception.

Decisive author evidence: H20032 `test_report_2026-11-01_d31_11a_h20032_native_qualification02.md:18–64,66–80`, `observation_audit02.json`, `schema_audit02.json`, `candidate_audit02.json`; H20064 `test_report_2026-11-01_h20064_native_qualification02.md:15–60,62–72,99–104`, `exact_quality_branches02.json`, `heldout_frame_admission02.json`, `export_identity02.json`, `cache_copy_state02.json` and `cache_identity02.json`.

## Rejected H20064 active heldout

`h200_64_prefill_00004_heldout_original / 88-90 / source_local / lane 3 / moe_gating_routing_topk` remains quality-rejected. Its raw-event median is 0.04713600128889084 ms, exact std 0.006346069147219129 ms, CV 0.13066789306923968, and kernel count 12. Both admission alternatives fail.

The query is supported by qualified training data, and its saved prediction is 0.045104000717401505 ms (absolute error 0.002032000571489334 ms; relative error 4.310931169%). That prediction does not rehabilitate its rejected measurement. Retain the row, its raw statistics and verdict; exclude it from qualified-accuracy claims and never promote it to training. The associated heldout physical frame is jointly rejected, while the other admitted operator observation in that frame keeps its individual verdict.

Inference: this is an explicitly recorded evaluation-quality limit, not a failure of the qualified training frames or a missing model-support key. Existing D31 policy does not require every heldout measurement to qualify before admitting valid training data.

## Unmeasured same-physical active gates

Both packages measure idle `(physical=1, live=0)` and active `(6128,6128)`, not active `(1,1)`. The latter is explicitly rejected by both gate models: `MoE source-local curve requires an exact physical/live measured key` (`moe_operator_curves.py:149–151`). This is a negative isolation check, not a native live/idle numerical comparison at the same physical width.

Do not reuse idle prices for `(1,1)`, claim that key was measured, or demand speculative support for a workload not demonstrated to require it. An actual downstream required query outside support blocks that query/run; it does not retroactively invalidate the admitted measured training package.

## Independent verification and preserved limits

`verify_saved_artifacts02.py` reads saved tables only. Final `verification05.json` is PASS: all 378 applicable observation verdicts match exact selected/raw CSV fields and policy; both 123-column training exports equal their raw sources; 324 retained native receipts each have 20 samples; all heldout rows, predictions, count identities and training/heldout separation are preserved. The final current hashes additionally match H20032's seven duration audit records and H20064's fourteen duration/count audit records. All 78 files in the author-owned evidence directories are unchanged before/after the successful verification.

The verification loads no pickle and executes no estimator, analyzer, exporter, consumer, trainer, initializer, simulator or fidelity suite. Saved estimator/support state checks are consumed from the completed author audits. Initial auxiliary-reader failures are retained and diagnosed in the test report; they concern optional metadata layouts, not candidate eligibility. No source/cache mutation, delegation, commit, GPU/platform/cloud/SSH/network access occurred.

Native integrity and cloud retention rely on the supplied local primary receipt `../../gpu_ops02/native_receipt_verification02.json:1–15` and parent `progress.md:349`; cloud traces were not fetched or replayed here. Same-pass diagnostic prices and KERNEL_ONLY donor prices were not used.

## Required next action

Primary may record numerical candidate admission with the table and exclusions above, then continue the existing actual position coverage work. Complete current workload coverage, routing acceptance and clean G/E must be decided from their own fresh downstream evidence. Neither the five former keys nor local heldout errors below 10% prove any of those gates.

There is no residual prerequisite identified that blocks the scoped candidate admission. The author-owned case outputs and parent requirements/plan/progress remain untouched by this subtask.
