# D31 Item 2b L2 missing-width design review — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Independently review the exact frozen gaps, minimal invocation subsets, measurement boundaries and runtime identities; accept the input design and withhold L2 measurement pending raw linear timing attribution. |

Reviewer: OpenAI Codex, acting as the independent reviewer requested for this design. Scope: `design_2026-10-31_item2b_l2_missing_widths.md`, `evidence/d31_item2b_l2_missing_widths_20261031/`, D31.5/.7/.10 and the current continuation in `plan.md:193–209`. The collected source-timing review supplies the later diagnostic outcome. Its platform and collection conclusions are existing evidence, not independently repeated platform checks.

**Disposition: accept the exact 28-gap mapping and the three minimal input subsets. Withhold execution of all three L2 invocations pending raw linear timing attribution and an evidence-based measurement decision.** The design identifies inputs; it establishes neither a cause nor a justification for unchanged reruns. This hold is specific to L2 and does not block the separately reviewed H20064 native source collection.

## Findings

**F001 — P2: record raw linear attribution as the execution prerequisite.** Locations: design lines 74–85 and 106–111; `diagnostic_coverage.json` fields `review_verdict`, `linear_gap_operator_points_measured` and `limits`; current `plan.md:207`.

The design correctly says that gating cannot qualify linear failures and that it does not authorize execution. However, its diagnostic evidence is a stage02 source-clearance snapshot, and its next step only asks the main agent to consider diagnostic findings and per-row evidence. It does not explicitly require raw linear timing attribution before another L2 measurement. The later collected outcome in `review_2026-10-31_item2b_source_timing.md:16–82` found no consistent event-preparation improvement in both repeats against both baselines. The H20032 all-dummy gating linear also retained 9.485%/11.866% KERNEL_ONLY CV with late single-kernel outliers. That outcome identifies no repair for these linear rows. Neither a same-width gating frame nor qualifying H20064 active gating baselines supplies linear raw timing or releases these invocations.

The minimum correction is an explicit disposition: **raw linear evidence -> bounded timing attribution -> a recorded discriminator and measurement decision**. Faraday should own this prerequisite in the L2 design. Keep the 28 locators and minimal subsets unchanged. If existing raw evidence cannot support attribution, record that limit and propose only the smallest diagnostic that can distinguish a concrete hypothesis; do not convert missing evidence into an unchanged three-invocation retry. The reviewer makes no design, plan or evidence edits.

**F002 — P3, non-blocking: the opening description calls rejected observations “qualified.”** Location: design line 11. All 28 observations are `candidate=false` with `reasons=["cv"]`. Describe them as “previously measured, CV-rejected observations.” Later text, frozen flags and the stop conditions preserve their rejection, so this is an admission-wording defect rather than evidence of an implemented admission error.

No additional measurement-boundary or runtime-identity defect was found in the inspected scope.

## Verified evidence and requirement alignment

The read-only comparison of the completed trainer's 144 recorded queries found exactly 28 failures with `operator != "emb"`; their `(role, method, operator, num_tokens)` set equals `gap_rows.json`. Each joins uniquely to the frozen `l2_candidates01/observations.json`, including the complete observation and its ledger index, and then to the recorded original CSV row. These 28 observations were already measured. All have 20 samples, `candidate=false`, and only the `cv` exclusion; CV ranges from 5.053532% to 142.686849%. Original summaries and typed contracts match the mapped evidence. The three original CSV sizes and SHA-256 values match their collection receipts. The observations occupy 14 method-specific physical rows. All 22 target KERNEL_ONLY observations have actual per-call kernel count 1; the six CUDA_EVENT observations retain no kernel count.

| Existing producer invocation | Token subset | Projected physical rows | Projected observations | Target gaps |
| --- | --- | ---: | ---: | ---: |
| PREFILL / CUDA_EVENT | `[1]` | 2 | 12 | 6 |
| PREFILL / KERNEL_ONLY (`record_function`) | `[1]` | 2 | 12 | 5 |
| DECODE / KERNEL_ONLY (`record_function`) | `[1,2,4,8,40,48]` | 12 | 72 | 17 |
| Total: three invocations in two role packages | | 16 | 96 | 28 |

The target sets are exact: PREFILL CE has `mlp_act`, `mlp_down_proj`, all three `share_expert_*` scopes and `step5_ffn_merge` at width 1. PREFILL KO has both layer norms, `mlp_act`, `share_expert_act` and merge at width 1. DECODE KO has `final_residual` at 1/2/40/48, `input_cast` at 1, both layer norms at 1/2/4/8, and `share_expert_act` at 1/2/4/48. These counts are 6/5/17, not 28 new shapes.

Comparison with the original stage manifests confirmed the invocation arguments differ only in the selected token subset, its corresponding `max_tokens`, and output prefix. The projected rows match the original row construction. Each width emits one TP1 replicated row and one TP8 dense/shared row, explaining the unavoidable 96 observations: 28 targets, eight incidental embeddings and 60 other incidental observations. The proposal remains design-only: staging, submission, execution and admission flags are false. Reducing DECODE to `[1,48]` would leave requested exact observations unmeasured and depend on unqualified interpolation. No extra widths or optional embeddings are justified.

The inspected `LinearOpWrapper.profile`, `GPTModel.forward`, `TimerStatsStore` and `RecordFunctionTracer` preserve the original boundaries. CUDA_EVENT uses inference mode, three warmup forwards and 20 active forwards with one internal repeat each. KERNEL_ONLY uses the original untraced 20-repeat priming forward followed by one traced 20-repeat forward. L2 eviction precedes each internal embedding/block repeat, not each individual operator. Hidden width 4096, dense effective width 13824, shared effective width 1536, separate shared-expert timers, source BF16 precision and the typed normalization/merge contracts are retained. An isolated operator loop or different cache regime would change the experiment.

Source02 frames are original balanced-schedule demand witnesses, not replay provenance for the scalar-width linear producer. Twenty-five gaps have same-width demand in both original H20032/H20064 inventories; `final_residual` 40/48 and `share_expert_act` 48 are H20032-only. DECODE PIECEWISE attention labels at 40/48 do not change the recorded outside-attention linear family from KERNEL_ONLY. This evidence does not establish future position-schedule coverage. The gating diagnostic executes only `moe_gating_linear` and `moe_gating_routing_topk`; none of the 28 linear target points is measured by it.

| Requirement | Review result |
| --- | --- |
| D31.5 | Preserved. All 28 failures remain rejected; actual within-run CV must be <=5%. Independent median agreement is diagnostic. Retain all samples and actual statistics/counts; no clipping, threshold relaxation or cross-method borrowing. |
| D31.7 | Preserved in this review. Reuse completed consumption/source checks and existing owners. No new hash-binding campaign, double review of task scripts, broad tests, training or stage verification is required. F001 calls for the narrow causal evidence needed for the next decision. |
| D31.10 | Preserved. The proposal concerns individual typed operator observations. Whole-step timings, gating traces and source witnesses cannot replace operator CSV prices or prove prediction accuracy. No prices, routing or numerical acceptance are released. |

`runtime_stack_signature` and `runtime_fingerprint` are distinct. `step5_measurement_columns` (`frontier/profiling/common/runtime_identity.py:101–122`) builds the stack signature from declared image and vLLM/Torch/CUDA/Triton/FlashInfer versions. It does not include `profile_generation`. Native shared facts include the generation (`runtime_identity.py:232–238`), and `RuntimeIdentity.fingerprint` hashes those shared facts (`:278–290`). Consequently a fresh generation changes the fingerprint without necessarily changing the stack signature. All 14 original target-row stack signatures match. A read-only recomputation reproduced original decode fingerprint `e17ab1ad97d16162`; replacing only its generation with the proposed decode generation yielded `9ce1de3970e9e023`, with no stack-signature change. This is an identity demonstration, not a claim about a future worker.

The generic linear/stage-boundary selector (`frontier/execution_time_predictor/step5.py:674–704`) checks measurement method, model profile, quantization signature, source precision, runtime stack and evidence kind. It does not require equal native shared generations or fingerprints in that branch. The stricter `operator_facts` MoE branch must not be applied to generic L2 by analogy. Preserve fresh, honest native facts and the actual new fingerprint; do not manufacture an incompatible-input blocker from generation alone or copy an old identity to avoid it. Matching stack versions alone also does not prove future inputs compatible. The old merged04 base's recorded stack mismatch is a separate real exclusion. Later integration remains subject to unchanged selection rules and its separate cache/publication decision.

## Minimum route and review limits

1. Faraday completes the L2 raw-evidence/design slice first. Use only exact original linear trace members and their row/scope/sample binding, if available, to inspect the relevant kernel durations, launch/eviction ordering and timer endpoints. Original CUDA_EVENT sample arrays were not persisted, so original event outliers cannot be reconstructed from summaries. The two exact local linear trace directories are absent in the mapping snapshot; predicted cloud directories are recovery references, with neither existence nor row binding verified here. The six retained gating records cannot substitute for linear samples. State which attribution is possible and which remains unsupported.
2. Before any new L2 measurement, record the suspected cause, the evidence needed to distinguish it, and the outcome that would justify the next action. If original evidence is insufficient, the next proposal is a minimal diagnostic with that discriminator, using the original operator/timer/L2 boundaries and honest fresh identities. The three subsets above define the eventual minimum exact inputs; they are not a released retry queue. Persistent CV failures remain unresolved inputs.
3. Main continues the separately reviewed new H20064 native collection while Parfit owns H20032 gating-trace attribution. Those two scopes and Faraday's L2 scope remain independent. Later L2 admission, compatible integration and consumed-shape readiness follow only their own evidence; this review launches none of them.

Verification was limited to read-only standard-library JSON/CSV/SHA-256 comparisons and targeted source inspection. The frozen-gap comparison used a 60-second timeout and a 30 GiB virtual-memory limit; no Frontier module or producer was executed. Completed fits, queries, runtime checks and the collected gating outcome were reused. Source demand membership was checked against retained mapping evidence; native/source inventories, raw cloud traces, workers and future schedule coverage were not re-executed or inspected. No tests, training, platform operation, SSH, cleanup, core edit or Git commit occurred.

The bounded check-progress self-check found the requested mapping/boundary/identity review complete and this report the remaining deliverable. D1–D7 are clear for this review: the necessary reads advance the review, with no retry, tooling extension, parallel-work takeover or added scope. Within the inspected design slice, S1/S5 identify the missing raw-linear execution prerequisite and the clearance-only diagnostic snapshot described in F001; S2–S4/S6 show no additional concrete defect. The route correction is the explicit prerequisite above, for the L2 owner to record without remapping or restarting completed checks. No broader task checkpoint is inferred.

Only this file is written: `task_memory/task_2026-10-15_step5_preview_h800/review_2026-10-31_item2b_l2_missing_widths.md`. Main task records, the design and evidence remain unchanged by this reviewer.
