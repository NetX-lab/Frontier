# A3/D operator coverage design review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Confirm the fixed-width training/registration owner clarification and correct F3 scope-decision attribution; design verdict unchanged. |
| 2026-10-29 | Follow-up: approve the revised ordered-count operator-curves design for the explicit D31 shared-manager scope; record the two final bounds/serialization clarifications and preserve the initial findings as historical. |
| 2026-10-29 | Review the new exact operator-feature proposal against the producer, training, selection, prediction and communication paths; incorporate the lead's CPU witnesses and compare the subsequent, unapproved operator-curves alternative. |

**Current disposition — 2026-10-29 follow-up:** the revised `operator_curves` design is approved for the stated D31 shared-manager implementation scope. No remaining design blocker was identified. The dated follow-up at the end of this file is authoritative for the revised design; the initial review below is retained as historical evidence. Implementation and measurement acceptance remain pending.

## Initial disposition and boundary — historical (2026-10-29)

**Changes required. The exact-vector proposal is not sufficient for A3/D acceptance.** A small coverage declaration can travel through the existing measurement identity without changing the registry key mechanism. Exact operator keys can support reuse at different absolute positions without fabricating native receipts. That establishes a bounded lookup capability, however, not the arbitrary covered-load inference required by Item 2b. Neither the available input inventory nor the proposed acceptance demonstrates that this capability can run the canonical DP2/DP4 workload. Conservatively rejecting missing keys does not complete A3/D.

**Recommend replacing the unimplemented exact-vector proposal with the lead's `operator_curves` alternative, subject to the conditions below.** Keep `physical_point` intact. Use actual source counts, the existing load model plus explicit physical width, measured implementation partitions and joint convex-hull admission. This is a larger change than propagating a metadata field. This review recommends the design direction; it does not approve its implementation, profiling, new prices, or a runner switch. The lead explicitly states that the alternative has not been added to the draft or approved.

This is a new bounded ordinary Codex design review of the section “A3/D coverage proposal for ordinary review (2026-10-29).” It does not reopen the completed E/L2 review, Item 5 campaigns or Item 4 decisions. Source baseline: `c6526b391c0d9911858570efebf12af2cdb12a37`; documentation HEAD: `45ff283067620b3ffd496d575af7c10c9d7d2250`; the reviewed proposal is also present in the lead's uncommitted design edit. Original G/E w02 PIDs `978278`/`978280` are protected by the assignment; no process inspection or control was performed.

## Sources

Paths below are relative to the repository unless absolute. `T` denotes `task_memory/task_2026-10-15_step5_preview_h800`.

| Source | Inspected material and relevance |
| --- | --- |
| S1 — Requirements | `T/requirements.md:107–193`, especially D31.1, .5, .7, .9 and .10; `T/plan.md:164–194,292–376`; `T/progress.md:249–265`. A3/D must support source-driven expert loads and native routing operators in the canonical comparisons, without whole-step pricing. |
| S2 — Design and prior boundary | `T/design_2026-10-29_item2b.md:128–334`; `T/review_2026-10-29_item2b.md:75–118`. The preceding design requires arbitrary in-range positions and DP2/DP4, while the new subsection proposes exact keys and explicitly leaves canonical acceptance open. |
| S3 — Producer inputs | `frontier/profiling/step5/job.py:160–280`; `frontier/profiling/common/step5_job.py:105–138`; `frontier/profiling/moe/inputs.py:41–123`; `frontier/profiling/moe/main.py:537–550,1007–1051`; `frontier/profiling/moe/moe_wrapper.py:932–1018`. |
| S4 — Native scope and feature admission | `frontier/profiling/moe/fp8_block_experts.py:100–180`; `frontier/moe_load_imbalance.py:11–85`; `frontier/moe_routing_runtime.py:62–142`; `frontier/execution_time_predictor/moe_routing_workload.py:40–66`; `frontier/execution_time_predictor/step5_cost.py:51–109`. |
| S5 — Training and registry | `frontier/execution_time_predictor/moe_dataset_training.py:52–127,363–437,584–630`; `prediction_family_trainers.py:125–190,381–412,1615–1685`; `prediction_model_registry.py:341–456,515–557,670–691`; `step5.py:502–538`, under the same predictor directory. |
| S6 — Lifecycle and public prediction | `frontier/execution_time_predictor/sklearn_execution_time_predictor.py:456–482,593–698`; `sklearn_moe_execution_time_predictor.py:108–255,571–625,693–706,1158–1224`; `moe_routing_workload.py:136–242,748–779`, under the same directory. |
| S7 — Communication and count ownership | `frontier/execution_time_predictor/moe_operator_times.py:78–155,361–399`; `kernel_gap.py:157–207`; `frontier/entities/execution_time.py:535–573`; `frontier/cc_backend/base_cc_backend.py:108–122`; `frontier/cc_backend/backends/measured_cc_backend.py:243–259`; `frontier/profiling/collectives/vllm_forward_collectives.py:67–79`. |
| S8 — Lead's CPU evidence | `/data/ycfeng/tmp/d31_item2b_coverage_20261029/source_features.json`, timestamp `2026-10-29T14:44:38.999133+00:00`, Python 3.10.6; accompanying `inspect_source_features.py`, read but not executed. The lead's follow-up supplies the inventory limitation and proposed `operator_curves` alternative. |
| S9 — Standalone training boundary | `frontier/training/moe_trainer.py:191–281,340–384`. This separate CLI trainer does not implement the selected native-scope training path. It must not be confused with predictor construction using `model_manager=None`. |

## Standards assessment

The proposed discriminator, source-count reuse, separate operator prices, retained native admission and prohibition on fabricated collective costs follow D31.10 and the repository's ownership rules. The registry already includes normalized `selected_native_metadata` in native keys; adding a contract entry does not require a replacement registry, backend-name heuristic or public estimator flag (S4–S5).

Two implementation constraints are material. Keep coverage classification/feature selection in the existing CPU-safe owner, and reuse one model-selection path for all supported construction modes. Do not add an exact-feature branch merely as an intermediate prerequisite if the chosen deliverable needs curves. It would add a separately maintained capability without resolving the acceptance blocker. No cosmetic findings or broad refactor are requested.

## Spec findings

### F1 — P1: exact-vector coverage does not establish the required useful domain

The proposal promises exact observed joint keys, with unknown combinations rejected. Its closing acceptance is “truthful operator coverage” with unchanged defaults, while the preceding A3/D requirements demand arbitrary in-range positions, actual P/D loads, DP2/DP4 and covered empty launches (S2). This is an explicit capability reduction, not evidence that the original requirement is satisfied.

The lead's CPU evidence establishes the following limited facts; this review did not recompute them:

| Fact | DP2 / EP16 | DP4 / EP32 |
| --- | --- | --- |
| Position-count period | 44 | 44 |
| Different gathered physical widths aliased by the existing 14 features | 32 and 48 | 64 and 96 |
| Constructed ordered-count permutation also aliased by the 14 features | Yes | Yes |
| Domain-valid local count vectors at 128 global decode requests, using the reported maximum residue-bin count | At least 12,082,785, with 4 bins | At least 366,145, with 3 bins |

These are **not counts of schedules proven reachable on the canonical trace**, and do not establish that an exact campaign for that trace must have millions of cells. They do rule out treating period 44 as 44 cheap load cases or claiming inexpensive exhaustive coverage of valid positions. Width, group, measurement family and implementation multiplicity are not included in those vector counts.

The retained curve stage ledger lacks explicit request contexts and DP physical shape. Consequently it cannot supply the complete source-key census required by the draft. Adding 44 to positions verifies periodic count reuse, but creates no new load combination; such a passing probe would not validate A3's inference capability.

**Correction:** do not mark A3/D done or enable `position_cyclic` on the strength of an exact-key smoke. Keep exact-key reuse only if deliberately authorized as a bounded capability with a known input set. For A3/D, prefer the curve alternative below. Do not launch an exhaustive exact-vector campaign to discover whether it is affordable.

### F2 — P1: the field and DP4 inputs do not yet have a complete producer path

The actual path is `describe_p0_profiles` / `stage_p0_profiles` → staged `moe_inputs.json` → `read_routing_profile_inputs` → serialized `MoERoutingProfileCell` → `_profile_position_cell` → output validation → operator facts (S3).

A declaration in the plan/manifest alone does not reach the current cell: `read_routing_profile_inputs` constructs only input ID, source frames and gathered width. `routing_profile_cell` reconstructs the dataclasses from their serialized fields. `_profile_position_cell` emits a fixed row mapping. Both serialization boundaries must retain the chosen declaration; attaching it only after profiling would not demonstrate which contract the producer selected.

There are also two independent EP16 assumptions: `_routing_inputs_for_model` requires exactly MoE-TP1/EP16 and two source frames; final output validation constructs a replica with EP16 and calls `_position_profile_cases(...,16)`. Its uniqueness key omits topology. Simply admitting `[16,32]` would make source-local cell keys collide if both topologies shared one output/input identity. The scheduler-side scope guard is separate again (`moe_routing_policy.py:194`).

**Smallest correction:** pass the single declared contract through the existing immutable input/cell serialization and copy it into each measured row; validate absence/partial/unknown/conflicting declarations before filtering. Derive producer validation from each selected topology. Prefer separate DP2 and DP4 role packages using the existing staging path, so one output has one geometry; this avoids inventing a combined-topology output contract. Keep actual source/image checks and per-row receipts. No native qualification campaign is needed.

### F3 — P1: “shared and independent training” requires more than post-parent binding

Moving backend binding until after the parent constructor returns is correct for the shared-manager path. The parent attaches or trains family models and registers file metadata before returning. But in independent mode it deliberately leaves `_model_manager=None` (S6).

Independent `_train_moe_models` recursively trains each native/group partition and combines results with `models.update(...)`; each inner result is stored as `models[name]`. Multiple routed groups or implementations therefore overwrite one another under the same operator name. `_step5_ffn_model` and `_step5_position_queries` subsequently dereference `_model_manager`. Metadata propagation does not fix either failure. In contrast, shared `_train_single_model` calls `_store_model_precision`, retaining native identities in the existing registry (S5).

**Correction:** name the owner that preserves and selects every independently trained native binding. Reuse the existing registry semantics/model lookup, retaining the full typed/precision/native identity before any name-only merge, and use that owner for coverage resolution and queries in both modes. Do not silently restrict independent mode to the last trained group. If that support is excluded, the design must explicitly narrow its claim; this is not currently the stated proposal.

At construction, resolve the selected coverage across all required family/group/operator pairs from those registered models, then bind the exact collective input only for `physical_point`. Keep the historical exact geometry and binding checks. The new D31 branch must validate its configured communication capability separately. The standalone `frontier.training.MoETrainer` still enumerates legacy operators/features (S9); no standalone native-coverage support should be claimed without separately addressing that path.

### F4 — P1: native binding selection and legacy identity equality need a concrete contract

The existing registry is suitable storage but is not a feature-coverage selector. `_get_family_model` requires explicit `native_source` when native candidates exist and compares each requested binding field by equality. `_step5_ffn_model` currently reconstructs `selected_native_metadata` from only `moe_layer_ids` and `native_binding`, deriving source identity through point `native_facts`. Adding a coverage field to the stored mapping makes that reconstructed mapping unequal. Passing only invariant `native_context` instead fails the explicit-source requirement (S5–S6).

Selection also has to be coherent across operators. `prepared_context` calls the native implementation selector on the **gathered** activation shape. The producer then stamps that context on source-local rows as well as gathered rows. The same source physical/live pair can occur with a different gathered width and selected expert implementation. Independently demanding one implementation per source-local key can reject otherwise usable rows; independently choosing each operator can assemble incompatible preparation and experts (S3–S4). This is a reachable structural case, not an observed collision count for the lead's pending campaign.

**Correction:** resolve the gathered expert binding first within the actual role, family, routed group, precision and physical width; require uniqueness in that supported partition. Constrain source preparation/router selection to its compatible native binding and gating context, then check the source physical/live coverage. Pass the selected model's complete normalized binding, including real recorded native source and complete selected metadata, to the existing lookup. Recorded provenance identifies a model; it must not be presented as a new point receipt.

Treat an absent legacy declaration as `physical_point` when interpreting coverage, without rewriting old identity mappings/cache keys. Explicit declarations must participate in complete selector equality. Filter candidate models by the chosen coverage before the legacy source-frame lookup; do not let a feature model's retained audit rows masquerade as exact coverage. Preserve exact source-frame/native-padding/collective checks and exact local-linear behavior on that branch.

### F5 — P1 admission condition: D31 communication must match the selected native operands

Physical row-vector equality is necessary but insufficient. `_predict_dp_dispatch_combine_times` determines dispatch bytes from routed weight precision: FP8 sends quantized activation plus scales, BF16 sends unquantized activation. Native preparation exposes `quant_dtype`, `defer_input_quant`, source/gathered layouts and applicable operators. Those must agree with that payload before sharing D31 communication (S4, S7). This review has not observed an actual payload mismatch in an accepted H200 source-position dataset; that dataset has not been established here.

**Correction:** at model binding, compare the actual invariant dtype/column/quantization contract with `step5_dispatch_row`, including IDs, weights and scales, and require the configured `allgather_reducescatter` semantics and backend coverage for the graph mode/topology. Reject incompatible selections instead of pricing their communication with the weight-precision assumption. At runtime also require the exact source physical-row vector. Reuse normal routed/shared TP pricing. Return ordinary communication times under existing phase names, with no invented `CollectivePlanCost`; its presence suppresses ordinary collective kernel gaps.

### F6 — P1 acceptance condition: paired models and truthful evidence must reach public accounting

The existing duration query records counts through `KernelGapPricing._record_kernel_count`; gap aggregation consumes those counts by operator name. A new branch that directly calls `model.predict` and returns scalars can bypass this owner even if the fitted count model is correct. `_get_execution_time_internal` copies FFN costs, while public `predict_moe_layer_time` uses `physical_frame` truthiness to decide whether to add merge again (S6–S7).

**Correction:** keep queries inside the existing count-recording owner, including cache hits. Decide whether merge is already owned from the actual assembled operator set, rather than inventing physical evidence or relying on an empty diagnostic field. Attach truthful selected operator costs to both public return paths. Query source-local norms/shared/merge with the source width and their existing linear contracts; do not apply the global position-only exact predicate to them in the curve branch. Price source preparation once, use gathered `apply_prepared` once, and inherit E's existing inclusive-scope shuffle omission without reopening E.

Exact source-feature keys still do not prove identical native execution at every history with those keys. `apply_prepared` consumes full ordered IDs/weights and finalization work, whereas even the ordered local-count vector omits token order, mask placement and remote-ID arrangement (S4). Equal-key and same-statistics source variants are useful model-validation cases, not fabricated source receipts. This does not reinstate independent-second-median agreement as a D31.5 admission gate.

## Comparison and smallest workable inference recommendation

| Question | Draft `operator_features` exact vectors | Lead's unapproved `operator_curves` alternative |
| --- | --- | --- |
| Different absolute positions, identical operator keys | Supported after the implementation gaps above are fixed | Supported |
| New valid expert-load combination | Rejected unless that full vector was measured | Estimated when its joint feature vector is inside the admitted measured hull |
| Physical padding width | Correctly retained in the key | Exact partition boundary; no extrapolation across widths |
| Implementation/source scope | Requires coherent selected bindings | Same requirement; unique measured binding per selected width/role/family/group |
| Domain cost | Potentially enormous; no complete canonical census currently available | Avoids full-vector enumeration, but useful hull coverage is still unproven |
| Evidence | Exact measured-feature lookup, never exact native history | Estimated operator costs from measured rows, never physical/collective proofs |
| A3/D disposition today | Insufficient; bounded capability only | Preferred design direction, conditional on useful coverage and validation |

The smallest credible route is to revise the still-unimplemented proposal around **two contracts, `physical_point` and `operator_curves`**, rather than shipping a third exact-vector branch first. Keep the existing staged producer, load-feature builder, RF models, identity registry and assembly. Add only the measured-domain behavior those owners lack:

1. **Explicit partitions and useful hull membership.** Use physical width plus existing load statistics, with exact role/family/routed-group/native-source/implementation partitions. Derive load statistics from validated source counts at training and runtime. Gathered width is exact, including separate measured widths for empty launches. Hull membership means there exist nonnegative weights summing to one whose weighted measured feature vectors equal the query; independent coordinate bounds are insufficient. Check membership before both fresh prediction and cached lookup. Constants, affine dependencies and numeric scaling need a consistent membership implementation; a full-dimensional hull algorithm cannot simply assume all 14 statistics are independent.
2. **A hull must demonstrate inference, not merely conservatism.** CV, entropy, Gini and ratios are nonlinear functions of loads. Physically valid unseen vectors may lie outside a hull even when their underlying counts appear “between” measured cases. Before approving the larger curve-domain implementation/campaign, show source-valid, non-exact load queries that the proposed partition admits and report coverage of the intended workload inputs. A period-44 shift of identical features is insufficient. If the full-statistic hull degenerates to near-exact membership, revise the feature/domain choice with evidence; do not enlarge it to a rectangle or silently project away features. The current ledger limitation remains, so neither alternative has a complete canonical coverage proof.
3. **Integral counts in the same measured scope.** Preserve duration/count measurement identity, feature ordering, targets and paired training rows. Inside-hull RF evaluation does not guarantee integral counts when observations have different launch counts. Prefer measured partitions with a constant positive kernel count; the existing paired count model then has a constant target. Otherwise identify the actual native branch condition and partition accordingly. Do not round a fractional forest output or use an interpolated count as a native launch count. Keep exact measured duration/count keys for empty local-expert and all-dummy launches; they are not inferred from active rows.
4. **Retain receipts without requiring them at new points.** Every training row must still pass typed dimensions, source-derived local counts, actual native padding/capacity/layout and prepared-scope validation. Hull admission grants an estimate under the selected measured contract; it does not produce `native_padding`, installed-source observations or collective plans for that query. Source-local physical/live queries may retain exact measured pairs if their finite domain is covered; if interpolated, apply the same declared joint-domain and count rules. Do not relabel merged04's standard-top-k/full-apply rows as new position/prepared measurements.
5. **Validate model usefulness before the runner switch.** After the already reviewed L2 work, use the existing producer for focused source-position cells and held-out source-valid loads, including masked, empty and same-statistics/permuted cases. Repeated observations must satisfy D31.5 CV ≤5%; log the independent second median diagnostically. Report operator estimation errors and coverage separately from that repeatability check. Convex-hull membership is an input-support condition, not an accuracy guarantee or proof of permutation invariance. Required later checks must cover both public callers, independent/shared construction, legacy exact behavior, count/merge ownership and 77/77 default fidelity. Full G/E and the final 10% gate remain separate obligations.

These conditions are a focused change to the proposed inference contract. They do not require another routing algorithm, whole-step tables, generic calibration factors, host-delay changes or new collective campaigns. They also do not prove that the alternative can cover all domain-valid position combinations cheaply. If useful covered-load inference cannot be demonstrated, keep A3/D open and explain the missing domain instead of approving another conservative but ineffective capability.

## Limits and review checkpoint

This review used static local source/record reads and Git metadata only. No tests, simulator runs, feature computations, profiler runs, GPU operations, network/web reads, process signals or platform changes were performed. The lead's CPU witness was inspected and attributed, not rerun; its theoretical counts are not canonical reachability or timing evidence. No native receipts, covariance/permutation timing results, accepted curve hull, complete canonical source census, profile stability result or new E2E result is asserted.

The code-review skill's standards/spec axes were applied by this reviewer; no parallel reviewer facility was used. The check-progress self-check was limited to this assignment: proposal/source tracing and comparison are complete; implementation and campaigns are outside authorization. D1–D7 are clear within this review window. The design's smaller code-slice acceptance cannot substitute for Item 2b's original acceptance (F1); the necessary correction is recorded here, without editing the lead's design or plan. Requirements D31 were reread before completion.

Next actions for the lead: (1) settle the revised coverage contract and the concrete lifecycle/selection/producer corrections; (2) establish useful non-exact joint coverage and its measurement cost using the existing bounded work; (3) implement and verify only after the design/review decision and existing Item 4 dependency permit it. E/L2 retain their completed review disposition. Only this review file was written; all other worktree changes were preserved.


## Dated follow-up disposition — 2026-10-29

**Design approved for the stated D31 shared-manager implementation scope. No remaining design blocker identified.** The reviewed revision is `T/design_2026-10-29_item2b.md`, section “A3/D operator-curves contract (2026-10-29 follow-up),” including the subsequently added generic-bounds correction, absent-declaration serialization rule and corrected `ExecutionTimePredictionModelManager` identifier. This disposition supersedes the initial exact-vector verdict and the earlier proposed feature-hull recommendation only where they concern the now-replaced subsection. It does not approve an implementation, measured dataset, GPU submission, price or runner switch.

The added fixed-width training/registration paragraph is consistent with this approval: deriving `gathered_physical_rows` from validated routing inputs for both scopes, retaining it with coverage in `row_metadata`/`selected_native_metadata`, and grouping and registering separate model pairs on those values prevents width overwrite and mixed-count RF training, gives source-local models the same gathered-width binding, and preserves legacy grouping and identities.

### Sources and evidence limits

The follow-up reused S1–S7 and S9 rather than repeating the source review. New material read was the revised subsection, `T/evidence/d31_item2b_coverage_20261029/load_domain.json` and its `probe_load_domain.py`. The only additional source question was how the generic on-demand bounds interact with the new domain: `sklearn_moe_execution_time_predictor.py:135–184` and `sklearn_execution_time_predictor.py:4750–4876` confirm that the Step wrapper supplies measured feature bounds and the generic query enforces them. The final draft explicitly corrects that interaction.

The retained CPU report is stamped `2026-10-29T14:52:35.737011+00:00`, source `c6526b39`, Python 3.10.6, NumPy 2.2.6 and SciPy 1.15.3. These are the lead's recorded results, inspected but not recomputed:

| Constructed source-input case | Statistics-hull accepted query rows | Ordered-count-hull accepted query rows | Reported maximum scaled count equality residual |
| --- | --- | --- | --- |
| DP2 / EP16, rank 1, gathered width 32 | 1/30 | 30/30 | 0 |
| DP4 / EP32, rank 2, gathered width 64 | 0/29 | 29/29 | 0 |

The script uses five/four constructed count vertices and 96 additional constructed training rows for the statistics comparison. Query rows are not claimed distinct. The JSON field `measured_domain_vertices` is a historical name for constructed vertices; its explicit limits prevent interpreting these as GPU observations. This is one rank and width per topology. It establishes useful non-exact count-domain membership in those examples, not timing accuracy, native implementation selection, distinct-case totals, all-rank coverage or canonical reachability. The wider-launch example is a particular out-of-domain load; runtime must still enforce exact physical width even when a wider launch happens to have the same local counts.

### Resolution of the initial findings

| Initial finding | Follow-up disposition |
| --- | --- |
| F1 — finite exact lookup cannot establish useful inference | Resolved at design level. The exact-vector capability is withdrawn. Ordered-count hull admission accepts new source-valid loads in the retained CPU examples, while actual measured support and useful workload coverage remain later acceptance obligations. No exhaustive vector campaign is proposed. |
| F2 — producer declaration and DP4 path | Resolved at design level. The declaration traverses the input dataclass, cell serialization/reconstruction, producer rows, operator facts and full measurement identity. Both EP16 assumptions are named, and separate role/topology packages avoid the existing output-key collision. The final addition preserves an absent legacy declaration through `asdict`-based round trips. |
| F3 — independent lifecycle and model loss | Resolved by the lead's explicit implementation-scope decision under the existing D31 task. New curves support only D31's shared `ExecutionTimePredictionModelManager`; `model_manager=None` and standalone `MoETrainer` must reject an explicit curve contract clearly. Their existing legacy behavior is preserved. Repairing independent native training is not a prerequisite for this slice. Shared P/D coverage resolution follows the parent constructor and remains role/family specific. |
| F4 — complete binding and coherent operator selection | Resolved at design level. Select the gathered expert binding first within the exact partition, require uniqueness, then constrain source operators to the compatible binding/context. Full normalized native source and selected metadata reach the existing lookup. Contract filtering precedes legacy point lookup, and old identities retain absent fields. |
| F5 — communication payload agreement | Resolved at design level. Actual invariant dtype, quantization/defer behavior, activation/scales and ID/weight layouts must match D31 payload semantics and backend coverage. Runtime row-vector equality and ordinary communication/count ownership remain mandatory. No collective receipt is fabricated. |
| F6 — count/cache and public merge ownership | Resolved at design level. Active curve partitions require constant positive integral observed counts, queries retain the existing count-recording owner on fresh/cache paths, and both public results carry truthful costs. Merge ownership follows the assembled operator set. Exact source-local and empty queries, source preparation once, and inclusive expert scope are retained. |

“Resolved at design level” means the revision identifies the required behavior and its owner. It is not a claim that those changes already exist in source or passed verification.

### Why this domain is workable

The admission variable is the complete **ordered local-count vector** within exact physical-width, topology, role, family, group, precision and native-binding partitions. The estimator input remains **`num_tokens` plus the existing 14 load statistics**. These are deliberately different spaces. The CPU comparison justifies abandoning a hull of the nonlinear statistics as the admission contract. A count-domain member may be outside the statistics hull and outside observed extrema of individual statistics; the resulting RF value is an estimate under measured count support, not guaranteed interpolation in RF feature space.

The revision contains the necessary consequences of that choice:

- Membership is joint affine feasibility with nonnegative weights, a unit weight sum and checked residuals. Exact constant-coordinate/partition checks remain. Failed or indeterminate solves do not admit a point, and no coordinate is dropped to enlarge support.
- The curve wrapper supplies only exact partition/physical constraints and valid feature-domain limits after count membership. It must not pass observed nonlinear-statistic min/max bounds, or allow a model-level bounds fallback to reinstate them. Generic schema, finite-value, identity, count and cache checks stay active. The added implementation case—a valid count-domain member outside observed statistic bounds—directly checks this distinction. Other contracts keep their bounds.
- Membership is established from the full ordered counts before summary-feature exact lookup or RF/cache reuse. Two queries with equal summary features cannot borrow one another's count-domain admission. Membership caching remains tied to the selected model identity, physical width and complete ordered counts, with partition validation on hits.
- Actual admitted observations must supply the eventual domain. Constructed CPU vertices are planning inputs only; failed or rejected GPU rows cannot remain as support vertices. Exact local/empty prices and the constant integral count rule prevent the domain from substituting an inferred empty launch or a fractional RF count for observed work.

These are concrete implementation rules already present in the revised contract, not new design prerequisites or a reason to repeat the CPU probe. No generic registry replacement, new routing algorithm, synthesized padding/capacity or expanded training lifecycle is needed for the approved scope.

### Remaining acceptance and route

The work can proceed to implementation under the main task's existing sequence and authorization. Complete GPU or canonical verification is not required to approve this design before code exists. The remaining acceptance belongs to the corresponding later stages:

1. **Implementation:** wire the producer/identity path, retain legacy absence and exact behavior, resolve shared P/D bindings correctly, reject unsupported new-contract construction, enforce raw-count membership before all prediction/cache paths, and preserve integral counts, communication layout and merge-once ownership. Verify the specified public-path checks and default 77/77 fidelity when code exists.
2. **Measurement admission:** after the already reviewed L2 work, collect the planned actual operator observations, including source-local and empty scopes. Establish native-binding uniqueness, constant active-partition counts, CV ≤5%, and held-out load/order/mask estimation behavior. Independent-second-median agreement remains diagnostic. A failed condition leaves the affected curve unadmitted; it is not a request for another native qualification campaign.
3. **Runner and calibration:** demonstrate coverage of intended P/D inputs and report gaps before switching routing. Full canonical comparisons and the final 10% gate then decide A3/D completion. The present CPU examples establish neither that coverage nor an acceptable latency error.

The bounded check-progress self-check found this follow-up on its assigned review path: initial findings have concrete design dispositions, the shared-only scope is explicit, and remaining verification is assigned to implementation/measurement rather than made a pre-code blocker. E/L2 retain their completed review disposition. This follow-up ran no tests or probes, performed no GPU/process/platform operation, read no G/E outputs, and wrote only this review file. Requirements D31 were reread. The ordinary design review is complete for these bytes.
