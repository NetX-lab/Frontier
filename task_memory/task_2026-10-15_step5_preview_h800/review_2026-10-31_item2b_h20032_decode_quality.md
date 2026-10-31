# D31 H20032 decode: raw sample quality and held-out scope review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Complete independent full-fit and complete P/D support review with no new defects; retain source gaps and measured-domain limits. |
| 2026-10-31 | Independently verify original decode quality totals, frozen input separation and eight consumed source-key gaps while the original fit continues. |

## Completed full-fit and P/D support review

Reviewer: independent Codex agent Erdos (`01a190ec-85c3-7f41-bdc0-fd879e281d4b`), completed at2026-10-31T08:44:20Z. This is the subsequent numerical/support phase; the original Pauli raw-quality phase below remains historical evidence. Full review and exact read-only commands are retained in `evidence/d31_item2b_decode_collection_20261031/h20032_review01/`.

**Verdict: accept the measured-domain numerical evidence; retain INSUFFICIENT_EVIDENCE for complete source support. No numerical inconsistency, held-out training promotion, lost unsupported reason or new blocker was found.**

All63 partitions fit. All756 held-out queries are supported;738 qualify under CV≤5%. Maximum duration error is4.4708805163% and count mismatches are0. The two genuinely unseen histograms atwidth48/rank13 andwidth96/rank10 give eight qualified/supported rows, with maximum errors0.2615217724% and0.5751183746%. Nearly equal floating-point feature tuples atwidth32/64 are not extra unseen histograms. All14354 cached training observations match admitted IDs and frozen input content; training/held-out ID sets remain disjoint.

The original complete query stream gives P116/126 and D151026/151452, totaling151142/151578. All3609 input/mode groups contain42 queries. Complete group support is0/3 PREFILL and3348/3606 DECODE; aggregate query support must not imply full-forward coverage. The original76-model index includes all fitted partitions from the three selected generations. The one unfitted PREFILL KERNEL_ONLY BF16 partition is correctly absent.

The13 unique missing keys are exactly the existing P5/D8. All eight decode keys,426 uses and258 affected groups match the earlier audit. The fifth prefill key was already recorded as0/2 qualified training observations and keeps `missing_paired_source_operator`; it is not a new decode-induced blocker. No count-domain gap or generalization claim is added. The finite gating diagnostic remains closed and ordinary L2/source retries remain withheld.

No remediation is needed to original results. The review scripts' two stored-JSON parsing corrections and initial failures are retained beside successful logs; neither original fit nor support query was repeated. Actual position-priced schedule coverage, dispatch-scope validation, routing switch, price publication and clean G/E acceptance remain unverified. Continue the original H20064 fitter and sole consumer; do not redo H20032.

## Earlier raw-quality review

**Verdict: accept the raw-quality audit as partial numerical evidence. Full model admission, source coverage and price publication remain pending.** No extraction inconsistency was found. The original generation has eight consumed gating-linear keys without qualified training observations. The held-out source keys do not test those gaps.

Reviewer: independent Codex agent Pauli (`01a190bb-18a2-7e60-b9a3-92b96aa7851b`), requested by the main agent under the user's ordinary Codex-review instruction. The reviewer made no changes, reran no fit and did not reread the complete 6 GB CSV. It independently checked the extracted quality flags, aggregations, frozen cell inventory and observed-source join. CV values came from the unchanged original analysis routine. This review does not replace the later prediction and whole-generation support review.

Evidence is in `evidence/d31_item2b_decode_collection_20261031/h20032_quality01/`. Original fit and collector files remain under `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20032_decode_kernel_only_20261030_01/`. The native job was the original single-H200 operator package `exp-1031-120144-070196`, not a new 32-GPU E2E reference.

## Sample-quality checks

| Split | Qualified observations | Rejected observations | Cause |
| --- | ---: | ---: | --- |
| Training | 14,354 / 14,532 | 178 | Gating-linear CV greater than 5% |
| Held-out | 738 / 756 | 18 | Gating-linear CV greater than 5% |

All 15,288 observations record 20 samples. CV admission and the stored flag agree for every observation. All 126 operator/layer/width/split aggregates match. Expansion of the frozen input inventory has no duplicate, missing or extra operator observation. The seven fit partitions completed at the reviewer's snapshot match training, admitted, held-out counts and training IDs; the primary's later snapshot matches ten completed partitions. Neither snapshot claims that all 63 partitions have completed.

For gating-linear, layers `3-87` have 605/692 training and 27/36 held-out passes; layers `88-90` have 601/692 and 27/36. Every other operator passes sample-quality checks. Measured grouped-GEMM counts are constant at 11 and 6 respectively. No measured count conflict occurs within the 402 source keys with qualified training observations. Predicted count accuracy is still pending.

## Eight consumed source keys remain without qualified training

All keys use KERNEL_ONLY, DECODE and `standalone_legacy`; the native binding, layer group and gathered width remain distinct.

| Layers | Gathered width | Source physical/live rows | Observed CV | Source-operator uses |
| --- | ---: | --- | ---: | ---: |
| 3-87 | 16 | 8 / 4 | 6.135019% | 42 |
| 3-87 | 16 | 8 / 5 | 9.582103% | 168 |
| 3-87 | 32 | 16 / 1 | 5.994592% | 1 |
| 3-87 | 48 | 24 / 2 | 6.166346% | 2 |
| 88-90 | 16 | 8 / 4 | 5.168495% | 42 |
| 88-90 | 16 | 8 / 7 | 7.503741-8.995892% | 168 |
| 88-90 | 48 | 24 / 4 | 5.487018% | 2 |
| 88-90 | 48 | 24 / 9 | 6.127247% | 1 |

The independent join reuses `/data/ycfeng/tmp/d31_inventory_20261030/h200_32_source02/{decode_inputs.json.gz,source_forwards.jsonl.gz}`. It reproduces all eight keys and 426 uses across 258 distinct forward groups: 420 FULL uses and six PIECEWISE uses. These are source-operator uses, not 426 unique requests or forward groups. The inventory uses balanced prices; no actual position-priced schedule was run. `observed_source_gaps.json` retains every joined input index, source lane and graph mode.

Do not admit the rejected values, borrow a different width/family/role or promote held-out values to fill these keys. This finding alone selects no profiling retry or core change. The sole support consumer still owns the complete P/D model/domain check.

## Held-out separation and generalization limits

The frozen inputs contain 346 training IDs and 18 held-out IDs, with no ID intersection. The width-80 input `h200_32_decode_01329_heldout_original` is otherwise identical to training input `h200_32_decode_01329`; all 42 observations on each side pass quality. It supplies an independent repeated measurement of one input, not an unseen-input test.

The 18 held-out inputs form nine pairs covering gathered widths `[2,4,8,16,32,48,64,80,96]`. Only width 2 changes source allocation. The other eight pairs reverse order inside each source. Every pair preserves global positions and expert counts. The current analysis invocation did not request the optional paired comparison; these statements describe the frozen inputs only.

Within width, training has 1,265 unique local ordered-count vectors, held-out has 105, and their intersection is 96. For each routed layer group, 270 of the 288 held-out rank cells have seen count vectors; the other 18 represent nine new vectors. All grouped-GEMM observations pass CV, so quality filtering does not change these counts. Four of the new vectors have a feature tuple absent from training; width32/rank13 and width64/rank1 differ only by approximately 1e-16 floating-point reductions. The genuinely unseen count-histogram candidates are width48/rank13 and width96/rank10. Actual supported predictions and errors at those points remain pending.

All 15 held-out source physical/live keys have been seen in training. Their 75 operator/layer keys all have qualified training observations, and none is one of the eight consumed gaps. All inputs use `standalone_legacy` with equal physical widths on the two source lanes. Held-out introduces no new context value. Four held-out inputs at widths80/96 contain `query_len=16`; the suite is not exclusively single-token decode.

## Required continuation

1. Retain this generation's qualified training observations and keep held-out evaluation-only. Finish the original fits without a second fit or native submission.
2. Review actual predicted counts, timing errors, non-exact queries and whole-generation selection. Report P/D support separately from the existing consumer.
3. Diagnose only the necessary consumed gaps. Complete compatible input admission and actual position-priced schedule support before routing review and clean G/E.

No new E2E result, published input, routing switch or change to D31.5/D31.10 is claimed. Existing 77/77 fidelity and 519/519 cache equality remain the completed source-verification evidence.
