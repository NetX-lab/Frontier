Independent Codex review of original H20032 decode fit and its sole P/D support consumer

Review complete. Accept the reported numerical evidence for the measured domain and retain `INSUFFICIENT_EVIDENCE` for P/D source support. No numerical inconsistency, lost unsupported reason, held-out training promotion, or additional blocker was found. This is the new full-fit/support review, not a repetition of the raw-quality or gating diagnostic reviews.

The original run is `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20032_decode_kernel_only_20261030_01`. Its original collector reports `ANALYSIS_COMPLETE`, exit 0, at 2026-10-31 08:04:20.771281 UTC. All 63 partitions fitted. Original `analysis01/heldout_predictions.csv` contains 756/756 supported observations, of which 738 also pass the recorded CV qualification. The other 18 remain unqualified. No raw native CSV, fit, producer, new support query, GPU operation, repository edit, or Git operation was performed for this review.

| Completed held-out subset | Observations | Maximum absolute relative timing error | Count mismatches |
| --- | ---: | ---: | ---: |
| Supported | 756 | 4.470880516333464% | 0 |
| Supported and CV-qualified | 738 | 4.470880516333464% | 0 |
| Seen ordered counts | 540 | 3.367972798635561% | 0 |
| Unseen ordered counts, exact feature lookup | 20 | 2.564323742742149% | 0 |
| Estimated active rows | 16 | 0.575118374561321% | 0 |
| Genuinely unseen histograms, within the preceding 16 | 8 | 0.575118374561321% | 0 |

The overall worst row is source-local `moe_gating_routing_topk`, layers 3–87, width 16, source lane 0, input `h200_32_decode_00416_heldout_original`: actual 0.014928 ms, predicted 0.01426058695652174 ms, absolute error 0.0006674130434782596 ms. It uses an exact feature lookup and is CV-qualified. All measured durations are positive, so no relative error is undefined. Counts agree for all 756 observations; grouped-GEMM counts remain 11 for layers 3–87 and 6 for layers 88–90. Cross-method count comparison is not applicable to this KERNEL_ONLY-only run; the optional paired-input analysis was not collected.

Unseen-input evidence is narrow but real. Independent token-assignment enumeration and comparison with each original cache's training count vectors reproduce two genuinely unseen histograms. Both held-out order variants and both routed layer groups are supported and qualified:

| Width / rank | Layers 3–87: maximum error | Layers 88–90: maximum error | Observations |
| --- | ---: | ---: | ---: |
| 48 / 13 | 0.261521772431613% | 0.242316433982423% | 4 |
| 96 / 10 | 0.363884223757138% | 0.575118374561321% | 4 |

Width 48/rank 13 has eighteen counts of 2 and four of 1; width 96/rank 10 has ten counts of 1, four of 2, and eight of 3. These are two distinct histogram candidates, not eight independent new shapes. Width 32/rank 13 and width 64/rank 1 have already-seen histograms: their nearest feature differences are only 8.881784197001252e-16 and 1.1102230246251565e-16. Their eight estimated observations must not be advertised as additional histogram generalization. The remaining 180 observations are source-local; all have seen/exact features, and 162 are qualified. The width-80 repeated physical input and held-out source-key limitations from the prior review remain applicable.

All 63 original caches retain DECODE role, native binding, layer group, and width. Their 14,354 cached physical training observations match the admitted training IDs and frozen input content. The 346 training IDs and 18 held-out IDs are disjoint; no held-out ID is in any cache's training metadata. Rejected training observations were not promoted. The cleanup of completed `admitted_*.csv` intermediates does not affect this verification, which uses completed observation outputs and retained PKL metadata.

The sole consumer at `/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_32` completed at 2026-10-31 08:40:16.864700 UTC, exit 0. Independent enumeration of its complete `support01/queries.jsonl.gz` agrees with the summary and command receipt:

| Role | Supported / queries | Missing query rows | Unique missing keys |
| --- | ---: | ---: | ---: |
| PREFILL | 116 / 126 | 10 | 5 |
| DECODE | 151026 / 151452 | 426 | 8 |
| Total | 151142 / 151578 | 436 | 13 |

Original `source_forwards.jsonl.gz` has 3609 input-mode groups: 3 PREFILL and 3606 DECODE. Every group contains exactly 32 grouped-GEMM rank queries plus 10 source-local queries, verified by operator and layer group, so 3609 × 42 = 151578. The older 129924 total counted unresolved native partitions once; it is not this resolved-operator denominator. These groups represent 4992 forwards. All MoE queries are supported for 0/3 PREFILL groups and 3348/3606 DECODE groups, corresponding to 0/1376 and 3358/3616 recorded forwards; aggregate support percentages must not imply full forward coverage.

PREFILL retains four CUDA_EVENT exact physical/live `(1,0)` gaps at width 6129 (gating-linear and top-k in each layer group), plus one KERNEL_ONLY BF16 gating-linear gap at width 2. The fifth key is **already accounted for by prior PREFILL quality**: its original partition has 2 training observations, 0 admitted, and `fitted=false`. The earlier `review_2026-10-31_item2b_prefill_admission.md:62` and `:88` explicitly record it. It remains a real unresolved blocker, not a new failure introduced by this decode generation. Its exact retained reason is `missing_paired_source_operator`; the other 12 unique keys retain `MoE source-local curve requires an exact physical/live measured key`.

All eight DECODE keys exactly match the retained `h20032_quality01/observed_source_gaps.json`, including every input, source lane, graph mode, and forward frequency. They cause 426 missing gating-linear queries across 258 DECODE groups/forwards: 420 FULL and 6 PIECEWISE uses. No additional DECODE key or count-domain gap appeared. The consumer selects KERNEL_ONLY for both recorded DECODE graph modes under the existing pricing configuration; this is not separate DECODE CUDA_EVENT evidence. Held-out source keys do not exercise these missing keys.

Whole-generation selection is verified: the index and consumption receipts include all 76 fitted models from the three selected original generations (63 DECODE KERNEL_ONLY, 7 PREFILL CUDA_EVENT, 6 PREFILL KERNEL_ONLY); the one unfitted PREFILL partition remains absent. All symlink targets, model hashes, selected role/native/layer/width metadata, and original cache checksums match. Frozen training/held-out ID separation is preserved for every selected generation. The inventory's actual pricing policy remains `balanced`; actual position-priced schedule coverage and dispatch-scope validation remain false. No routing switch, published price, or clean G/E acceptance follows from this review.

Evidence: `numerical_metrics.json` retains exact candidate measurements, recomputed errors, cache checks, file hashes, and environment versions; `support_metrics.json` retains complete counts, per-key reconciliation, provenance, and retained reasons. `metrics.json` records the review disposition and exact review commands. `recompute.py` and `recompute_support.py` only read completed outputs and cache metadata. Each initial reviewer-script attempt encountered a JSON-string versus parsed-object representation and stopped; explicit decoding corrected those comparisons. `recompute02.log` and `recompute_support02.log` record successful checks. Original outputs were unchanged. The main-agent numerical comparison occurred after independent recomputation and agreed. Main-agent archival and H20064 continuation remain outside this assignment.
