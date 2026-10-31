# Original H20064 decode numerical and P/D support independent review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Integrate completed finite and P/D support review, with exact source/rank gap classification. |

Reviewer: independent Codex agent Erdos (`01a190ec-85c3-7f41-bdc0-fd879e281d4b`). Reviewed original summaries, all63 selected model caches, frozen inputs and complete query output. Findings requiring source-code correction:0. Retained support evidence: `evidence/d31_item2b_decode_collection_20261031/h20064_support01/` and `h20064_support_review01/`.


Full support review complete: **INSUFFICIENT_EVIDENCE**, 286888/292824 queries supported. The complete selected generations and retained missing reasons are verified. DECODE has 20 unmeasured source keys, 2 CV-rejected source keys and 4 grouped domain keys. PREFILL retains its 4 previously recorded source gaps.

Independent numerical consistency checks: **PASS**. The original collector reports ANALYSIS_COMPLETE, exit 0. 49/49 partitions fitted. The original fit finished on October 31, 2026 at 09:04:41.992744 UTC. H20032 remains closed; this review covers only the original H20064 continuation.

Frozen decode inputs contain 160 training and 14 evaluation-only inputs, with seven widths (4, 8, 16, 32, 64, 96, 128). The 162/17 counts belong to the combined supplement. DP4/EP32 gives 84 operator observations per input: 20 source-local and 64 gathered. Source live rows use the sum of query lengths, including the frozen length-16 intervals.

Training admission is 12991/13440; 449 observations stay excluded. Maximum admitted within-run CV is 4.9974506752%. Evaluation quality passes are 1136/1176. Rejection reasons are train {'cv': 449} and held-out {'cv': 40}. These checks use the completed observation output; native raw CSVs and raw CV extraction were not repeated.

| Evaluation population | Rows | Mean duration error | p90 | Maximum | Kernel-count mismatches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supported | 1172 | 0.6606634442% | 1.5807464867% | 6.1681607575% | 0 |
| Supported and CV-qualified | 1132 | 0.6389252336% | 1.5749965185% | 4.0479900915% | 0 |
| Supported but unqualified | 40 | 1.2758548033% | 2.6431035534% | 6.1681607575% | 0 |
| Seen ordered counts | 852 | 0.6410350521% | 1.6064384320% | 4.0479900915% | 0 |
| Unseen ordered counts | 40 | 0.7511617564% | 1.7404347348% | 2.7182323267% | 0 |
| Estimated active | 16 | 0.6519715525% | 1.3615021682% | 2.2780829076% | 0 |
| Floating-point-only feature difference | 4 | 0.4223102461% | 0.6959024820% | 0.6996074441% | 0 |
| Genuinely unseen histograms | 12 | 0.7285253213% | 1.6289812829% | 2.2780829076% | 0 |
| Genuinely unseen histograms and qualified | 12 | 0.7285253213% | 1.6289812829% | 2.2780829076% | 0 |

Unsupported held-out rows: 4. Every retained reason and any unfitted partition is recorded in numerical_metrics.json. Duration absolute/relative errors and kernel-count errors were recomputed for every supported row. Actual and predicted duration/count sums are retained for each population.

Novelty is evaluated separately against each fitted partition’s admitted ordered-count vectors, histograms and exact feature lookup. Width64/rank17, width 64/rank29 and width 96/rank13 are the frozen-input unseen histogram candidates, each present in original/source-order held-out inputs. Repeated order variants and FP8/BF16 operators are separate observations, not independent new histogram shapes. Candidate errors and nearest-feature differences are retained in numerical_metrics.json.

Training isolation checks cover all 49 fitted decode cache objects: frozen input contents and IDs, admitted physical cells, native role/layer/width, paired count identity and the admitted count domain. Held-out input IDs have no overlap with training IDs. No held-out observation was promoted to training.

The four rejected rows are `moe_grouped_gemm`, width 64, **EP rank 16**, source lane 2: `h200_64_decode_01294_heldout_original` and `h200_64_decode_01294_heldout_source_order`, each in FP8 layer group 3-87 and BF16 group 88-90. All four are CV-qualified (CV range 0.8649022716%–1.2795490038%). Their ordered vector is `[0,0,0,0,0,0,0,0,3,3,3]`: the histogram and exact feature key are seen, but the ordered vector is unseen. The stored reason is `MoE expert query is outside the measured ordered-count domain`. Independently, the seven admitted training vectors whose first eight coordinates are zero have total count at most 6; the query has total 9. Nonnegative convex combinations cannot create this query. A seen histogram or exact feature match therefore does not grant ordered-domain support. These four rows have no prediction and no defined prediction-error/count-accuracy result. **They are held-out domain rejections; the finite numerical result alone does not establish workload use.** The completed source-support reconciliation below establishes actual workload use independently.

Across two widths, three distinct unseen histogram shapes are supported. Each row below has two evaluation-only source-order variants in each precision group; all 12 observations are supported and CV-qualified, with zero count mismatch.

| Width / EP rank | FP8 maximum error | BF16 maximum error | Qualified observations |
| --- | ---: | ---: | ---: |
| 64 / 17 | 0.5664897277% | 0.1436524761% | 4/4 |
| 64 / 29 | 0.5823913252% | 0.4686736000% | 4/4 |
| 96 / 13 | 2.2780829076% | 1.0271532750% | 4/4 |

The 40 supported unseen-ordered-count rows comprise 24 exact-feature lookups and 16 estimated-active rows. Of the 16, twelve test the genuinely unseen histograms above; four width 96/rank 24 rows have a seen histogram and only a 4.4408920985e-16 entropy feature difference. They are not additional unseen histogram evidence.

All 1,172 supported rows have maximum duration error 6.1681607575%; that maximum is an unqualified FP8 quantization observation. The 1,132-row qualified maximum is 4.0479900915%. All 40 CV failures remain excluded from qualified accuracy claims. Actual/predicted kernel-count sums are 9094/9094 for all supported rows and 9054/9054 for qualified supported rows.

Largest qualified error: `moe_grouped_gemm`, layer `3-87`, width 64, input `h200_64_decode_01294_heldout_source_order`, source lane 3, EP rank 28; actual 0.1087665 ms, predicted 0.104363642857 ms, absolute error 0.00440285714286 ms, relative error 4.0479900915%; actual/predicted kernel count 11/11.

Complete original-source support is **286888/292824**, status **INSUFFICIENT_EVIDENCE**: PREFILL 372/420 (4 unique missing keys) and DECODE 286516/292404 (26 unique missing keys). Missing queries total 5936.
The sole case receipt reports SUPPORT_ANALYSIS_COMPLETE, exit 0, at 09:41:51.180355 UTC on October 31, 2026. The independent support pass completed once at 09:42:40 UTC; the narrow provenance/rank classification completed at 09:46:15 UTC. The finite numerical review above was retained without rerunning it.

Independent source enumeration finds 3486 distinct role/input/mode groups, split {'PREFILL': 5, 'DECODE': 3481}; each has 84 resolved operator queries. Each group contains 20 source-local and 64 gathered queries: P 5 x 84 = 420; D 3481 x 84 = 292404; total 3486 x 84 = 292824. The historical partially resolved 275640-query inventory is not the final denominator. Original forward multiplicities, per-lane/per-rank enumeration, native counts, partition totals and the deduplicated retained missing list agree.

All 63 selected models come from the whole PREFILL CUDA_EVENT follow-up generation, 7 models; the original PREFILL KERNEL_ONLY generation, 7 models; and this original DECODE KERNEL_ONLY generation, 49 models. Every fitted partition of each selected generation is included. Original summary hashes, cache symlinks/hashes, native role/layer/width identities and frozen training IDs/content agree; zero held-out IDs were promoted.

PREFILL’s four keys exactly match the prior follow-up gap list: FP8/BF16 gating linear and routing top-k on CUDA_EVENT dummy sibling source lanes, width6131, physical1/live0, standalone_legacy. They are retained gaps. Decode gaps are individually linked to original training admission and their exact support reasons in support_metrics.json. This MoE-only check does not evaluate or close L2 gaps.

| Role / scope | Missing queries | Unique missing keys |
| --- | ---: | ---: |
| PREFILL / source_local | 48 | 4 |
| PREFILL / dp_gathered | 0 | 0 |
| DECODE / source_local | 5818 | 22 |
| DECODE / dp_gathered | 70 | 4 |

Every missing reason, with its exact occurrence count:

- DECODE KERNEL_ONLY: `MoE expert query is outside the measured ordered-count domain` — 70 queries.
- DECODE KERNEL_ONLY: `MoE source-local curve requires an exact physical/live measured key` — 5818 queries.
- PREFILL CUDA_EVENT: `MoE source-local curve requires an exact physical/live measured key` — 48 queries.

**DECODE source classification: 20 unmeasured keys / 5810 queries, plus 2 CV-rejected keys / 8 queries.** All 22 use the expected DECODE KERNEL_ONLY native binding and standalone_legacy source context; none is explained by a different source identity. The 20 keys have zero corresponding source rows in the frozen training JSON and no admitted cache/exact-lookup key. "Unmeasured" here means absent from this selected original generation, not absent from every historical experiment.

At width 64, each physical/live pair below is missing for FP8 layer 3-87 (`moe_gating_linear`, `moe_gating_routing_topk`, `moe_input_quantize`) and BF16 layer 88-90 (`moe_gating_linear`, `moe_gating_routing_topk`). Each pair therefore accounts for five keys.

| Width | Source physical/live | Missing keys | Queries per operator | Total queries | Classification |
| ---: | --- | ---: | ---: | ---: | --- |
| 64 | 16/0 | 5 | 6 | 30 | Unmeasured in selected original generation |
| 64 | 16/1 | 5 | 6 | 30 | Unmeasured in selected original generation |
| 64 | 16/15 | 5 | 1146 | 5730 | Unmeasured in selected original generation |
| 64 | 16/16 | 5 | 4 | 20 | Unmeasured in selected original generation |
| 96 | 24/18 | 1 | 4 | 4 | BF16 gating linear: measured, CV 5.2192529816% |
| 96 | 24/20 | 1 | 4 | 4 | BF16 gating linear: measured, CV 5.6026935827% |

The two width-96 keys each have one original training observation and zero admitted observations: CV 5.2192529816% and 5.6026935827% exceed the 5% threshold. Their cache absence is deliberate quality rejection. The selected native identity matches both workload keys.

**Actual grouped domain gaps:** 4 missing support keys (70 queries, 70 forward-weighted operator uses) across 35 original input/mode groups. They are width-64 grouped GEMMs in FP8 layer 3-87 and BF16 layer 88-90, with source physical16/live13 or live14 and ordered vector `[0,0,0,0,0,0,0,0,3,3,3]`. For each precision group, live13 accounts for 20 queries and live14 for 15. The histogram is seen; the ordered vector is unseen and outside the measured ordered-count domain.

| Actual EP rank | Source lane | Missing workload queries | Input/mode groups containing this rank |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 16 | 8 |
| 8 | 1 | 16 | 8 |
| 16 | 2 | 16 | 8 |
| 24 | 3 | 22 | 11 |

All four deduplicated missing-key representatives happen to be rank24/lane3; **the actual 70 queries span ranks 0/8/16/24, with counts 16/16/16/22.** The previous four finite held-out rejects are rank16/lane2 only. They share this layer/width/vector failure, but are separate evaluation observations. Actual workload usage is established by the completed support enumeration, not by adding those four evaluation rows to the denominator. All 70 actual query identities and all 22 source classifications are retained in support_metrics.json.

Arithmetic reconciles exactly: D missing = 5810 + 8 + 70 = 5888; D keys = 20 + 2 + 4 = 26. Including P gives 5936 missing queries / 30 unique keys and 286888 supported of 292824 queries. The original missing reasons and excluded quality rows remain intact.

The parent’s next input-design scope is the 20 unmeasured source keys and this missing ordered-count vector. The original held-outs remain evaluation-only; their timings and observations must not enter training. If a future generation measures the same vector using separate inputs, its evaluation on that vector cannot be described as unseen-vector generalization. This review does not establish that the proposed supplement closes all support: the two CV-rejected D source keys, four retained P keys and L2 gaps stay open. No L2 or rejected-key rerun is part of this next scope. The parent owns input construction and dependency planning.

Execution evidence: support_review_receipt.json and support_review.log record the single completed support review; missing_classification_review02.log records the final provenance/rank result. The initial classification check rejected the overbroad all-rank24 assumption and was corrected to enumerate actual query ranks. No production output or support computation was changed.

The source workload was collected from the original **balanced pricing schedule**; its native profile routing inputs are position-cyclic. This review establishes no actual position-priced schedule coverage, routing switch, publication readiness, dispatch-scope acceptance or clean G/E accuracy. Single-method count checking is NOT_APPLICABLE_SINGLE_METHOD; the stored pair check is NOT_COLLECTED.

Evidence: `/data/ycfeng/tmp/d31_h20064_result_independent_review_20261031_01/preparation_metrics.json`, `/data/ycfeng/tmp/d31_h20064_result_independent_review_20261031_01/numerical_metrics.json`, `/data/ycfeng/tmp/d31_h20064_result_independent_review_20261031_01/support_metrics.json`.
Original analysis: `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_decode_kernel_only_20261030_01/analysis01`. Reviewer scripts and execution logs remain in `/data/ycfeng/tmp/d31_h20064_result_independent_review_20261031_01`.

The reviewer read frozen JSON, completed small analysis outputs, model metadata and (when complete) coverage outputs. No collector, fit, producer, support query, GPU operation, raw extraction, repository edit or Git command was run.
