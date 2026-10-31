# Original H20064 decode numerical and P/D support independent review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Complete independent original H20064 finite-fit review; preserve held-out domain rejections and pending full P/D support. |

Reviewer: independent Codex agent Erdos (`01a190ec-85c3-7f41-bdc0-fd879e281d4b`). Review evidence is retained under `evidence/d31_item2b_decode_collection_20261031/h20064_review01/`. All original and independently recomputed numerical checks pass; complete support review is a subsequent phase.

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

The four rejected rows are `moe_grouped_gemm`, width 64, **EP rank 16**, source lane 2: `h200_64_decode_01294_heldout_original` and `h200_64_decode_01294_heldout_source_order`, each in FP8 layer group 3-87 and BF16 group 88-90. All four are CV-qualified (CV range 0.8649022716%–1.2795490038%). Their ordered vector is `[0,0,0,0,0,0,0,0,3,3,3]`: the histogram and exact feature key are seen, but the ordered vector is unseen. The stored reason is `MoE expert query is outside the measured ordered-count domain`. Independently, the seven admitted training vectors whose first eight coordinates are zero have total count at most 6; the query has total 9. Nonnegative convex combinations cannot create this query. A seen histogram or exact feature match therefore does not grant ordered-domain support. These four rows have no prediction and no defined prediction-error/count-accuracy result. **They are held-out domain rejections; this finite result does not establish that the original workload consumes them.**

Across two widths, three distinct unseen histogram shapes are supported. Each row below has two evaluation-only source-order variants in each precision group; all 12 observations are supported and CV-qualified, with zero count mismatch.

| Width / EP rank | FP8 maximum error | BF16 maximum error | Qualified observations |
| --- | ---: | ---: | ---: |
| 64 / 17 | 0.5664897277% | 0.1436524761% | 4/4 |
| 64 / 29 | 0.5823913252% | 0.4686736000% | 4/4 |
| 96 / 13 | 2.2780829076% | 1.0271532750% | 4/4 |

The 40 supported unseen-ordered-count rows comprise 24 exact-feature lookups and 16 estimated-active rows. Of the 16, twelve test the genuinely unseen histograms above; four width 96/rank 24 rows have a seen histogram and only a 4.4408920985e-16 entropy feature difference. They are not additional unseen histogram evidence.

All 1,172 supported rows have maximum duration error 6.1681607575%; that maximum is an unqualified FP8 quantization observation. The 1,132-row qualified maximum is 4.0479900915%. All 40 CV failures remain excluded from qualified accuracy claims. Actual/predicted kernel-count sums are 9094/9094 for all supported rows and 9054/9054 for qualified supported rows.

Largest qualified error: `moe_grouped_gemm`, layer `3-87`, width 64, input `h200_64_decode_01294_heldout_source_order`, source lane 3, EP rank 28; actual 0.1087665 ms, predicted 0.104363642857 ms, absolute error 0.00440285714286 ms, relative error 4.0479900915%; actual/predicted kernel count 11/11.

The sole consumer was observed in `CHECKING_SUPPORT`, started at 09:04:48.340615 UTC on October 31, 2026. Its completed H20064 support result has not yet been reviewed. This is the finite fit review; it does not wait for or substitute for complete source support. The support reviewer is ready for the completion notification and has not run. The prior four PREFILL CUDA_EVENT dummy-source gaps and L2 gaps remain open. Two decode source keys also have zero qualified training observations (BF16 gating linear, width 96, physical 24/live 18 and physical 24/live 20); their actual workload use is not asserted here.

The source workload was collected from the original **balanced pricing schedule**; its native profile routing inputs are position-cyclic. This review establishes no actual position-priced schedule coverage, routing switch, publication readiness, dispatch-scope acceptance or clean G/E accuracy. Single-method count checking is NOT_APPLICABLE_SINGLE_METHOD; the stored pair check is NOT_COLLECTED.

Evidence: `/data/ycfeng/tmp/d31_h20064_result_independent_review_20261031_01/preparation_metrics.json`, `/data/ycfeng/tmp/d31_h20064_result_independent_review_20261031_01/numerical_metrics.json`.
Original analysis: `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_decode_kernel_only_20261030_01/analysis01`. Reviewer scripts and execution logs remain in `/data/ycfeng/tmp/d31_h20064_result_independent_review_20261031_01`.

The reviewer read frozen JSON, completed small analysis outputs, model metadata and (when complete) coverage outputs. No collector, fit, producer, support query, GPU operation, raw extraction, repository edit or Git command was run.
