Independent numerical and raw-source review: D31 H20064 DECODE width64

Reviewer: Codex / Ohm. Completed: 2026-10-31T10:44:23.248605+00:00. Job: `exp-1031-180029-144035`. Generation: `item2b_h20064_decode_width64_20261031_01`.

**Disposition.** The independent raw and numerical checks both pass with zero consistency findings. Seven of seven partitions are fitted. Preserve two CV-caused source-key gaps, 79 training rejections, five heldout quality rejections and four heldout prediction failures. This disposition covers source identity, quality arithmetic, stored predictions, counts and finite heldout domains. It does not admit E2E accuracy or complete workload coverage.

**Execution and evidence.** The existing `run_review.py` executed once after `collection.json` reported `ANALYSIS_COMPLETE` with analyzer exit 0. Its two recorded steps, `review_raw.py` and `review_numerical.py`, each exited 0 between 2026-10-31 10:38:42 and 10:38:58 UTC. The exact commands and timestamps are preserved in `execution.json`; each child uses `timeout 180s <python> -B <script>`. The run used a 30 GiB virtual-memory limit (`ulimit -Sv 31457280`), runtime `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (Python 3.10.6, NumPy 2.2.6, sklearn 1.7.2), and `PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031`. Report assembly uses `timeout 60s` and the same limit/runtime. No collector, original analyzer, fit, model query or support run was launched by this reviewer. Numerical review checks the saved native values and predictions, reconstructs features independently, and solves the heldout domain checks.

Evidence relative to this directory: `raw_metrics.json`, `numerical_metrics.json`, `preparation_metrics.json`, `review_raw.log`, `review_numerical.log`, `execution.json`. Full source paths and hashes are recorded in the metrics. Analysis source: `../results/item2b_h20064_decode_width64_20261031_01/analysis01/summary.json`.

**Physical inventory and quality.** Expected and observed physical CSV cells agree exactly: training 2448, heldout 144. Each input has 2 layer groups × (4 source lanes + 32 EP ranks) = 72 physical cells. FP8 contributes 4 × 3 + 32 = 44 operator observations and BF16 contributes 4 × 2 + 32 = 40, giving 84 per input: 34 × 84 = 2856 training and 2 × 84 = 168 heldout observations. The two heldout records are one independent input plus its source-order control.

The unchanged rule requires exactly 20 samples, finite valid positive timing statistics and integral positive kernel counts, with CV = exported std / exported mean ≤ 0.05. Training admits 2777/2856 and rejects 79; heldout quality admits 163/168 and rejects five. All rejection reasons are CV. Maximum admitted CV is 4.990895245048152% in training and 4.664421199044972% in heldout. Raw-to-analysis scalar checks use relative tolerance 1e-13 and absolute tolerance 1e-15. Individual timing samples were not reconstructed. Every rejection is retained in `raw_metrics.json.rejected_observations`.

| Partition (operator / layer) | Train qualified / total | Heldout qualified / total | Qualified with prediction | Mean absolute relative error | Maximum absolute relative error |
| --- | ---: | ---: | ---: | ---: | ---: |
| moe_gating_linear / 3-87 | 93/136 | 6/8 | 3 | 0.6233256292% | 1.0836346419% |
| moe_gating_routing_topk / 3-87 | 136/136 | 8/8 | 8 | 0.7349477013% | 3.4978648390% |
| moe_input_quantize / 3-87 | 133/136 | 7/8 | 7 | 7.4040751697% | 9.0909090909% |
| moe_grouped_gemm / 3-87 | 1088/1088 | 64/64 | 64 | 0.8723952762% | 2.2851534024% |
| moe_gating_linear / 88-90 | 103/136 | 6/8 | 6 | 0.5702956388% | 1.1604634831% |
| moe_gating_routing_topk / 88-90 | 136/136 | 8/8 | 8 | 0.6128557413% | 1.1383133166% |
| moe_grouped_gemm / 88-90 | 1088/1088 | 64/64 | 64 | 0.1746226131% | 0.5345727745% |

**Heldout arithmetic.** Of 168 outcomes, 164 have finite predictions: 160 are quality-qualified and four are quality-rejected. Four have no prediction: three are quality-qualified and one is quality-rejected. Error summaries below exclude missing predictions; only the second population is the full supported-and-qualified population. Relative error is `abs(predicted - actual) / actual`; there are zero zero-actual cases among predictions. Unrounded values and per-subset absolute errors are retained in `numerical_metrics.json`.

| Population | Observations | Mean absolute relative error | p90 absolute relative error | Maximum absolute relative error |
| --- | ---: | ---: | ---: | ---: |
| All supported (includes four quality rejections) | 164 | 0.8799831894% | 1.6919656345% | 9.0909090909% |
| Supported and qualified | 160 | 0.8431990585% | 1.6836070472% | 9.0909090909% |
| Unseen ordered counts | 8 | 0.1361503814% | 0.2770552191% | 0.4014856221% |
| Unseen histogram / estimated active | 4 | 0.1139660883% | 0.2093743821% | 0.2237279036% |

The largest qualified relative error is FP8 `moe_input_quantize`, layer `3-87`, input `h200_64_decode_02319_heldout_source_order`, lane 3: actual 0.002112 ms, predicted 0.002304 ms, absolute error 0.000192 ms, relative error 9.0909090909%, kernel counts 1/1. The seven qualified FP8 quantization outcomes have mean error 7.4040751697%; this small operator population must remain visible alongside the aggregate. The maximum absolute error across qualified predictions is 0.0027546741071428488 ms, which is a different outcome from the maximum relative error.

Kernel-count mismatches are zero. Actual/predicted count sums are 1300/1300 across the 164 supported outcomes and 1296/1296 across the 160 qualified predictions. Per-observation counts are gating linear 1, routing topk 12, FP8 quantization 1, FP8 grouped GEMM 11, and BF16 grouped GEMM 6. These are operator-count checks, not step-time pricing.

**Preserved source failures.** Both absent keys belong to DECODE/KERNEL_ONLY/width64, `moe_gating_linear`, `standalone_legacy`. Each has exactly one training observation and zero qualified training observations.

| Layer | Physical/live source rows | Rejected training observation | Actual median (ms) | Observed CV; limit 5% |
| --- | --- | --- | ---: | ---: |
| 3-87 | 16/15 | h200_64_decode_01619 / lane 0 | 0.0058075 | 5.889536778486985% |
| 88-90 | 16/11 | h200_64_decode_00909 / lane 0 | 0.005743999999999999 | 7.385513342906151% |

The FP8 physical16/live15 absence explains all four heldout prediction failures below, at layer `3-87`. Their recorded error is `MoE source-local curve requires an exact physical/live measured key`. The BF16 physical16/live11 absence remains a source-domain gap even though this heldout input does not exercise it. Neither absence is repaired by old-generation models or relaxed quality rules.

| Heldout suffix for input 02319 | Source lane | Quality-qualified | Observed CV; limit 5% |
| --- | ---: | --- | ---: |
| original | 2 | true | 3.68900346622922% |
| original | 3 | true | 4.5197312842984845% |
| source_order | 2 | false | 5.017297070222327% |
| source_order | 3 | true | 3.12922106958199% |

**Novelty and domain.** Each admitted grouped-GEMM partition has 1088 training observations, 160 ordered vectors and 80 histograms. The formerly missing vector `[0,0,0,0,0,0,0,0,3,3,3]` now has qualified training observations in both partitions and supplies no unseen-vector generalization evidence.

Rank 13 vector `[3,1,1,1,1,1,1,1,1,1,1]` is order-unseen but has a seen histogram and exact features: four outcomes across two precisions and two order variants. Rank 18 vector `[1,1,3,3,3,3,3,3,3,3,2]` has a new histogram and new features: four qualified RF estimated outcomes, all finite. No novelty is attributable only to floating-point rounding. The rank18 largest error is FP8 original: actual 0.120656 ms, predicted 0.1209259411393421 ms, absolute error 0.00026994113934210306 ms, relative error 0.2237279036%.

Independent LP domain checks pass for 24/24 unique heldout partition/vector combinations. The maximum non-exact witness residual is 6.661338147750939e-16; the rank18 witness residual is zero. These witnesses and feature differences are retained in `numerical_metrics.json`. The limited heldout design remains one independent input with an order control, rather than eight independent novel inputs. `single_method_count_pair_check=NOT_APPLICABLE_SINGLE_METHOD`; `heldout_pair_check=NOT_COLLECTED`. The order control does not establish an unrecorded pair-stability check.

**Source, role and isolation.** All seven caches match the complete new generation, DECODE role, width64, selected layer, admitted training observations and paired count identity. There are zero heldout IDs in their training metadata. New training has no ID, semantic-content or per-lane position-multiset overlap with either new heldout or the 14 original heldout inputs. This isolation was checked from frozen input artifacts; original raw timings and original support runs were not recovered or rerun.

CSV native metadata match all 53 frozen installed-source hashes, the source receipt, derivation manifest and pinned image. Model/source revision is `359e142a919d0f785e340ccbd30e97a9bbc0be11`; generation is unchanged. FP8 binds to DeepGemmExperts / DEEPGEMM / float8_e4m3fn, BF16 to TritonExperts / TRITON / bfloat16 activation. Native routing is `position_cyclic`; input demand provenance remains the original `balanced` schedule. Actual position-priced schedule support was not checked.

New raw training and heldout CSVs were each scanned once: 1287191905 and 75731623 bytes. Their SHA256 values match the sole collector: `581e63b66179317f4cd510f8c60cc661497d5bfacee89857729d0716bdbe1097` and `2224778e9a8b976c0ef359af02aed8a2e3e42d41fdab7fa1abc2f23f0d0144ab`. This report is assembled solely from the completed compact review artifacts; no raw scan or numerical check is repeated.

**Affected-support and compatible-input disposition.** The existing read-only script review found no unconditional counting or replacement defect: seven exact old width64 partitions are removed, 56 other selected partitions remain, and seven new partitions are added. Both new grouped partitions are now fitted, and generation/source review passes, satisfying the accepted conditional precondition. Main consumes the already existing affected-support execution and its geometry comparison; this reviewer makes no claim about that execution's final counts. See `affected_support_script_review.md` and its recorded reviewed-script hash.

The earlier whole-frame export preparation remains a source-key availability finding only: the role-aware impact02 records zero previously complete original groups lost (3348 H20032 / 2668 H20064), with 14/3 additional absent source keys. It does not establish timing equivalence. Changed observation subsets require appropriate fresh model and numerical evidence; none of this width64 review automatically transfers to whole-frame filtered inputs. The old six-report assessment excluded the new width64 generation. Main owns that separate export, consumer validation and archive. See `whole_frame_export_review.md` and `whole_frame_review_metrics.json` for the reviewed design scope and limitations.

**Delivery limits.** Independent numerical/raw review is complete. All quality exclusions and prediction failures remain explicit. No E2E run, clean G/E admission, routing change, source96/PREFILL/L2 closure, production support rerun or original fit was performed. D31.10 remains unchanged. Main retains ownership of the existing support run, compatible-input preparation, any subsequent authorized validation and cloud archive.
