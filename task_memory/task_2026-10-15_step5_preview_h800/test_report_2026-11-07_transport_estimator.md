## Modification History

| Date | Change |
| --- | --- |
| 2026-11-07 | Created CPU-only common-estimator comparison: G DP4 b16; E DP2 b8/b16 and t040 b24; P1 control timelines, sequence diagnostics, explicit source bridge, closure, classification and admission limits. |

# D31.13 transport estimator comparison

## 1. Assignment, outcome and settled decisions

**CPU analysis implemented; no confirmed category-(c) price error is established.** The final verifier has 576 PASS and one task-record snapshot FAIL caused by the concurrent progress update described in section 8; the analysis inputs and numerical checks pass. No claim of a completely unchanged shared task directory is made. G dispatch and combine reproduce the audit. The common shortest-peer TP estimator differs slightly from the audit’s latest-entering TP-rank duration. P1’s sequence kernels can be compared with native kernels. P1’s retained five-call control timelines support a further comparison for DP, and a provisional chronological-ordinal comparison for overlapping TP kernels. The original price acquisition has no durations. Its estimator and replay-context parts therefore remain non-identifiable individually; their measured sum and the reason are reported below. A four-part P1 diagnostic bridge closes every difference numerically, with its acquisition and profiling limits exposed.

Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`. Allowed deliverables: new scripts/small outputs in `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_13_transport_estimator/` and this new report. Private scratch holds regenerated compact E exports. This executor edited no existing task record, report, review, follow-up script, simulator source, profile CSV or frozen worktree. The brief identifies HEAD `4a436e2d` and pre-existing lead edits to requirements/plan; no Git operation was used to change or verify that claim. All actual analysis-input hashes are verified; the initial progress.md preservation hash differs after a concurrent cleanup-task update, recorded separately below. Claude retains review, acceptance, commits and records.

YC’s same-payload/same-price principle remains settled (`requirements.md:1578-1599` and the adopted CPU-only scope at `requirements.md:1609-1615`; `plan.md:1418,1426`). Option 4’s last-entry price statistic is retained. All descriptive kernel means below are diagnostics, not replacement medians or proposed admitted prices. No GPU operation, simulation, new measurement, price/routing change or modeling term was performed.

## 2. Sources, estimators and boundaries

All time tables are µs per call unless stated as ms per step. A statistics cell is **mean / median [p10, p90]; n**. Quantiles use the existing benchmark nearest-index reducer. Means are the central values for native/P1 kernel comparisons, exactly as follow-up 3; medians of per-row event medians remain the current price. Pooled per-call samples and independent replay/step counts are distinguished; thousands of layers are not thousands of independent passes.

The common estimator is the mean of individual-call minimum peer kernel durations: DP peers on each of eight rails, then equally over rails/layers/complete steps; TP peers within each engine, then equally over engines and matched calls/steps. `dispatch_rail_structure.py:76-119` supplies the existing rail table; `native_decode_critical_path.py:30-93` supplies classification and complete, one-to-one, non-mixed step matching. FP8/BF16 positions come from `evidence/d31_13_dp4_wait_decomposition/dp_wait_decomposition.py:197-200` and the model config, preserving 85/3/88 calls. The embedding reduction is excluded from the matched 272 TP reductions, as is the terminal logits gather. The P1 sequence itself contains 273 TP reductions.

Current price C0: the original five-call graph, per-rank CUDA-event replay interval divided by five, minimum within each group/repeat, median over those samples, then the backend median of payload-matched row medians. Source: `vllm_collective_benchmark.py:202-212,224-279,555-593`; loader selection/fitting: `measured_cc_backend.py:147-234,260-280`. The original `kernels.jsonl` has names/counts only; the acquisition’s event-free K5 is unavailable. This is an inspected raw-schema fact, not an assumption based on current source: current `vllm_collective_benchmark.py:735-758` now records timelines, while the older raw file does not.

P1 control C1 uses the same event statistic on 3 passes × 30 repeats, eight concurrent DP rails. Its `kernels.jsonl` additionally contains one five-call profiled replay per scenario/call site. P1 sequence Kseq uses five event-free-graph profiled replays, all labeled pass 2, not three profiled passes. Control and sequence reuse the same issue buffers (`decode_sequence_runner.py:98-113`), but profile separate executions. Sequence gaps use GPU spin sleeps rather than native compute (`decode_sequence_runner.py:118-140`). Its plain graph is profiled without in-graph timing events (`decode_sequence_runner.py:194-208`).

The P1 combine control’s recorded API is `reduce_scatterv_into_output`, while the original acquisition records ordinary `reduce_scatterv`; both show the BF16 RING_LL kernel family and identical row bytes. The diagnostic adapter matches their transport payloads while retaining `native_api_op` in every source row. This is not proof that their buffer/allocation policy caused a deterministic time difference. P1 source rows and timings remain unadmitted.

DP4 b16 payloads per rank: FP8 dispatch input/output 68608/274432 B, BF16 132096/528384 B, combine 524288/131072 B; matched TP8 131072 B. DP2 b16: dispatch output halves (137216/264192 B), combine input halves (262144 B), same TP bytes. DP2 b8 halves the b16 sizes. DP2 b24 is 1.5× its b16 sizes. Raw row locators and geometry are retained in `comparison.json:original,p1_controls,prices` and `p1_control_kernels.json:controls`; native tensor-per-call receipts remain incomplete, as already recorded in the audit section 6.

## 3. G: DP4 b16 like-for-like comparison

Native t036: 27 complete groups, 108 engine-steps, useful loads 9–10 per engine. Native t048: 23 groups, 92 engine-steps, 12–13 per engine. All belong to b16. G’s original and P1 event sources have three DP rows per collective (3 passes), 720 group-repeat samples per DP collective. TP event prices pool all matching graph call sites; exact counts appear below. Native/P1 kernel central values use the common estimator.

| Collective; calls/step | Native t036 statistics | Native t048 statistics | Current C0 | Δ t036/step ms | Δ t048/step ms |
| --- | --- | --- | --- | --- | --- |
| FP8 dispatch; 85 | 176.656113 / 171.872000 [166.881000, 181.985000]; n=18360 | 178.775207 / 171.840000 [166.336000, 192.032000]; n=15640 | 165.334398 | +0.962346 | +1.142469 |
| BF16 dispatch; 3 | 131.882035 / 130.304000 [125.824000, 140.096000]; n=648 | 132.281382 / 129.120000 [124.513000, 147.617000]; n=552 | 133.644795 | -0.005288 | -0.004090 |
| Combine; 88 | 135.700175 / 134.208000 [122.208000, 147.680000]; n=19008 | 134.915737 / 131.680000 [119.457000, 151.072000]; n=16192 | 127.359998 | +0.733936 | +0.664905 |
| Matched TP8 all-reduce; 272 | 6.729657 / 6.688000 [6.080000, 7.488000]; n=29376 | 6.724700 / 6.688000 [6.048000, 7.456000]; n=25024 | 7.622400 | -0.242826 | -0.244174 |

Benchmark statistics at the same payload (mean / median [p10,p90]; n). Signed differences are native common-kernel mean minus the source central value, scaled by calls/1000. Event-source differences mix timing bases and are shown for the explicit bridge; only kernel rows apply the common estimator. Event central values use the retained hierarchical row-median price, not the displayed pooled sample mean:

| Collective | Source/statistic | Statistics µs | Independent coverage | Native t036 − source ms/step | Native t048 − source ms/step |
| --- | --- | --- | --- | --- | --- |
| FP8 dispatch | Current C0 source-row medians | 165.247999 / 165.334398 [165.043199, 165.366399]; n=3; price 165.334398 | 3 rows | +0.962346 | +1.142469 |
| FP8 dispatch | Original event min(group,repeat), 5-call average | 165.773538 / 165.257603 [162.559998, 169.107199]; n=720 | 3 passes × 30 repeats when rows exist; kernels unavailable | +0.962346 | +1.142469 |
| FP8 dispatch | P1 control event min(group,repeat), 5-call average | 171.648933 / 170.035201 [166.003203, 174.521601]; n=720; row-median price 169.814402 | 3 passes × 30 repeats | +0.581545 | +0.761668 |
| FP8 dispatch | P1 five-call control common kernel | 185.890450 / 179.056000 [173.281000, 201.025000]; n=40 | One profile; 160 rank-kernels; matched issue moe_dispatch_all_gatherv_fp8 | -0.784919 | -0.604796 |
| FP8 dispatch | P1 decode-sequence common kernel | 167.408218 / 166.593000 [161.664000, 171.425000]; n=3400 | Five profiles in pass 2; 8 rails or 4 TP groups | +0.786071 | +0.966194 |
| BF16 dispatch | Current C0 source-row medians | 133.730133 / 133.644795 [133.635205, 133.910400]; n=3; price 133.644795 | 3 rows | -0.005288 | -0.004090 |
| BF16 dispatch | Original event min(group,repeat), 5-call average | 134.142587 / 133.708799 [130.905604, 137.344003]; n=720 | 3 passes × 30 repeats when rows exist; kernels unavailable | -0.005288 | -0.004090 |
| BF16 dispatch | P1 control event min(group,repeat), 5-call average | 137.886418 / 136.473596 [133.241606, 142.220795]; n=720; row-median price 136.665601 | 3 passes × 30 repeats | -0.014351 | -0.013153 |
| BF16 dispatch | P1 five-call control common kernel | 150.900350 / 149.488500 [139.265000, 157.376000]; n=40 | One profile; 160 rank-kernels; matched issue moe_dispatch_all_gatherv_bf16 | -0.057055 | -0.055857 |
| BF16 dispatch | P1 decode-sequence common kernel | 124.566025 / 123.856000 [119.872000, 128.831000]; n=120 | Five profiles in pass 2; 8 rails or 4 TP groups | +0.021948 | +0.023146 |
| Combine | Current C0 source-row medians | 126.718932 / 127.359998 [124.758399, 128.038400]; n=3; price 127.359998 | 3 rows | +0.733936 | +0.664905 |
| Combine | Original event min(group,repeat), 5-call average | 128.417369 / 126.528001 [119.334400, 139.116800]; n=720 | 3 passes × 30 repeats when rows exist; kernels unavailable | +0.733936 | +0.664905 |
| Combine | P1 control event min(group,repeat), 5-call average | 135.613298 / 133.257598 [125.043201, 143.257594]; n=720; row-median price 132.704002 | 3 passes × 30 repeats | +0.263663 | +0.194633 |
| Combine | P1 five-call control common kernel | 195.250900 / 192.864000 [179.422000, 212.449000]; n=40 | One profile; 160 rank-kernels; matched issue moe_combine_reduce_scatterv | -5.240464 | -5.309494 |
| Combine | P1 decode-sequence common kernel | 140.805945 / 140.672000 [130.368000, 150.752000]; n=3520 | Five profiles in pass 2; 8 rails or 4 TP groups | -0.449308 | -0.518338 |
| Matched TP8 all-reduce | Current C0 source-row medians | 7.619413 / 7.622400 [7.590400, 7.638400]; n=15; price 7.622400 | 15 rows | -0.242826 | -0.244174 |
| Matched TP8 all-reduce | Original event min(group,repeat), 5-call average | 7.619900 / 7.622400 [7.532800, 7.705600]; n=1800 | 3 passes × 30 repeats when rows exist; kernels unavailable | -0.242826 | -0.244174 |
| Matched TP8 all-reduce | P1 control event min(group,repeat), 5-call average | 7.681945 / 7.654400 [7.552000, 7.756800]; n=1800; row-median price 7.657600 | 3 passes × 30 repeats | -0.252400 | -0.253749 |
| Matched TP8 all-reduce | P1 five-call control common kernel † | 11.132700 / 12.479500 [5.344000, 13.216000]; n=20 | One profile; 160 rank-kernels; matched issue embedding_all_reduce | -1.197628 | -1.198976 |
| Matched TP8 all-reduce | P1 decode-sequence common kernel | 6.834994 / 6.816000 [6.528000, 7.136000]; n=5440 | Five profiles in pass 2; 8 rails or 4 TP groups | -0.028651 | -0.030000 |

P1 TP control pooled call-site values (each site is one separate profile; † means chronological peer correspondence remains provisional). The bridge uses embedding event/kernel values, because the sequence reuses that issue; the event row above pools matching sites:

| TP control call site | Common kernel statistics † |
| --- | --- |
| routed_expert_all_reduce | 11.152050 / 12.336500 [5.536000, 13.247000]; n=20 |
| attention_all_reduce | 11.158550 / 12.496000 [5.568000, 13.248000]; n=20 |
| shared_expert_down_proj_all_reduce | 11.230250 / 12.416000 [5.664000, 13.152000]; n=20 |
| embedding_all_reduce | 11.132700 / 12.479500 [5.344000, 13.216000]; n=20 |
| dense_down_proj_all_reduce | 11.161550 / 12.416000 [5.632000, 13.248000]; n=20 |

Dispatch totals close to the audit: **+0.957058 / +1.138379 ms** (FP8 plus BF16). Combine: **+0.733936 / +0.664905 ms**. The audit TP gaps **−0.233363 / −0.235393 ms** use latest-entering TP-rank kernels; their common-minimum counterparts are **−0.242826 / −0.244174 ms**. The explicit rank-selection adjustments are **−0.009463 / −0.008781 ms**. The subtraction of embedding/logits is retained, so this does not reinstate the broader TP-ending subtotal. These adjustments are descriptive residual accounting, category (a), and do not reopen the price statistic.

## 4. E: DP2, load selection and like-for-like comparison

The retained untraced E host-probe distribution contains 33803 engine-steps, mean 14.423 requests, median 11, mode 8, p10/p90 3/28. Load selection weights each engine-step once. t016 (8–10 requests) is the closest available window to the median/mean and includes the median’s b16 width. Its 26 matched groups split into 23 b16 groups and three b8 groups. The b16 comparison does not pool b8 into b16. This is a typical-width comparison, not an exact 11-request trace or a ge10 workload weighting model.

t040 (about 20–21 requests) is an additional higher-load check. Actual E server config logs list capture sizes `[1,2,4,8,16,24,32,40,…,256]` and `data_parallel_size=2` (`comparison.json:native_capture_receipt`, server.log line 20). Thus t040 pads to **24**, not 32. `progress.md:2013-2015` identifies the three native load windows. t088 at about 42 requests (the retained progress description) is outside the P1 maximum width 32 and is not used. No DP4 number is transferred to E.

### Typical-width E t016, b16

Complete groups: 23; engine-steps: 46. Per-call statistics and signed differences:

| Collective | Native statistics | P1 sequence common kernel statistics | Current C0 | Native − current ms/step |
| --- | --- | --- | --- | --- |
| FP8 dispatch | 97.618770 / 93.984000 [90.784000, 101.696000]; n=15640 | 88.083784 / 87.552000 [85.120000, 90.816000]; n=3400 | 98.604798 | -0.083812 |
| BF16 dispatch | 77.930578 / 76.896000 [73.600000, 82.623000]; n=552 | 69.910383 / 69.312000 [67.296000, 71.969000]; n=120 | 81.990400 | -0.012179 |
| Combine | 51.954517 / 50.400000 [46.112000, 58.400000]; n=16192 | 48.835668 / 48.368000 [44.800000, 53.280000]; n=3520 | 57.977599 | -0.530031 |
| Matched TP8 all-reduce | 6.835542 / 6.752000 [6.144000, 7.679000]; n=12512 | 7.013501 / 6.912000 [6.656000, 7.583000]; n=2720 | 7.616000 | -0.212284 |

Benchmark statistics at the same payload (mean / median [p10,p90]; n). Signed differences are native common-kernel mean minus the source central value, scaled by calls/1000. Event-source differences mix timing bases and are shown for the explicit bridge; only kernel rows apply the common estimator. Event central values use the retained hierarchical row-median price, not the displayed pooled sample mean:

| Collective | Source/statistic | Statistics µs | Independent coverage | Native E − source ms/step |
| --- | --- | --- | --- | --- |
| FP8 dispatch | Current C0 source-row medians | 98.616532 / 98.604798 [98.604798, 98.640001]; n=3; price 98.604798 | 3 rows | -0.083812 |
| FP8 dispatch | Original event min(group,repeat), 5-call average | 99.246356 / 98.611200 [96.057600, 102.751994]; n=720 | 3 passes × 30 repeats when rows exist; kernels unavailable | -0.083812 |
| FP8 dispatch | P1 control event min(group,repeat), 5-call average | 98.308791 / 97.545600 [95.583999, 100.831997]; n=720; row-median price 97.443202 | 3 passes × 30 repeats | +0.014923 |
| FP8 dispatch | P1 five-call control common kernel | 90.353600 / 87.359500 [84.001000, 101.760000]; n=40 | One profile; 80 rank-kernels; matched issue moe_dispatch_all_gatherv_fp8 | +0.617539 |
| FP8 dispatch | P1 decode-sequence common kernel | 88.083784 / 87.552000 [85.120000, 90.816000]; n=3400 | Five profiles in pass 2; 8 rails or 2 TP groups | +0.810474 |
| BF16 dispatch | Current C0 source-row medians | 82.073599 / 81.990400 [81.737599, 82.492799]; n=3; price 81.990400 | 3 rows | -0.012179 |
| BF16 dispatch | Original event min(group,repeat), 5-call average | 82.871973 / 82.083198 [79.718399, 86.630398]; n=720 | 3 passes × 30 repeats when rows exist; kernels unavailable | -0.012179 |
| BF16 dispatch | P1 control event min(group,repeat), 5-call average | 81.889467 / 81.526399 [79.475200, 84.838402]; n=720; row-median price 81.606400 | 3 passes × 30 repeats | -0.011027 |
| BF16 dispatch | P1 five-call control common kernel | 71.017550 / 70.031500 [67.424000, 75.552000]; n=40 | One profile; 80 rank-kernels; matched issue moe_dispatch_all_gatherv_bf16 | +0.020739 |
| BF16 dispatch | P1 decode-sequence common kernel | 69.910383 / 69.312000 [67.296000, 71.969000]; n=120 | Five profiles in pass 2; 8 rails or 2 TP groups | +0.024061 |
| Combine | Current C0 source-row medians | 58.049067 / 57.977599 [57.564801, 58.604801]; n=3; price 57.977599 | 3 rows | -0.530031 |
| Combine | Original event min(group,repeat), 5-call average | 59.458747 / 58.108801 [55.020797, 63.430399]; n=720 | 3 passes × 30 repeats when rows exist; kernels unavailable | -0.530031 |
| Combine | P1 control event min(group,repeat), 5-call average | 57.544347 / 57.187200 [54.079998, 61.158401]; n=720; row-median price 57.324800 | 3 passes × 30 repeats | -0.472585 |
| Combine | P1 five-call control common kernel | 48.237625 / 47.551500 [43.712000, 53.089000]; n=40 | One profile; 80 rank-kernels; matched issue moe_combine_reduce_scatterv | +0.327087 |
| Combine | P1 decode-sequence common kernel | 48.835668 / 48.368000 [44.800000, 53.280000]; n=3520 | Five profiles in pass 2; 8 rails or 2 TP groups | +0.274459 |
| Matched TP8 all-reduce | Current C0 source-row medians | 7.611733 / 7.616000 [7.584000, 7.638400]; n=15; price 7.616000 | 15 rows | -0.212284 |
| Matched TP8 all-reduce | Original event min(group,repeat), 5-call average | 7.613483 / 7.616000 [7.532800, 7.705600]; n=900 | 3 passes × 30 repeats when rows exist; kernels unavailable | -0.212284 |
| Matched TP8 all-reduce | P1 control event min(group,repeat), 5-call average | 7.721031 / 7.712000 [7.616000, 7.833600]; n=900; row-median price 7.718400 | 3 passes × 30 repeats | -0.240137 |
| Matched TP8 all-reduce | P1 five-call control common kernel † | 11.353500 / 12.688000 [5.568000, 13.152000]; n=10 | One profile; 80 rank-kernels; matched issue embedding_all_reduce | -1.228884 |
| Matched TP8 all-reduce | P1 decode-sequence common kernel | 7.013501 / 6.912000 [6.656000, 7.583000]; n=2720 | Five profiles in pass 2; 8 rails or 2 TP groups | -0.048405 |

P1 TP control pooled call-site values (each site is one separate profile; † means chronological peer correspondence remains provisional). The bridge uses embedding event/kernel values, because the sequence reuses that issue; the event row above pools matching sites:

| TP control call site | Common kernel statistics † |
| --- | --- |
| routed_expert_all_reduce | 11.209500 / 12.399500 [5.505000, 13.375000]; n=10 |
| attention_all_reduce | 11.385300 / 12.544000 [5.824000, 13.663000]; n=10 |
| shared_expert_down_proj_all_reduce | 11.203200 / 12.432500 [5.664000, 13.120000]; n=10 |
| embedding_all_reduce | 11.353500 / 12.688000 [5.568000, 13.152000]; n=10 |
| dense_down_proj_all_reduce | 11.171000 / 12.512000 [5.440000, 13.055000]; n=10 |

### Separate lower-width E t016, b8

Complete groups: 3; engine-steps: 6. Per-call statistics and signed differences:

| Collective | Native statistics | P1 sequence common kernel statistics | Current C0 | Native − current ms/step |
| --- | --- | --- | --- | --- |
| FP8 dispatch | 73.289930 / 71.744000 [69.279000, 77.504000]; n=2040 | 67.055212 / 66.720000 [64.608000, 69.601000]; n=3400 | 77.545600 | -0.361732 |
| BF16 dispatch | 72.979569 / 72.128000 [69.664000, 77.248000]; n=72 | 66.373300 / 66.448500 [64.352000, 68.256000]; n=120 | 78.577602 | -0.016794 |
| Combine | 17.389302 / 14.080000 [11.807000, 27.008000]; n=2112 | 27.318415 / 27.296000 [24.800000, 29.760000]; n=3520 | 38.286400 | -1.838945 |
| Matched TP8 all-reduce | 5.144255 / 5.119000 [4.576000, 5.728000]; n=1632 | 5.376754 / 5.280000 [5.120000, 5.856000]; n=2720 | 6.028800 | -0.240596 |

Benchmark statistics at the same payload (mean / median [p10,p90]; n). Signed differences are native common-kernel mean minus the source central value, scaled by calls/1000. Event-source differences mix timing bases and are shown for the explicit bridge; only kernel rows apply the common estimator. Event central values use the retained hierarchical row-median price, not the displayed pooled sample mean:

| Collective | Source/statistic | Statistics µs | Independent coverage | Native E − source ms/step |
| --- | --- | --- | --- | --- |
| FP8 dispatch | Current C0 source-row medians | 77.602133 / 77.545600 [77.177599, 78.236800]; n=6; price 77.545600 | 6 rows | -0.361732 |
| FP8 dispatch | Original event min(group,repeat), 5-call average | 78.269160 / 77.587199 [75.475198, 80.998403]; n=1440 | 3 passes × 30 repeats when rows exist; kernels unavailable | -0.361732 |
| FP8 dispatch | P1 control event min(group,repeat), 5-call average | 78.214667 / 77.206400 [75.136000, 82.156801]; n=720; row-median price 77.315199 | 3 passes × 30 repeats | -0.342148 |
| FP8 dispatch | P1 five-call control common kernel | 69.122500 / 66.976000 [63.808000, 78.688000]; n=40 | One profile; 80 rank-kernels; matched issue moe_dispatch_all_gatherv_fp8 | +0.354232 |
| FP8 dispatch | P1 decode-sequence common kernel | 67.055212 / 66.720000 [64.608000, 69.601000]; n=3400 | Five profiles in pass 2; 8 rails or 2 TP groups | +0.529951 |
| BF16 dispatch | Current C0 source-row medians | 78.677333 / 78.577602 [78.348798, 79.350400]; n=6; price 78.577602 | 6 rows | -0.016794 |
| BF16 dispatch | Original event min(group,repeat), 5-call average | 79.186573 / 78.640002 [76.422399, 82.099199]; n=1440 | 3 passes × 30 repeats when rows exist; kernels unavailable | -0.016794 |
| BF16 dispatch | P1 control event min(group,repeat), 5-call average | 78.856889 / 78.495997 [76.281601, 81.452799]; n=720; row-median price 78.505599 | 3 passes × 30 repeats | -0.016578 |
| BF16 dispatch | P1 five-call control common kernel | 68.321600 / 66.799500 [65.344000, 72.864000]; n=40 | One profile; 80 rank-kernels; matched issue moe_dispatch_all_gatherv_bf16 | +0.013974 |
| BF16 dispatch | P1 decode-sequence common kernel | 66.373300 / 66.448500 [64.352000, 68.256000]; n=120 | Five profiles in pass 2; 8 rails or 2 TP groups | +0.019819 |
| Combine | Current C0 source-row medians | 38.314133 / 38.286400 [38.102400, 38.675199]; n=6; price 38.286400 | 6 rows | -1.838945 |
| Combine | Original event min(group,repeat), 5-call average | 39.081511 / 38.332801 [36.204800, 41.926399]; n=1440 | 3 passes × 30 repeats when rows exist; kernels unavailable | -1.838945 |
| Combine | P1 control event min(group,repeat), 5-call average | 38.813404 / 38.233599 [36.166400, 41.887999]; n=720; row-median price 38.281600 | 3 passes × 30 repeats | -1.838522 |
| Combine | P1 five-call control common kernel | 23.415900 / 24.240000 [14.144000, 28.864000]; n=40 | One profile; 80 rank-kernels; matched issue moe_combine_reduce_scatterv | -0.530341 |
| Combine | P1 decode-sequence common kernel | 27.318415 / 27.296000 [24.800000, 29.760000]; n=3520 | Five profiles in pass 2; 8 rails or 2 TP groups | -0.873762 |
| Matched TP8 all-reduce | Current C0 source-row medians | 6.024818 / 6.028800 [6.003200, 6.044800]; n=45; price 6.028800 | 45 rows | -0.240596 |
| Matched TP8 all-reduce | Original event min(group,repeat), 5-call average | 6.093909 / 6.022400 [5.964800, 6.092800]; n=2700 | 3 passes × 30 repeats when rows exist; kernels unavailable | -0.240596 |
| Matched TP8 all-reduce | P1 control event min(group,repeat), 5-call average | 6.014919 / 6.009600 [5.945600, 6.073600]; n=900; row-median price 6.009600 | 3 passes × 30 repeats | -0.235374 |
| Matched TP8 all-reduce | P1 five-call control common kernel † | 8.272300 / 9.280500 [3.776000, 9.824000]; n=10 | One profile; 80 rank-kernels; matched issue embedding_all_reduce | -0.850828 |
| Matched TP8 all-reduce | P1 decode-sequence common kernel | 5.376754 / 5.280000 [5.120000, 5.856000]; n=2720 | Five profiles in pass 2; 8 rails or 2 TP groups | -0.063240 |

P1 TP control pooled call-site values (each site is one separate profile; † means chronological peer correspondence remains provisional). The bridge uses embedding event/kernel values, because the sequence reuses that issue; the event row above pools matching sites:

| TP control call site | Common kernel statistics † |
| --- | --- |
| embedding_all_reduce | 8.272300 / 9.280500 [3.776000, 9.824000]; n=10 |
| attention_all_reduce | 8.371300 / 9.376000 [4.000000, 9.761000]; n=10 |
| dense_down_proj_all_reduce | 8.319800 / 9.360000 [3.872000, 9.824000]; n=10 |
| routed_expert_all_reduce | 8.297700 / 9.296000 [3.968000, 9.760000]; n=10 |
| shared_expert_down_proj_all_reduce | 8.339200 / 9.328000 [4.000000, 9.696000]; n=10 |

### Higher-load E t040, b24

Complete groups: 27; engine-steps: 54. Per-call statistics and signed differences:

| Collective | Native statistics | P1 sequence common kernel statistics | Current C0 | Native − current ms/step |
| --- | --- | --- | --- | --- |
| FP8 dispatch | 99.256152 / 96.832000 [93.440000, 103.008000]; n=18360 | 90.424125 / 90.048000 [86.847000, 93.824000]; n=3400 | 101.291255 | -0.172984 |
| BF16 dispatch | 96.381233 / 94.752000 [91.905000, 102.783000]; n=648 | 86.893692 / 86.719500 [84.640000, 89.312000]; n=120 | 93.951301 | +0.007290 |
| Combine | 68.384928 / 66.464000 [61.248000, 74.303000]; n=19008 | 68.127785 / 67.488000 [62.688000, 73.761000]; n=3520 | 62.186505 | +0.545461 |
| Matched TP8 all-reduce | 8.245176 / 8.224000 [7.648000, 8.863000]; n=14688 | 8.379758 / 8.384000 [8.001000, 8.704000]; n=2720 | 9.308468 | -0.289215 |

Benchmark statistics at the same payload (mean / median [p10,p90]; n). Signed differences are native common-kernel mean minus the source central value, scaled by calls/1000. Event-source differences mix timing bases and are shown for the explicit bridge; only kernel rows apply the common estimator. Event central values use the retained hierarchical row-median price, not the displayed pooled sample mean:

| Collective | Source/statistic | Statistics µs | Independent coverage | Native E − source ms/step |
| --- | --- | --- | --- | --- |
| FP8 dispatch | Current C0 interpolation endpoints | b16 98.616532 / 98.604798 [98.604798, 98.640001]; n=3; b32 103.080531 / 103.241599 [102.201599, 103.798395]; n=3; price 101.291255 | No b24 row | -0.172984 |
| FP8 dispatch | Original event min(group,repeat), 5-call average | N/A; n=0 | 3 passes × 30 repeats when rows exist; kernels unavailable | N/A |
| FP8 dispatch | P1 control event min(group,repeat), 5-call average | 100.303805 / 100.108802 [97.510397, 103.219199]; n=720; row-median price 100.335997 | 3 passes × 30 repeats | -0.091787 |
| FP8 dispatch | P1 five-call control common kernel | 91.909825 / 89.263500 [86.593000, 99.969000]; n=40 | One profile; 80 rank-kernels; matched issue moe_dispatch_all_gatherv_fp8 | +0.624438 |
| FP8 dispatch | P1 decode-sequence common kernel | 90.424125 / 90.048000 [86.847000, 93.824000]; n=3400 | Five profiles in pass 2; 8 rails or 2 TP groups | +0.750722 |
| BF16 dispatch | Current C0 interpolation endpoints | b16 82.073599 / 81.990400 [81.737599, 82.492799]; n=3; b32 103.715199 / 103.481603 [102.956796, 104.707199]; n=3; price 93.951301 | No b24 row | +0.007290 |
| BF16 dispatch | Original event min(group,repeat), 5-call average | N/A; n=0 | 3 passes × 30 repeats when rows exist; kernels unavailable | N/A |
| BF16 dispatch | P1 control event min(group,repeat), 5-call average | 100.181404 / 99.379200 [97.177601, 103.743994]; n=720; row-median price 99.187201 | 3 passes × 30 repeats | -0.008418 |
| BF16 dispatch | P1 five-call control common kernel | 88.322400 / 87.791500 [85.409000, 91.168000]; n=40 | One profile; 80 rank-kernels; matched issue moe_dispatch_all_gatherv_bf16 | +0.024176 |
| BF16 dispatch | P1 decode-sequence common kernel | 86.893692 / 86.719500 [84.640000, 89.312000]; n=120 | Five profiles in pass 2; 8 rails or 2 TP groups | +0.028463 |
| Combine | Current C0 interpolation endpoints | b16 58.049067 / 57.977599 [57.564801, 58.604801]; n=3; b32 65.108267 / 65.356800 [64.240000, 65.728003]; n=3; price 62.186505 | No b24 row | +0.545461 |
| Combine | Original event min(group,repeat), 5-call average | N/A; n=0 | 3 passes × 30 repeats when rows exist; kernels unavailable | N/A |
| Combine | P1 control event min(group,repeat), 5-call average | 77.806916 / 76.537600 [72.255999, 83.007997]; n=720; row-median price 76.924798 | 3 passes × 30 repeats | -0.751509 |
| Combine | P1 five-call control common kernel | 65.242300 / 63.904500 [58.016000, 68.321000]; n=40 | One profile; 80 rank-kernels; matched issue moe_combine_reduce_scatterv | +0.276551 |
| Combine | P1 decode-sequence common kernel | 68.127785 / 67.488000 [62.688000, 73.761000]; n=3520 | Five profiles in pass 2; 8 rails or 2 TP groups | +0.022629 |
| Matched TP8 all-reduce | Current C0 interpolation endpoints | b16 7.611733 / 7.616000 [7.584000, 7.638400]; n=15; b32 10.738133 / 10.732800 [10.700800, 10.793600]; n=15; price 9.308468 | No b24 row | -0.289215 |
| Matched TP8 all-reduce | Original event min(group,repeat), 5-call average | N/A; n=0 | 3 passes × 30 repeats when rows exist; kernels unavailable | N/A |
| Matched TP8 all-reduce | P1 control event min(group,repeat), 5-call average | 9.165568 / 9.148800 [9.043200, 9.260800]; n=900; row-median price 9.142400 | 3 passes × 30 repeats | -0.244045 |
| Matched TP8 all-reduce | P1 five-call control common kernel † | 8.668900 / 8.944000 [7.168000, 9.632000]; n=10 | One profile; 80 rank-kernels; matched issue embedding_all_reduce | -0.115253 |
| Matched TP8 all-reduce | P1 decode-sequence common kernel | 8.379758 / 8.384000 [8.001000, 8.704000]; n=2720 | Five profiles in pass 2; 8 rails or 2 TP groups | -0.036606 |

P1 TP control pooled call-site values (each site is one separate profile; † means chronological peer correspondence remains provisional). The bridge uses embedding event/kernel values, because the sequence reuses that issue; the event row above pools matching sites:

| TP control call site | Common kernel statistics † |
| --- | --- |
| attention_all_reduce | 8.684900 / 9.104500 [6.911000, 9.472000]; n=10 |
| dense_down_proj_all_reduce | 8.707100 / 8.975500 [7.264000, 9.888000]; n=10 |
| routed_expert_all_reduce | 8.668900 / 8.992000 [6.816000, 9.952000]; n=10 |
| embedding_all_reduce | 8.668900 / 8.944000 [7.168000, 9.632000]; n=10 |
| shared_expert_down_proj_all_reduce | 8.607900 / 8.896000 [7.008000, 9.824000]; n=10 |

At E b24, the original measurement has **no exact b24 source row**, so no per-call event or kernel sample is fabricated. C0 is the existing backend’s log-log interpolation between admitted b16 and b32 row-median points. The endpoint source rows/statistics are in `comparison.json:prices.dp2.24.*.interpolation`, not a median of pooled endpoints. P1 has exact b24 controls and sequence kernels, so those support the common estimator at b24. E b16 transport plus matched TP is about −0.838 ms/step; it is not a full-workload TPOT prediction.

## 5. Split, closure and what remains identifiable

For the original acquisition, write N=native common kernel mean, C0=current price, K5⁰=its unavailable event-free callwise peer-minimum five-call kernel mean, and Kseq=P1 sequence kernel mean. The requested true three-part split is: estimator **K5⁰−C0**, replay/context **Kseq−K5⁰**, remaining **N−Kseq**. Scale each by calls/1000. Since K5⁰ is absent, the first two parts cannot be separated; zero cannot be assigned to either. Their measured combined amount and remaining amount are:

| Window/width | Collective | Estimator + context ms | Remaining same-estimator ms | Total ms | Closure error ms |
| --- | --- | --- | --- | --- | --- |
| t036_b16 | FP8 dispatch | +0.176275 | +0.786071 | +0.962346 | 0 |
| t036_b16 | BF16 dispatch | -0.027236 | +0.021948 | -0.005288 | 0 |
| t036_b16 | Combine | +1.183243 | -0.449308 | +0.733936 | -1.11e-16 |
| t036_b16 | Matched TP8 all-reduce | -0.214174 | -0.028651 | -0.242826 | 0 |
| t048_b16 | FP8 dispatch | +0.176275 | +0.966194 | +1.142469 | 0 |
| t048_b16 | BF16 dispatch | -0.027236 | +0.023146 | -0.004090 | 3.47e-18 |
| t048_b16 | Combine | +1.183243 | -0.518338 | +0.664905 | 0 |
| t048_b16 | Matched TP8 all-reduce | -0.214174 | -0.030000 | -0.244174 | 0 |
| e_t016_b8 | FP8 dispatch | -0.891683 | +0.529951 | -0.361732 | 1.11e-16 |
| e_t016_b8 | BF16 dispatch | -0.036613 | +0.019819 | -0.016794 | -3.47e-18 |
| e_t016_b8 | Combine | -0.965183 | -0.873762 | -1.838945 | -2.22e-16 |
| e_t016_b8 | Matched TP8 all-reduce | -0.177357 | -0.063240 | -0.240596 | 0 |
| e_t016_b16 | FP8 dispatch | -0.894286 | +0.810474 | -0.083812 | -4.16e-17 |
| e_t016_b16 | BF16 dispatch | -0.036240 | +0.024061 | -0.012179 | 3.47e-18 |
| e_t016_b16 | Combine | -0.804490 | +0.274459 | -0.530031 | 0 |
| e_t016_b16 | Matched TP8 all-reduce | -0.163880 | -0.048405 | -0.212284 | 0 |
| e_t040_b24 | FP8 dispatch | -0.923706 | +0.750722 | -0.172984 | 2.78e-17 |
| e_t040_b24 | BF16 dispatch | -0.021173 | +0.028463 | +0.007290 | 2.6e-18 |
| e_t040_b24 | Combine | +0.522833 | +0.022629 | +0.545461 | -1.11e-16 |
| e_t040_b24 | Matched TP8 all-reduce | -0.252609 | -0.036606 | -0.289215 | -5.55e-17 |

P1’s own control provides K5¹ and C1. Keeping the acquisition difference visible yields a useful four-part numerical bridge: **N−C0 = (C1−C0) + (K5¹−C1) + (Kseq−K5¹) + (N−Kseq)**. For TP, C1/K5¹ use the embedding issue reused by all P1 TP sequence positions; the all-call-site pooled event/kernel statistics are also retained. The raw-to-original gap is not silently attributed to an estimator.

| Window/width | Collective | Acquisition C1−C0 ms | P1 estimator K5¹−C1 ms | P1 context Kseq−K5¹ ms | Remaining N−Kseq ms | Total ms | Closure ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| t036_b16 | FP8 dispatch | +0.380800 | +1.366464 | -1.570990 | +0.786071 | +0.962346 | 0 |
| t036_b16 | BF16 dispatch | +0.009062 | +0.042704 | -0.079003 | +0.021948 | -0.005288 | 2.6e-18 |
| t036_b16 | Combine | +0.470272 | +5.504127 | -4.791156 | -0.449308 | +0.733936 | 1.11e-16 |
| t036_b16 | Matched TP8 all-reduce | +0.009574 | +0.945227 | -1.168976 | -0.028651 | -0.242826 | 0 |
| t048_b16 | FP8 dispatch | +0.380800 | +1.366464 | -1.570990 | +0.966194 | +1.142469 | 0 |
| t048_b16 | BF16 dispatch | +0.009062 | +0.042704 | -0.079003 | +0.023146 | -0.004090 | 1.73e-18 |
| t048_b16 | Combine | +0.470272 | +5.504127 | -4.791156 | -0.518338 | +0.664905 | 0 |
| t048_b16 | Matched TP8 all-reduce | +0.009574 | +0.945227 | -1.168976 | -0.030000 | -0.244174 | 2.78e-17 |
| e_t016_b8 | FP8 dispatch | -0.019584 | -0.696379 | -0.175719 | +0.529951 | -0.361732 | 0 |
| e_t016_b8 | BF16 dispatch | -0.000216 | -0.030552 | -0.005845 | +0.019819 | -0.016794 | 3.47e-18 |
| e_t016_b8 | Combine | -0.000422 | -1.308182 | +0.343421 | -0.873762 | -1.838945 | 0 |
| e_t016_b8 | Matched TP8 all-reduce | -0.003482 | +0.613714 | -0.787588 | -0.063240 | -0.240596 | -2.78e-17 |
| e_t016_b16 | FP8 dispatch | -0.098736 | -0.602616 | -0.192934 | +0.810474 | -0.083812 | 0 |
| e_t016_b16 | BF16 dispatch | -0.001152 | -0.031767 | -0.003322 | +0.024061 | -0.012179 | 3.47e-18 |
| e_t016_b16 | Combine | -0.057446 | -0.799671 | +0.052628 | +0.274459 | -0.530031 | 0 |
| e_t016_b16 | Matched TP8 all-reduce | +0.024371 | +0.992229 | -1.180480 | -0.048405 | -0.212284 | -5.55e-17 |
| e_t040_b24 | FP8 dispatch | -0.081197 | -0.716225 | -0.126285 | +0.750722 | -0.172984 | 8.33e-17 |
| e_t040_b24 | BF16 dispatch | +0.015708 | -0.032594 | -0.004286 | +0.028463 | +0.007290 | 0 |
| e_t040_b24 | Combine | +1.296970 | -1.028060 | +0.253923 | +0.022629 | +0.545461 | 1.11e-16 |
| e_t040_b24 | Matched TP8 all-reduce | -0.042559 | -0.131403 | -0.078647 | -0.036606 | -0.289215 | 0 |

All numerical splits close well inside 0.01 ms/step. **They are not causal estimates of the original price’s three components.** The P1 control is profiled once per scenario/call site, while C1 covers separate unprofiled repeats. Its DP4 b16 combine kernel mean 195.250900 µs and profiled rank-span/5 mean 214.244525 µs differ substantially from the unprofiled event price 132.704002 µs. That rules out interpreting their subtraction as a clean timing-boundary correction. P1 control FP8 has a 403.911 µs maximum among only 40 peer-minimum call samples. The control/sequence contrast contains profiler/replay variation as well as context.

**TP control caveat:** every rank’s five-call timeline overlaps (128 negative adjacent gaps at DP4, 64 at DP2). The retained control timeline has no graph-node/correlation identifier for matching overlapping calls across peers. Its chronological-ordinal peer minima are therefore provisional, shown with †. An aggregate rank-span/5 is clock-local and does not require that ordinal mapping: DP4 b16 mean 6.841600 µs, DP2 b16 6.915200 µs, near sequence means 6.834994/7.013501. This is compatible with a replay/timing effect, but one profiled acquisition and missing original K5 do not establish a deterministic price correction. The overlapping control kernels are not sequential native compute-separated per-call durations.

The remaining N−Kseq is measured under the same kernel statistic, but native real compute and P1 spin are different contexts. At G, it sums to about **+0.330 / +0.441 ms/step** across dispatch, combine and matched TP, with opposing collective signs. No statement that a difference persists under the same estimator **and exact native context** is supported. Native/P1 source receipt differences and profile perturbation remain unresolved.

## 6. Exclusive classification and candidate decision

| Part | Exact category | Evidence and consequence |
| --- | --- | --- |
| Original estimator K5⁰−C0, every collective/width | unresolved | Original raw kernel identities contain no duration; individual amount unavailable. |
| Original replay-context Kseq−K5⁰, every collective/width | unresolved | Missing K5⁰; native compute is not P1 spin. |
| Original remaining N−Kseq, every collective/width | unresolved | Common kernel statistic exists; exact context, native tensor/buffer/effective-environment receipts and repeat stability do not. |
| P1 acquisition bridge C1−C0, every collective/width | unresolved | Same event estimator, different acquisition/date; combine API/buffer policy differs. E b24 C0 is interpolated. |
| P1 estimator K5¹−C1, every collective/width | unresolved | Distinct profiled/unprofiled executions; one control profile only; TP ordinal matching provisional. |
| P1 replay/context Kseq−K5¹, every collective/width | unresolved | Diagnostic numerical contrast, one vs five separate profiles, plus TP overlap/matching and spin context. |
| P1 remaining N−Kseq, every collective/width | unresolved | Same statistic, native context and repeat/rail effects are not controlled. |
| Identified rare stall excess within native transport | (a) residual | >1 ms above own-rail median, changing ranks/rails, retained follow-up-3 events. This subset is already inside the totals. |
| Audit latest-entering TP rank → shortest TP peer reconciliation | (a) residual | Measured rank-selection difference, explicit bridge; no source price adjustment. |

No transport part is established as category (b), and none is category (c). Earlier native-specific routing allocations remain outside this assignment. A category-(c) claim requires reproducibility across passes, repeats, ranks and rails, following payload/configuration rather than rare events, and consistency at DP2 where available. Thousands of correlated layer samples cannot replace missing profiled passes. DP4 and DP2 P1 control contrasts reverse sign for DP operations at b16; TP’s control timeline overlaps and lacks peer-call receipts; native dispatch contains identified tails. Payload agreement/kernel-family agreement alone does not meet that test.

| Already-included native residual subset | t036 ms/step | t048 ms/step |
| --- | --- | --- |
| dispatch: stall excess above own-rail median | 0.204561 | 0.223141 |
| combine: stall excess above own-rail median | 0.041925 | 0.032559 |

These residual subsets use 16/12 dispatch stalls and 3/3 combine stalls. They must not be added to the split or replaced by follow-up 3’s larger critical-rail/peer-wait allocations. The old end-alignment uncertainty (dispatch about ±0.35 ms/step, combine arrival-order deviations about ±1.2 µs/call) remains an interpretation limit (`test_report_2026-11-02_dp4_dp_wait_decomposition.md`, Verification limits). Taking shortest durations does not need clock alignment, but interpreting them as pure transfer relies on end behavior. No rank/rail-specific modeling is proposed.

Event repeat/rail stability is observed separately from kernel-profile reproducibility. The ranges below are descriptive means under the same event minimum reducer; they do not substitute a new price statistic. Kernel profiles cannot supply a three-pass range because only one control profile and sequence pass 2 were retained. Rank-level event distributions remain in the JSON; rank-dependent skew is not a price correction.

| Source, geometry b16 | Collective | Mean over each pass, min–max µs | Mean over each rail/TP group, min–max µs |
| --- | --- | --- | --- |
| Original dp4 | FP8 dispatch | 165.669280–165.859946 | 165.299129–166.468836 |
| Original dp4 | BF16 dispatch | 133.797333–134.520640 | 133.264996–135.361777 |
| Original dp4 | Combine | 126.094000–130.641520 | 124.348444–131.977529 |
| Original dp4 | Matched TP8 all-reduce | 7.617909–7.623200 | 7.607239–7.642610 |
| Original dp2 | FP8 dispatch | 98.919253–99.837600 | 96.505600–102.627840 |
| Original dp2 | BF16 dispatch | 82.239947–83.652507 | 81.099947–83.777494 |
| Original dp2 | Combine | 58.170400–60.771414 | 57.880604–65.697209 |
| Original dp2 | Matched TP8 all-reduce | 7.611264–7.614635 | 7.589618–7.637348 |
| P1 control dp4 | FP8 dispatch | 170.206320–172.485386 | 167.529031–182.541937 |
| P1 control dp4 | BF16 dispatch | 136.330640–140.161626 | 136.280534–140.717795 |
| P1 control dp4 | Combine | 133.324826–136.907120 | 131.462542–147.251911 |
| P1 control dp4 | Matched TP8 all-reduce | 7.651904–7.741248 | 7.613611–7.776711 |
| P1 control dp2 | FP8 dispatch | 97.761653–99.365813 | 97.024142–101.324302 |
| P1 control dp2 | BF16 dispatch | 81.621813–82.069920 | 81.209174–82.539164 |
| P1 control dp2 | Combine | 57.069867–58.044800 | 55.895893–59.365618 |
| P1 control dp2 | Matched TP8 all-reduce | 7.712939–7.726187 | 7.707321–7.734741 |

**No candidate corrected price is established.** Therefore there are no admitted or proposed category-(c) source rows/statistic/admission limits to hand off, and the conditional R4 sensitivity decision table is **not applicable**. No nonzero projection is made. Measured ge10 baselines remain separate: G TPOT mean **−16.38%**; E TPOT mean **−9.51%** (passes 0.1), E TPOT p50 **−10.48%** and E2E p50 **−10.27%** (both fail 0.1). This diagnostic neither repairs those gates nor predicts their change. A workload-weighted projection would need explicit request/step/critical-path weights and unchanged-scheduling assumptions; none is supplied by these trace windows.

## 7. P1 admission limits applied to each diagnostic quantity

| Failed gate | What was measured | Effect on this comparison |
| --- | --- | --- |
| A1 CV | 43/126 timed per-call rows exceed 5% (DP4 14, DP2 29) | Applies directly to event-bracket repeat prices. Does not prove each kernel minimum has that CV; those have only five sequence profiles and one control profile. Cross-pass kernel reproducibility remains unavailable. |
| A2 graph perturbation | Timed/plain +3.9–11.5%; profiled/plain +3.2–9.9% | Timed graph includes six external events per MoE layer; plain profile does not. Removing event bracketing avoids that specific perturbation for kernel durations, but Kineto/CUPTI profiling still perturbs the replay. Control/sequence kernel comparisons are diagnostic. |
| A4 preflight/runtime | Runtime/image match, preflight fails 27/32 DP4 and 16/16 DP2 ranks; queue-held issues on three timed replays | A failed event-offset preflight does not directly alter a duration read from a kernel’s start/end timestamps. It prevents admission of timed event quantities. Unprofiled C1 uses separate control timing/queue checks, not an exception that admits P1 sequence prices. |
| A5 timed/profiled attribution | 35/42 per-call comparisons fail, timed values about 6–10 µs higher | Those critical-rank numbers are neither shortest-peer transport nor event-free kernel prices. This report recomputes both event-minimum diagnostics and kernel minima and never imports 183.0/134.6/161.4 µs as transport. A5 does not disappear under the new estimator. |

A3 kernel identity, A6 critical-rank-rule agreement and A7 tested spin sensitivity passed in the prior admission, but do not validate shortest-peer cross-pass prices, TP overlapping control ordinal matching or an original-source estimator correction. The prior 183.0/134.6/161.4 µs DP4 b16 values use the P1 critical-rank selection and include synchronization on that selected rank; they must not be compared with shortest-peer native transport. Admission facts: `test_report_2026-11-02_p1_decode_sequence_admission.md:7-11,65-103`; execution boundaries: `decode_sequence_runner.py:118-140,194-208,322-340`. P1 remains **NOT ADMITTED**, consistent with YC’s November 2 closure.

Recomputed P1 timed single-call **event-minimum** diagnostics are also retained, not confused with kernels. They use 3×30=90 independent timed replays per width, averaging min(a1−a0) or min(r1−r0) over DP peers and rail/layer positions:

| Geometry/width | Collective | Timed event statistics | Event-free sequence kernel statistics |
| --- | --- | --- | --- |
| dp4 b16 | FP8 dispatch | 173.730759 / 170.845032 [166.141510, 176.643372]; n=61200 | 167.408218 / 166.593000 [161.664000, 171.425000]; n=3400 |
| dp4 b16 | BF16 dispatch | 130.938708 / 130.657196 [126.079559, 135.646820]; n=2160 | 124.566025 / 123.856000 [119.872000, 128.831000]; n=120 |
| dp4 b16 | Combine | 145.016887 / 142.975807 [132.287979, 156.768799]; n=63360 | 140.805945 / 140.672000 [130.368000, 150.752000]; n=3520 |
| dp2 b8 | FP8 dispatch | 76.290004 / 74.720144 [72.031975, 78.143954]; n=61200 | 67.055212 / 66.720000 [64.608000, 69.601000]; n=3400 |
| dp2 b8 | BF16 dispatch | 74.341237 / 74.146271 [71.582794, 76.992035]; n=2160 | 66.373300 / 66.448500 [64.352000, 68.256000]; n=120 |
| dp2 b8 | Combine | 35.332419 / 35.264015 [32.256126, 38.496017]; n=63360 | 27.318415 / 27.296000 [24.800000, 29.760000]; n=3520 |
| dp2 b16 | FP8 dispatch | 97.698533 / 95.999718 [92.991829, 99.903107]; n=61200 | 88.083784 / 87.552000 [85.120000, 90.816000]; n=3400 |
| dp2 b16 | BF16 dispatch | 77.984465 / 77.665329 [74.974060, 80.924988]; n=2160 | 69.910383 / 69.312000 [67.296000, 71.969000]; n=120 |
| dp2 b16 | Combine | 57.915988 / 57.247758 [53.184509, 63.232422]; n=63360 | 48.835668 / 48.368000 [44.800000, 53.280000]; n=3520 |
| dp2 b24 | FP8 dispatch | 100.226860 / 98.720551 [95.104218, 102.752686]; n=61200 | 90.424125 / 90.048000 [86.847000, 93.824000]; n=3400 |
| dp2 b24 | BF16 dispatch | 96.129354 / 95.741272 [92.578888, 99.777222]; n=2160 | 86.893692 / 86.719500 [84.640000, 89.312000]; n=120 |
| dp2 b24 | Combine | 79.431873 / 79.166412 [72.832108, 85.887909]; n=63360 | 68.127785 / 67.488000 [62.688000, 73.761000]; n=3520 |

## 8. Verification, exact commands and observed results

Commands ran from the working root, CPU only, with `PYTHONDONTWRITEBYTECODE=1`, `-B`, explicit interpreters and timeouts. No dependency installation or GPU initialization was needed. Exact reproducible commands:

```bash
T=task_memory/task_2026-10-15_step5_preview_h800
S=$T/evidence/d31_13_transport_estimator
O=/data/ycfeng/tmp/codex-implement/bdb1247b-848e-49f6-b0a0-c9cc42d63518/scratch
R=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
P=/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python
N=/data/ycfeng/tmp/step5_d31_devtl_20261026/h200_32_devtl01/stage/evidence/nodes
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 900s "$R" -B /data/ycfeng/tmp/d31_diag/critpath/extract.py "$N" load_t016 "$O/e_t016.json.gz" > "$S/extract_e_t016.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 900s "$R" -B /data/ycfeng/tmp/d31_diag/critpath/extract.py "$N" load_t040 "$O/e_t040.json.gz" > "$S/extract_e_t040.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 1200s "$R" -B "$S/compare_transport.py" --native-e "$O/e_t016.json.gz" --output "$S/comparison.json" > "$S/comparison.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 600s "$R" -B "$S/extend_e_window.py" --comparison "$S/comparison.json" --native-e "$O/e_t040.json.gz" > "$S/extend_e_window.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 120s "$P" -B "$S/control_kernels.py" --comparison "$S/comparison.json" --output "$S/p1_control_kernels.json" > "$S/control_kernels.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 120s "$P" -B "$S/verify_comparison.py" --comparison "$S/comparison.json" --control "$S/p1_control_kernels.json" --output "$S/verification.json" > "$S/verification.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$S/render_report.py" --output "$T/test_report_2026-11-07_transport_estimator.md" > "$S/render_report.log" 2>&1
```

Executed acceptance verifier: **576 PASS, 1 FAIL**, CPython 3.12.13. Expected/actual: reproduce G 27/23 complete groups and rail transport totals (error below 1e−9 ms); E t016 26 groups with distinct b8/b16 buckets and E t040 27 b24 groups; logged native capture grid and b24 interpolation endpoints independently reproduced; five profiled P1 sequence replays per case in pass 2; one profiled control replay per call site; 85/3/88/272 sample counts; raw original row medians reproduced independently by the existing reducer under Python 3.12; loader/current CSV price equivalence; numerical closures ≤0.01 ms/step; analysis-source hashes unchanged, compact evidence below 50 MB, and all pre-existing task files retained. The one FAIL is the initial progress.md snapshot hash, described separately below. Each check and actual value is in `verification.json`. The verifier’s PASS is arithmetic/integrity only, not scientific admission or calibration.

Trace extraction: both commands exit 0, 16 rank files per window, 29 extracted forward records per rank. Comparison/control/extension commands exit 0; the report renderer exits 0 with the report path and byte count recorded in render_report.log. Existing non-monotone-curve warnings are retained in the loader logs; no curve or price was changed to remove them. Initial exploration found no `python` on PATH and an incorrect guessed backend filename; explicit designated interpreters and the actual filename resolved those read-only queries. No failed query is counted as a check. The first complete comparison was refined when P1 control timelines and its into-output API were inspected; these new-file-only corrections preserve the source acquisitions.

One intermediate rerun recorded **577 PASS / 1 inventory FAIL** because `codex_implement_cleanup_inventory.md` appeared after the initial snapshot (mtime 2026-11-07 13:56:28 HKT, 5668 bytes). That file is an unrelated cleanup assignment and was neither created nor edited by this executor. Its writer is not independently identified. The failed receipt/log are preserved as `verification_inventory_fail.json/.log`. The verifier now records concurrent task additions as observations while still checking original input hashes and retention of all pre-existing task files; it does not delete, adopt or silently add an unrelated document to the baseline. The later final rerun has no arithmetic or actual analysis-input failure; it does have the separate progress.md snapshot failure described next.

Concurrent addition observed and left untouched: `task_memory/task_2026-10-15_step5_preview_h800/codex_implement_cleanup_inventory.md`, SHA-256 `cd73cbfc9881b7f5f6b817c66b8b0b2ee44a6583ecd61d488c283d4e9f645a2f`.

The final verifier records **FAIL** for `preserved:progress.md`: its bytes changed concurrently at 2026-11-07 13:56:49 HKT. The current Modification History row and lines 5081–5086 describe the unrelated queued cleanup task. This executor neither wrote nor reverted that record. The file’s writer is not independently identified; the content and timestamps support the inference of a concurrent lead update. This is a shared-task-record snapshot mismatch, not a numerical or analysis-input failure. Original `requirements.md`, `plan.md`, previous reports, source/profile files, frozen inputs and every actual input in comparison.json retain their captured hashes. Claude should audit the concurrent progress/cleanup edits when accepting the scope receipt; the executor cannot restore a task record within its write authorization.

Final failed check `preserved:/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/progress.md`: `{'expected_sha256': '2ca04fa0c709965d968bdf62f326d8fb2ce813d5ee67237aedc32da63524fc44', 'observed_sha256': 'dcb7490ea6de999891e07ecdca8fd910879e3abd50c0c4226fe8c41d5b50b1c9', 'mtime_ns': 1794031009860607056}`.

Full simulator/fidelity/50-scenario runtime tests, G/E calibration reruns, native GPU checks and recollection are **NOT_RUN** and outside this diagnostic assignment. Prior A1–A7 admissions, cloud manifests and ge10 baselines are **inspected retained evidence**, not rerun checks. E raw files were read in place; the existing reader regenerated compact exports only in private scratch. Frozen worktrees and large raw files were not copied or modified.

Raw source locators below use 1-based JSONL lines. O4/O2 denote the original DP4/DP2 directories, P4/P2 the P1 DP4/DP2 directories. The current CSV files are read-only snapshots under `step5-d31-13-payload/data/profiling/network/h200_dgx/step5_tp8_dp{4,2}/summary.csv`. Every selected current CSV line, JSONL row, scenario, pass, payload and group-rank list is retained in the JSON evidence.

O4: `/data/ycfeng/tmp/step5_d31_comm_20261026/downloads/d31_h200_s1_20261026_01/artifacts/collectives`.

O2: `/data/ycfeng/tmp/step5_d31_comm_20261026/downloads/d31_h200_s2_20261026_01/artifacts/collectives`.

P4: `/data/ycfeng/tmp/d31_13_p1_20261102/downloads/d31_13_p1_dp4_20261102a/collectives`.

P2: `/data/ycfeng/tmp/d31_13_p1_20261102/downloads/d31_13_p1_dp2_20261102a/collectives`.

| Source/width | Collective | measurements.jsonl lines | kernels.jsonl duration lines (P1 only) |
| --- | --- | --- | --- |
| O4 b16 | FP8 dispatch | 251, 682, 1357 | unavailable: identities only |
| O4 b16 | BF16 dispatch | 324, 562, 1572 | unavailable: identities only |
| O4 b16 | Combine | 508, 938, 1355 | unavailable: identities only |
| O4 b16 | Matched TP8 all-reduce | 138, 198, 256, 389, 501, 633, 685, 763, 773, 1034, 1145, 1156, 1184, 1204, 1234 | unavailable: identities only |
| O2 b8 | FP8 dispatch | 33, 148, 766, 854, 982, 1095 | unavailable: identities only |
| O2 b8 | BF16 dispatch | 30, 350, 611, 793, 1204, 1218 | unavailable: identities only |
| O2 b8 | Combine | 104, 429, 485, 680, 1114, 1365 | unavailable: identities only |
| O2 b8 | Matched TP8 all-reduce | 47, 56, 135, 145, 197, 251, 300, 335, 370, 421, 426, 439, 461, 469, 472, 482, 507, 541, 544, 568, 674, 703, 750, 754, 764, 795, 848, 851, 874, 938, 1003, 1006, 1097, 1147, 1207, 1223, 1245, 1269, 1317, 1329, 1391, 1393, 1396, 1424, 1436 | unavailable: identities only |
| O2 b16 | FP8 dispatch | 227, 607, 1053 | unavailable: identities only |
| O2 b16 | BF16 dispatch | 272, 572, 1378 | unavailable: identities only |
| O2 b16 | Combine | 458, 934, 1141 | unavailable: identities only |
| O2 b16 | Matched TP8 all-reduce | 134, 167, 330, 427, 467, 483, 600, 636, 644, 899, 1015, 1044, 1058, 1171, 1187 | unavailable: identities only |
| O2 b24 | FP8 dispatch | none at this width | unavailable: identities only |
| O2 b24 | BF16 dispatch | none at this width | unavailable: identities only |
| O2 b24 | Combine | none at this width | unavailable: identities only |
| O2 b24 | Matched TP8 all-reduce | none at this width | unavailable: identities only |
| P4 b16 | FP8 dispatch | 36, 128, 196 | 45 |
| P4 b16 | BF16 dispatch | 53, 73, 186 | 46 |
| P4 b16 | Combine | 26, 116, 159 | 47 |
| P4 b16 | Matched TP8 all-reduce | 13, 23, 31, 41, 44, 84, 96, 120, 129, 130, 168, 182, 190, 208, 209 | 48, 42, 44, 41, 43 |
| P2 b8 | FP8 dispatch | 45, 71, 200 | 35 |
| P2 b8 | BF16 dispatch | 52, 75, 188 | 36 |
| P2 b8 | Combine | 50, 95, 145 | 37 |
| P2 b8 | Matched TP8 all-reduce | 5, 19, 43, 48, 60, 74, 98, 103, 127, 133, 175, 176, 177, 187, 199 | 31, 32, 33, 38, 34 |
| P2 b16 | FP8 dispatch | 36, 128, 196 | 45 |
| P2 b16 | BF16 dispatch | 53, 73, 186 | 46 |
| P2 b16 | Combine | 26, 116, 159 | 47 |
| P2 b16 | Matched TP8 all-reduce | 13, 23, 31, 41, 44, 84, 96, 120, 129, 130, 168, 182, 190, 208, 209 | 48, 42, 44, 41, 43 |
| P2 b24 | FP8 dispatch | 1, 118, 165 | 55 |
| P2 b24 | BF16 dispatch | 16, 109, 201 | 56 |
| P2 b24 | Combine | 46, 119, 163 | 57 |
| P2 b24 | Matched TP8 all-reduce | 6, 15, 33, 56, 66, 79, 88, 100, 113, 117, 153, 161, 172, 173, 198 | 52, 53, 58, 51, 54 |

Sequence native/P1 locators: native complete groups and decoded loads are in `comparison.json:native.*.width_buckets.*.replica_rows`; P1 `sequence_profiled.jsonl` line numbers, replay and pass are in `comparison.json:p1_sequence.*.cases.*.replica_rows`. The raw P1 control timeline field is `per_rank_timeline` with start_us/end_us and no graph-node/correlation ID; the original profiling field is `per_rank_events` containing strings. These inspected schema differences supply the non-identifiability evidence. Neither schema is inferred solely from current source.

## 9. Changes, observations, remaining decisions and review handoff

New files under S: `compare_transport.py` (native/P1 common estimator, original/control event statistics and existing loader prices); `extend_e_window.py` (additional E t040 b24 and explicit current interpolation/native capture receipt); `control_kernels.py` (retained P1 control timelines, provisional TP correspondence, four-part bridge and already-contained residual subset); `verify_comparison.py` (independent existing-reducer reproduction, input integrity, sample and signed closure checks); `render_report.py` (this report from JSON). Outputs: `comparison.json`, `p1_control_kernels.json`, `verification.json`, `scope_before.json`, retained `verification_inventory_fail.json` and eight logs: `comparison.log`, `control_kernels.log`, `extend_e_window.log`, `extract_e_t016.log`, `extract_e_t040.log`, `verification.log`, `verification_inventory_fail.log`, `render_report.log`. This report is the only new task-directory document written by this executor. No existing follow-up script needed a parameter or was edited. This executor made no edits to requirements/plan/progress, previous reports/reviews, the position-routing task, `.pi/`, `.cortexkit/`, attention census, source/profiles or frozen worktrees. The shared progress record changed concurrently, with its snapshot FAIL retained. `scope_before.json` captures the preserved hashes and task-file inventory; no Git commit or task-record update was performed.

**Observations:** original durations are absent; P1 control durations exist; P1 control TP kernels overlap; event prices and profiled control kernels differ materially; P1 sequence/native transport can be compared using the same kernel reducer; G and E retain signed, opposite collective effects; E t040 is b24 and the original price is interpolated. **Inferences not established:** whether original timing-boundary/amortization explains its price gaps; whether profiling or actual replay context causes P1 control/sequence differences; whether native real compute changes communication transport; whether buffer/configuration differences have a deterministic effect.

Existing-data review can further inspect native effective runtime/buffer receipts and the P1 control graph’s call dependencies. Missing original profiled duration/correlation receipts and unprofiled compute-separated per-call controls cannot be reconstructed from event averages. To resolve causality, Claude should propose a paired repeated control/sequence/native-context measurement with explicit call correspondence, payload/buffer/runtime receipts, profiler perturbation checks and DP2/DP4 replication. **Any GPU run or recollection needs YC approval.** Any resulting profile/price change or new modeling term needs YC’s separate decision. Hardware/cluster instability residuals remain unmodeled even if further RCA explains them.

Claude should inspect the common reducer and matched TP exclusion, the capture-width/load choice (especially E b24 interpolation), the P1 API adapter and same-buffer limitation, original vs P1 raw schema, overlapping TP control chronology, all signed source/estimator/context/remaining rows and the exact category labels. Rerun the bounded verification/render commands; recreate E compact exports with the recorded reader only if scratch is unavailable. The scientific parts left unresolved are part of the delivered evidence finding, not a silent assignment omission. Claude must review the concurrent task-record drift as well as the scientific findings. Final acceptance remains with Claude.
