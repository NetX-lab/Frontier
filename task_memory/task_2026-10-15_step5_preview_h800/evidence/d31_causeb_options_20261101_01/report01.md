# D31 cause-B admission scenarios

## Observations and limits

- Population is exactly classify01 train/source_local: 712 KERNEL_ONLY failures and 18 CUDA_EVENT failures. Every failure is CV-only with 20 samples.
- All seven original training CSV reads fail with FileNotFoundError. No original cloud files are accessed. Qualified gzip headers retain mean/std, but those files cannot restore excluded rows.
- Exact std values and their exact quartiles are unavailable. Every std column below is explicitly a proxy or a mathematical bound, never an observed std.
- H20064 DECODE loads only retained failure verdicts from the original and width64 generations; its complete passing denominator is unavailable.

## Q1: failure distribution (inference: CV × median proxy)

Units are microseconds. Quartiles use linear interpolation at (n−1)p. Full per-row case/role/operator/group/kernel-count/median/CV and unavailable exact std are in failing_rows01.csv and result01.json.

| Case | Role | Method | Operator | n | min | Q1 | median | Q3 | max |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h200_32 | DECODE | KERNEL_ONLY | moe_gating_linear | 178 | 0.170893 | 0.293981 | 0.326307 | 0.382722 | 0.478790 |
| h200_32 | PREFILL | CUDA_EVENT | moe_gating_linear | 2 | 9.215340 | 9.471767 | 9.728195 | 9.984622 | 10.241049 |
| h200_32 | PREFILL | CUDA_EVENT | moe_gating_routing_topk | 2 | 43.890056 | 45.065433 | 46.240809 | 47.416186 | 48.591562 |
| h200_32 | PREFILL | KERNEL_ONLY | moe_gating_linear | 3 | 0.282068 | 0.313993 | 0.345919 | 0.364260 | 0.382602 |
| h200_64 | DECODE | KERNEL_ONLY | moe_gating_linear | 416 | 0.156900 | 0.258798 | 0.302861 | 0.348878 | 0.522587 |
| h200_64 | DECODE | KERNEL_ONLY | moe_input_quantize | 112 | 0.100952 | 0.118863 | 0.126887 | 0.140328 | 0.226299 |
| h200_64 | PREFILL | CUDA_EVENT | moe_gating_linear | 6 | 6.882666 | 7.833600 | 8.597776 | 11.678114 | 12.991426 |
| h200_64 | PREFILL | CUDA_EVENT | moe_gating_routing_topk | 6 | 33.339933 | 36.348794 | 40.903260 | 44.505067 | 58.875483 |
| h200_64 | PREFILL | CUDA_EVENT | moe_input_quantize | 2 | 3.742547 | 4.257771 | 4.772994 | 5.288218 | 5.803442 |
| h200_64 | PREFILL | KERNEL_ONLY | moe_gating_linear | 3 | 0.209539 | 0.265638 | 0.321737 | 0.349384 | 0.377031 |

CV is std/mean, not std/median. For CV c and median m, |mean−median|≤std yields cm/(1+c)≤std≤cm/(1−c) when c<1. The upper bound is not finite from these retained statistics when c≥1. Bounds and all 18 CUDA_EVENT rows are in the JSON.

## Q2: row rescue scenarios

| Case | Role | Method/operator | R1 guaranteed/proxy/possible | R2 | R3 |
| --- | --- | --- | ---: | ---: | ---: |
| h200_32 | DECODE | KERNEL_ONLY/moe_gating_linear | 174/178/178 | 178 | 178 |
| h200_32 | PREFILL | CUDA_EVENT/moe_gating_linear | 0/0/0 | 0 | 0 |
| h200_32 | PREFILL | CUDA_EVENT/moe_gating_routing_topk | 0/0/0 | 0 | 0 |
| h200_32 | PREFILL | KERNEL_ONLY/moe_gating_linear | 3/3/3 | 3 | 3 |
| h200_64 | DECODE | KERNEL_ONLY/moe_gating_linear | 412/414/416 | 416 | 416 |
| h200_64 | DECODE | KERNEL_ONLY/moe_input_quantize | 112/112/112 | 112 | 112 |
| h200_64 | PREFILL | CUDA_EVENT/moe_gating_linear | 0/0/0 | 0 | 0 |
| h200_64 | PREFILL | CUDA_EVENT/moe_gating_routing_topk | 0/0/0 | 0 | 0 |
| h200_64 | PREFILL | CUDA_EVENT/moe_input_quantize | 0/0/0 | 0 | 0 |
| h200_64 | PREFILL | KERNEL_ONLY/moe_gating_linear | 3/3/3 | 3 | 3 |
| **Total** | | | **704/710/712** | **712** | **712** |

| Rule | cause-B keys: all excluded frames pass | cause-A keys rescued | CUDA_EVENT rows rescued |
| --- | ---: | ---: | ---: |
| R1 | 19/19 (H20032 14/14; H20064 5/5) | 0/10 | 0/18 |
| R2 | 19/19 (H20032 14/14; H20064 5/5) | 0/10 | 0/18 |
| R3 | 19/19 (H20032 14/14; H20064 5/5) | 0/10 | 0/18 |

All KERNEL_ONLY failures have exactly one kernel, so R3 adds nothing beyond R2 in this population. R1 has eight undecidable rows outside the missing-key rescue requirement:

| Row ID | Case | Frame | Median us | CV % | Proxy std us | Std lower/upper us |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 24 | h200_32 | h200_32_decode_00127/3-87/source_local/1/None | 3.727500 | 12.059388 | 0.449514 | 0.401139/0.511156 |
| 68 | h200_32 | h200_32_decode_00729/3-87/source_local/0/None | 5.776000 | 8.124232 | 0.469256 | 0.433997/0.510750 |
| 72 | h200_32 | h200_32_decode_00886/3-87/source_local/0/None | 7.456000 | 6.421538 | 0.478790 | 0.449899/0.511645 |
| 169 | h200_32 | h200_32_decode_03304/88-90/source_local/0/None | 4.048000 | 11.160392 | 0.451773 | 0.406415/0.508526 |
| 324 | h200_64 | h200_64_decode_00961/3-87/source_local/1/None | 8.928000 | 5.567924 | 0.497104 | 0.470886/0.526415 |
| 382 | h200_64 | h200_64_decode_01379/3-87/source_local/0/None | 5.744000 | 8.073568 | 0.463746 | 0.429102/0.504475 |
| 537 | h200_64 | h200_64_decode_00907/88-90/source_local/2/None | 9.088000 | 5.517700 | 0.501449 | 0.475227/0.530733 |
| 547 | h200_64 | h200_64_decode_01221/88-90/source_local/0/None | 5.728000 | 9.123373 | 0.522587 | 0.478895/0.575051 |

## Q3: failures not rescued by any candidate

| Population | Not rescued by R1/R2/R3 combined |
| --- | ---: |
| KERNEL_ONLY train/source_local | 0; all 712 are guaranteed to pass R2/R3 |

## Q4: per-forward sensitivity (inference, not actual prediction error)

Use 85×std for group 3–87 and 3×std for group 88–90. This is a perfectly correlated one-standard-deviation sensitivity scenario, not a hard error/confidence bound. Different profile rows are alternative input states; do not sum them across a forward.

| Rules | Case/role/operator | Max proxy us | Conservative conditional upper us | Measured reference | Proxy / upper % |
| --- | --- | ---: | ---: | --- | ---: |
| R1 | h200_32/DECODE/moe_gating_linear | 40.697137 | 42.500000 | 41.500 ms (progress.md:2195) | 0.098065/0.102410 |
| R1 | h200_32/PREFILL/moe_gating_linear | 29.403093 | 33.134119 | No matched PREFILL reference used | N/A |
| R1 | h200_64/DECODE/moe_gating_linear | 42.253860 | 42.500000 | 56.749 ms (summary.md:413) | 0.074457/0.074891 |
| R1 | h200_64/DECODE/moe_input_quantize | 19.235442 | 21.630174 | 56.749 ms (summary.md:413) | 0.033896/0.038116 |
| R1 | h200_64/PREFILL/moe_gating_linear | 32.047652 | 36.478566 | No matched PREFILL reference used | N/A |
| R2/R3 | h200_32/DECODE/moe_gating_linear | 40.697137 | 43.489855 | 41.500 ms (progress.md:2195) | 0.098065/0.104795 |
| R2/R3 | h200_32/PREFILL/moe_gating_linear | 29.403093 | 33.134119 | No matched PREFILL reference used | N/A |
| R2/R3 | h200_64/DECODE/moe_gating_linear | 42.253860 | 44.745240 | 56.749 ms (summary.md:413) | 0.074457/0.078848 |
| R2/R3 | h200_64/DECODE/moe_input_quantize | 19.235442 | 21.630174 | 56.749 ms (summary.md:413) | 0.033896/0.038116 |
| R2/R3 | h200_64/PREFILL/moe_gating_linear | 32.047652 | 36.478566 | No matched PREFILL reference used | N/A |

- `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/progress.md:2195`: `- Forward body (span minus prefix) against Frontier: 41.5–42.3 against 43.14 ms at 9 requests,`
  Lower endpoint of measured 41.5-42.3 ms forward-body range, at 9 requests per engine; diagnostic, not clean E2E.
- `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/summary.md:413`: `closure <0.007 us. Native body medians are 56.749–59.018 ms. Collective/wait and kernel-gap`
  Lower endpoint of measured 56.749-59.018 ms native body medians; instrumented diagnostic, not clean E2E.

## Q5: admission locations (read-only inspection)

| Path:line | Relationship to changing the rule |
| --- | --- |
| `tests/integration/step5_pd/moe_curve_analysis.py:69-90` | Direct MoE row admission: mean/median/std/kernel_count already available; CV test at 87-88. |
| `tests/integration/step5_pd/moe_curve_analysis.py:153-160,246,252-253` | Shared quality result consumed; CLI requires max_cv<=0.05. OR exceptions need not change the CV ceiling. |
| `tests/integration/step5_pd/moe_qualified_models.py:356-357` | Production qualified input rechecks shared observation_quality with 20 samples/max_cv=0.05; shared OR logic would propagate. |
| `tests/unit/test_step5_moe_curve_analysis.py:16-29` | test_cv_boundary_and_each_invalid_statistic_are_retained pins CV=0.05 pass / 0.050001 fail and other invalid statistics. |
| `tests/unit/test_step5_moe_curve_analysis.py:76-114` | test_shared_fit_excludes_rejected_rows_and_heldout_values pins quality filtering and heldout isolation. |
| `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_scheduler_geometry_20261101_01/missing_key_causes01/classify01.py:35-38,45-47,49-75` | Frame identity and source-key exclusion mapping used here, not the row-admission implementation. |
| `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_qualified_moe_inputs_20261031/export_qualified_frames01.py:38-42,65-74` | Whole-frame export uses all original admitted flags; observations/exports must be regenerated after any approved rule change. |
| `/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/h20064_decode_preparation01/prepare_assembly.py:64-85,169` | H20064 merged DECODE keeps original failure verdicts and joint frame policy. |
| `tests/integration/step5_pd/gating_live_domain_probe.py:153-154` | Separate gating probe quality using plan[max_cv]; not the classifier population path. |
| `frontier/profiling/step5/rows.py:42-55` | Separate attention stability gate combines CV and median disagreement; not MoE row admission. |
| `frontier/profiling/step5/main.py:41,54-55` | Separate attention max_time_cv default/validation; not required for a MoE-only rule change. |
| `frontier/profiling/step5/job.py:98,199` | Separate attention launch arguments max-time-cv=0.05; not required for a MoE-only rule change. |

## Validation

PASS: result/CSV row identities and counts, CV-only/20-sample population, zero CUDA_EVENT rescues, R1 interval counts, all 19 cause-B frame restorations, zero cause-A restorations, and all R2/R3 KERNEL_ONLY upper std bounds below 1 us.
Exact command: `ulimit -Sv 31457280; timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_causeb_options_20261101_01/verify_and_report01.py`.
Python 3.10.6; stdlib only. No repository writes, model refit, GPU/platform/cloud operation, or threshold recommendation.
