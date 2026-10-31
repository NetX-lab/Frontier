# D31 Item 2b PREFILL numerical admission — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Retain four completed analyses and actual observed PREFILL support gaps; distinguish finite evidence from price admission. |

## Result

Collection, analysis and bounded Codex review PASS for all four original PREFILL packages; see review_2026-10-31_item2b_prefill_admission.md. Numerical input admission remains INSUFFICIENT_EVIDENCE. All 540 physical native CSV rows reconcile with their frozen inventories and cloud/local hashes. Of 630 operator observations, 560 pass the original sample-count, positive integral kernel-count, duration-statistics and CV <=5% checks. Held-out support is 342/378; 331 held-out observations are both supported and quality-passing, with zero kernel-count prediction mismatches.

| Package | Physical rows | Quality passes/observations | Supported/held-out | Quality-passing supported | Maximum relative duration error in that subset |
| --- | ---: | ---: | ---: | ---: | ---: |
| h20032_prefill_cuda_event | 108 | 113/126 | 76/84 | 75 | 4.9129% |
| h20032_prefill_kernel_only | 72 | 78/84 | 40/42 | 39 | 1.5158% |
| h20064_prefill_cuda_event | 216 | 207/252 | 142/168 | 136 | 1.9224% |
| h20064_prefill_kernel_only | 144 | 162/168 | 84/84 | 81 | 2.5965% |

The held-out measurements have zero non-exact ordered-count predictions and zero estimated active predictions. Exact-count/source-key evidence does not establish unseen active-count generalization. The earlier finite BF16 active error 12.6176% remains visible; no new clean G/E acceptance follows from this analysis.

## Predicted versus native measurements

The worst quality-passing, supported held-out row in each family is shown below. Errors are absolute, using the native measurement as the denominator; no denominator is zero.

| Package and operator | Predicted ms | Native ms | Absolute error ms | Relative error |
| --- | ---: | ---: | ---: | ---: |
| h20032_prefill_cuda_event: moe_input_quantize | 0.068127997 | 0.071647998 | 0.003520001 | 4.9129% |
| h20032_prefill_kernel_only: moe_grouped_gemm | 0.011027156 | 0.010862500 | 0.000164656 | 1.5158% |
| h20064_prefill_cuda_event: moe_gating_routing_topk | 0.045712002 | 0.046608001 | 0.000895999 | 1.9224% |
| h20064_prefill_kernel_only: moe_gating_routing_topk | 0.014540875 | 0.014928500 | 0.000387625 | 2.5965% |

## Actual observed PREFILL support

The unchanged coverage/runtime selector loads the newly fitted PREFILL models and queries the already completed original balanced-workload source inputs, with the original per-forward graph modes. This is an actual original-schedule demand check, not a new position-priced simulation.

| Case | Supported/queries | Unique missing queries | Initialization limitation |
| --- | ---: | ---: | --- |
| H20032 | 116/126 | 5 | BF16 KERNEL_ONLY gathered width2 lacks qualified paired moe_gating_linear |
| H20064 | 368/420 | 5 | BF16 CUDA_EVENT gathered width6131 lacks qualified paired moe_gating_routing_topk |

H20032 has four missing exact CUDA_EVENT source-local physical/live keys plus one absent qualified operator. H20064 has three exact source-local key misses and two query rows for one absent paired operator. Missing keys, queried native partitions, graph modes, and source/live widths are retained in each case's missing_queries.json and queries.jsonl. Decode coverage and the actual position-priced schedule have not been checked.

## Commands and environment

Repository source remains equivalent to clean commit16d83e797ec6f8d6c2041f97455a94a1e8f3212e. Runtime Python is /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python, Python3.10. Native packages use the pinned position-cyclic CUDA13 image, H200 step_main, personal i-fengyicheng auth, one non-preemptible GPU each. Original collection.json records exact analysis argv, timestamps, exit0 and raw personal-cloud CSV paths; retained reports preserve their SHA256 and full-original-summary hash.

The sole original collector invokes tests/integration/step5_pd/moe_curve_analysis.py once per original package. Do not rerun those completed fits. The local support commands were:

```bash
ulimit -Sv 31457280
export PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_direct_profiling_20261031_01/check_prefill_support01.py h200_32
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_direct_profiling_20261031_01/check_prefill_support01.py h200_64
```

The first auxiliary invocation failed on an invalid network-device identifier and wrote no successful support result. The retained failed script/log preserves that error. The corrected script reads existing DEVICES/CASES and completes support02; no simulator or measurement behavior was changed.

Evidence: evidence/d31_item2b_prefill_admission_20261031. Native large CSVs remain under the original individual /mnt/codesign-exp/ycfeng/frontier/step5_profiling/<run_id> paths; the evidence stores collection receipts, compact summaries, observations and predictions. No price publication, routing switch, source change or default fidelity rerun occurred. Reuse the completed77/77 and519/519.
