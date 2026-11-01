# D31.11a H20064 native qualification 02

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Record assigned CPU-only qualification scope. |

## [Original Request]

Task ID `D31.11a-native-qualification-h20064-02`: qualify the newly measured full H20064 PREFILL CUDA_EVENT package from `exp-1101-171832-859428`, using clean source `604385e0447c5d8bbe177ca941439f8b5b8b9a93`. Reuse existing analysis, full physical-frame export, standard consumer and candidate-fit mechanisms. Device pricing applies only to configured PREFILL/CUDA_EVENT/source-owned/actual live-zero rows, includes kernels and copies, and preserves exact native/width identity. R2 is unchanged: CV <= 0.05 OR kernel_count == 1, median < 0.010 ms, exact std <= 0.001 ms. Never use heldout training rows, old event or diagnostic prices, or promote runtime prices. All work is CPU-local, with no platform, cloud, SSH, network, credentials, worker-log access, further delegation, source edits, parent task-record edits, or Git commits. Report per-operator admission, full-frame exclusions, heldout error/coverage and paired duration/count/cache identity. Exact former cause-A support is checked only against retained exact-query evidence; unavailable proof stays pending. Final numerical acceptance belongs to the primary and analyzer.
