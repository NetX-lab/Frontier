# GroupedGEMM accuracy comparison: design and first results

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-25 | Archived the experiment design, empirical holdout and pending direct measurement. |

The design and first CPU evaluation are complete. vLLM 0.10.2 was selected because a published H200 Qwen3-235B-A22B EP4 table records timing, local load statistics and global padding on the same workloads. The 0.28.0 DSV4 image is version-pinned, but no matching reusable BF16 measurements were established for this question. No new GPU allocation or full simulator run was needed.

| Ticket | Status | Deliverable |
| --- | --- | --- |
| [01](tickets/01-four-kernel-comparison.md) | done | Fair comparison of three estimators on held-out timing for four local compute kernels. |
| [02](tickets/02-full-expert-skew.md) | ready-for-agent; unmeasured | A one-GPU direct whole-call experiment: two equal-budget fits, six matched route pairs and two coverage probes, 54 measured route cases total. All route geometries were verified on CPU. |

- [Fixed protocol](plan.md), [verification and results](test_report_2026-11-25_grouped_gemm_holdout.md), [per-point predictions](holdout.csv), [reproduction script](../../tests/comparison/calibration/grouped_gemm_holdout.py).
- With 113 balanced training points, native covered 273/676 held-out cases and Frontier 14/2 covered 676/672 respectively. Common-set median absolute percentage errors were 0.40%, 0.50%, 0.53%; MAE was 22.55, 20.14, 26.12 µs. There is no consistent winner across those metrics.
- With the same training count but 56 random routes replacing 56 balanced routes, native covered 577/676 and gave the lowest common-set error (MAE 28.82 µs, vs 45.58 and 43.27 µs). Frontier's broader coverage persisted. These results compare predictor rules with the same calibration labels and known routing features. They do not establish accuracy of either shipped simulator end to end, of its original calibration grid, or of a whole expert call under strong skew.
