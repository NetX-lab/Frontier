# 01: Measure prediction error on held-out four-kernel timings

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-25 | Specified and completed the shared-table comparison. |

**What to build:** A comparison that can be reproduced on CPU against measured H200 vLLM 0.10.2 GroupedGEMM timings, with identical training and scoring rows for each approach. See [fixed protocol](../plan.md) and [results](../test_report_2026-11-25_grouped_gemm_holdout.md).

**Blocked by:** None (can start immediately).

**Status:** done

- [x] Verify the table receipt, hardware, model, expert TP/EP, timing unit, kernel boundary, sample count and presence of all three predictors' inputs. Cross-check native lookup, interpolation and refusal against published examples without running the external checkout.
- [x] Group by N; fit all three methods on the same 113 points per policy; score 676 points without reusing any training lengths. Preserve all test rows and reasons for refusal in [holdout.csv](../holdout.csv).
- [x] Report paired common-set errors, coverage, own-support errors, small/medium/large N, random versus balanced, two tail lengths, feature collisions and measurement dispersion. Identify which conclusions need the full expert call or controlled skew.
