# GroupedGEMM operator accuracy comparison

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-25 | Recorded the experiment request and fixed the scope. |

## [Original Request]

我希望对 LLMServingSim 当前 native groupedgemm 和 Frontier 的 GroupedGEMM 各自2套方案的准确率进行合理地实验对比，使用vllm0.28.0（参考dsv4的vllm镜像版本）或者v0.10.2（老版本），由你来决定。目的是对比分析2个方案的优劣。请你创建tickets，设计对比方案。要求减少不必要的harness，尽快给出结果结论。

- Compare two simulator approaches: current LLMServingSim native lookup/interpolation, and Frontier generic lookup/random forest. Show Frontier's 14-feature and 2-feature configurations separately. Exclude LLMServingSim legacy/ISPASS tables, Frontier's DSV4-specific lookup and E2E routing prediction. Feed actual routing-derived features to all three methods.
- Use vLLM **0.10.2**. Archived H200 EP4 timings contain both feature sets and source receipts. Do not combine them with RTX/0.31 or v0.28 DSV4 measurements. Use the [earlier source audit](../task_2026-11-24_reviewer_moe_comm_questions/llmservingsim_grouped_gemm_comparison.md) only for algorithm definitions.
- Deliver local tickets and a first comparison where the existing measurements permit it; keep full vLLM expert call and strong-skew verification explicitly separate. No GPU allocation is required to deliver this design and first result.
