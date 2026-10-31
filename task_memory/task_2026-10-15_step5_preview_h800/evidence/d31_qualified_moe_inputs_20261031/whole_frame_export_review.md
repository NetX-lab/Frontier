# Whole-frame admission: independent preparation review

The proposed rule is compatible with the inspected physical-row contract: retain a source frame only when every applicable operator observation passes the unchanged quality rule. Keep the entire retained CSV row unchanged. This preserves all existing CV exclusions and may conservatively exclude additional qualified observations from the same frame. A gathered frame contains one grouped-GEMM observation, so its admission is unchanged by this conjunction. No schema, core behavior, masked statistics, synthetic price or quality relaxation is needed.

The production `filter_moe_operator_rows` requires the complete native typed-target set and positive finite paired median/kernel count for every applicable operator. Blank or masked values for an applicable source operator violate that contract. Using raw source frames without prior quality exclusion can restore rejected observations because the production trainer does not perform D31's CV admission itself.

I independently scanned the six completed training observation reports once. Every source frame has its complete applicable operator set (three FP8 operators or two BF16 operators); every gathered frame has one grouped-GEMM observation. The conjunction totals agree exactly with `frame_admission02.json`:

| Case / role / family | Retained physical frames | Rejected frames | Additional absent source keys |
| --- | ---: | ---: | ---: |
| H20032 / P / CUDA_EVENT | 34/36 | 2 | 1 |
| H20032 / P / KERNEL_ONLY | 33/36 | 3 | 1 |
| H20032 / D / KERNEL_ONLY | 12278/12456 | 178 | 12 |
| H20064 / P / CUDA_EVENT | 66/72 | 6 | 1 |
| H20064 / P / KERNEL_ONLY | 69/72 | 3 | 0 |
| H20064 / D / KERNEL_ONLY | 11095/11520 | 425 | 2 |

Role-aware `check_frame_impact02.py` matches the lost keys against existing queries using role, method, layer, gathered width, operator, physical/live source rows and gating context. Its recorded result is 14/3 additional absent keys, touching 261/12 groups respectively, with zero previously complete groups lost: 3348/2668 remain. This reviewer checked the matching code and result arithmetic, but did not independently reread the original full query streams. `impact01` is invalid because it omitted role and is superseded.

This is sufficient to proceed with compatible-input preparation, with no new unconditional design finding. The full physical-cell identity must remain scoped to its case, role and original generation when exporting; do not combine rows or generation receipts to repair absent keys. New width64 results are outside the six-record evidence above and must be assessed separately.

The observed absence of newly incomplete original groups is a source-support statement only. Changed source observation subsets can change exact-key means, fitted estimators and model identity even where key presence is unchanged. Old source models, numerical accuracy and heldout claims cannot be automatically reused. Reuse is justified only after checking identical admitted observations and full model identity for the unchanged partition. Main owns any later export, fit, finite re-evaluation and schedule verification; this review performs none of those actions. Original width96/PREFILL/L2 limitations remain.

Evidence: `whole_frame_review_metrics.json`, main's `frame_admission02.json` and the two role-correct `h200_*_frame_impact02.json` files. No raw original timing CSV or original support prediction was rerun.

## Concrete design disposition

Reviewed `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/design_2026-10-31_item2b_qualified_moe_inputs.md` (SHA256 `2575cfaf9a116d21867aea61ccd10104a6dc94807fbe677471655f849a4aaf09`). No unresolved blocking finding in this task-only export design. Its statement that previously complete 3348/2668 groups lose no source-key availability is correctly limited to the recorded original balanced schedule. It does not establish complete model support, equality of timing predictions, unchanged fitted statistics, or new accuracy. Section Export and validation plan step 3 explicitly requires exact observation/cache identity for reuse and fresh evidence for changed source subsets. This review authorizes no action beyond the user's existing scope; no export, fit, generation override or core edit was performed.
