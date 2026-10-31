# D31 Item 2b: close the measured H20064 width64 domain

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Independent design review accepts34/2 inputs and seven width64 partitions; retain other42 decode partitions. |
| 2026-10-31 | Prepare the next measured slice from completed original support and its independent missing-key classification. |

## Required outcome

The completed original balanced-schedule support has20 unmeasured DECODE source operator keys at gathered width64, source physical16/live0,1,15,16 (5810 queries), plus one unsupported ordered vector `[0,0,0,0,0,0,0,0,3,3,3]` (70 queries across ranks0,8,16,24; four deduplicated keys). The two BF16 gating-linear width96 CV rejections, four PREFILL source gaps and all L2 limits stay outside this measurement. Original held-outs remain evaluation-only. This is an Item2b operator measurement, not an E2E result.

## Source identity and smallest compatible input

The existing selected-scope check in `step5_operator_training_rows` requires one original native source receipt per operator/native partition, including its profile generation. Role selection359e142a separates P from D but does not permit mixing generations inside the same DECODE width. A new width64 measurement cannot simply be appended to original width64 rows. No receipt relabeling or identity relaxation is proposed.

Prepare one complete replacement generation for DECODE KERNEL_ONLY width64 only. Reuse the original full observed inputs and `moe_curve_selection.read_demands`, `select_training`, and `heldout_inputs`. For that width, require every observed source key and ordered count vector from the completed original query stream; do not use previous-generation supported counts to claim the new generation covers them. Existing greedy source selection and ordered-count domain selection minimize actual input records. All other widths and both PREFILL inputs keep their original generations. Required overlap within width64 exists solely to retain a compatible complete partition, not to retry rejected inputs until CV passes. Review must verify that the native partition key actually includes gathered width and that retained widths are independently selectable before launch.

A fresh training measurement may use a recorded workload input containing the missing vector. It must not use a previous held-out CSV row as training. Original held-out receipts and results remain immutable and their reuse does not establish new independent accuracy. The new evaluation set must document input/semantic overlap, source-order variants, and whether it contains genuinely unseen ordered counts/histograms.

## Concrete selected inputs

The existing selector returns34 training inputs and2 evaluation-only inputs, all gathered width64:2448 training and144 evaluation physical CSV cells. There are11 actual source launch keys and174 distinct observed ordered vectors; the34 selected inputs provide160 distinct vectors whose existing convex domain covers all174. Five inputs are selected for exact source launches and29 for count-domain coverage. No previously supported vector is granted support in this replacement generation before measurement. This is the existing selector output, not proof of a globally minimal set.

Evaluation origin is `h200_64_decode_02319`, absent from the new training IDs, with its source-order variant. Selection identifies2 ordered counts absent from new training; actual feature novelty and estimator accuracy remain native post-collection checks. Source input equality, original held-out isolation and the zero-count all-dummy/active distinction require review before launch.

## Independent review disposition

Codex/Goodall accepts the concrete design with zero unresolved blocking findings. Width belongs to `selected_native_metadata` and the composite partition, not the bare native-binding string. Same-width append, source-only replacement and duplicate width64 registries cannot preserve current paired-source ownership. All seven width64 partitions must share the new real receipt; the other42 DECODE partitions and both PREFILL inputs remain original. Exact source inputs and per-lane position multisets show no new train/heldout or original-heldout overlap. The two new heldouts represent one independent input and a source-order control, with2 unseen ordered vectors and1 unseen histogram. Actual feature novelty and numerical qualification remain pending. Review artifacts are retained beside this step's test report.

## Execution and acceptance

Use the existing `moe_curve_stage.py` with the pinned position-cyclic image/source listing and offline dependency site. Only DECODE record_function, one non-preemptible H200 on step_main, fresh stage/run directory. Reuse existing warmup/repeat/timer/L2 settings. Parent executes verify and all generated dry runs before local personal StepMind submission; no Pi login. Review the concrete selection and retained-source binding before GPU execution.

After natural completion, verify device/source/terminal receipts and exact planned physical cells; apply unchanged20-sample/CV<=5% admission. Fit only new width64 partitions. Preserve rejection and count-domain failures. A new file set keeps old non-width64 rows byte-identical and replaces width64 entirely with qualified new rows carrying their original new receipt. Reuse other fitted models where their exact identities match; query affected width64 support before any whole actual position-priced run. No source scaling, inferred missing value, whole-step table, timer repair, new core interface or blanket retest is included.

The width64 slice is complete when native observations and independent quality/domain review establish its finite coverage or explicitly retain residual gaps. It does not close the separate width96/PREFILL/L2 blockers, dispatch validation, position-priced schedule or clean G/E gates.

## Artifacts

Original result and review: `evidence/d31_item2b_decode_collection_20261031/h20064_support01/` and `h20064_support_review01/`. Proposed selection: `/data/ycfeng/tmp/d31_h20064_width64_20261031_01/`; selection is CPU planning only and does not fit models or rerun support predictions.
