# D31 Item 2b: preserve admission when exporting MoE inputs

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Inspect the existing CSV consumer and quantify conservative whole-frame admission from completed reports. |

## Required behavior

The existing finite analyzer admits each operator independently. A raw source-local physical CSV row contains all applicable gating and quantization observations, some of which can fail D31.5 while others pass. The production shared trainer consumes those complete rows without the task's CV filter. Passing the original raw CSV would therefore reintroduce rejected observations. Removing individual timing fields or typed contracts is incompatible with `filter_moe_operator_rows`, which requires the complete applicable physical scope.

Use the existing CSV representation and role-specific input paths. Export a physical row only if every applicable operator observation on that row passes the original20-sample/CV<=5% rule. Keep every field of retained rows unchanged and preserve original raw CSVs and rejection reports separately. Held-out rows never enter exported training inputs. No new core flag, metadata schema, selector, source identity or quality threshold is proposed.

## Observed effect on existing generations

The preparation reads completed `observations.csv` reports and frozen training-input JSONs; it does not rerun native profiling, fitting or model support.

| Case / role / method | Physical train cells | Jointly qualified cells | Additional absent source keys |
| --- | ---: | ---: | ---: |
| H20032 PREFILL CUDA_EVENT | 36 | 34 | 1 |
| H20032 PREFILL KERNEL_ONLY | 36 | 33 | 1 |
| H20032 DECODE KERNEL_ONLY | 12456 | 12278 | 12 |
| H20064 PREFILL CUDA_EVENT follow-up | 72 | 66 | 1 |
| H20064 PREFILL KERNEL_ONLY | 72 | 69 | 0 |
| H20064 original DECODE KERNEL_ONLY | 11520 | 11095 | 2 |

The additional source-key losses occur only in already incomplete original input/mode groups:261 groups for H20032 and12 for H20064. The previously complete3348/2668 groups lose no source-key availability. This is a key-availability statement, not recomputed support or timing validation. The first task-only impact calculation omitted role and incorrectly transferred a PREFILL exclusion to DECODE; `frame_impact02` includes role and supersedes that diagnostic. Both records remain on file.

Current width64 measurement is independent and continues unchanged. Its eventual replacement must receive the same whole-frame assessment; the original H20064 width64 rows must be removed in full when a new compatible generation is selected. This preparation does not approve that selection before native quality and independent review.

## Export and validation plan

1. Independent review checks the production consumer contract, unchanged source identities, held-out isolation and the finite whole-frame selection above.
2. Stream retained raw records into new per-role/per-method CSVs. Standard `.csv.gz` compression may be used if the existing pandas consumer is directly verified; no custom reader is needed. Preserve immutable original generations and record source paths plus exact retained physical-cell identities.
3. Validate the exported physical cells, every applicable operator's original quality verdict, full typed/source metadata and training-input ownership. Reuse unchanged operator models only when the existing cache key and selected training observations match exactly. Changed source subsets require the normal trainer and fresh numerical/support evidence; original analyzer results cannot be relabeled as the exported tables' results.
4. Keep independent source96/PREFILL/L2 gaps explicit. Complete compatible inputs, actual position-priced schedule support and routing review remain prerequisites for clean G/E.

This plan concerns MoE input assembly only. It does not reopen native variance experiments, publish prices, switch routing, or establish E2E accuracy. D31.10 remains unchanged.

## Preparation evidence

`/data/ycfeng/tmp/d31_h20064_width64_20261031_01/check_frame_admission01.py`, `frame_admission02.json`, `check_frame_impact02.py`, and `h200_{32,64}_frame_impact02.json`. Commands: `ulimit -Sv 31457280`, then each script through `timeout 60s python3 -B`. Both complete with exit0. Output and source review remain preparation for the actual exporter.
