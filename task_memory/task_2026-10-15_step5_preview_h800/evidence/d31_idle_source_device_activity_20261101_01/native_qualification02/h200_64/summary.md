# H20064 native qualification 02 completion archive

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Archive candidate-only local qualification deliverables and observed limits. |

Task ID: `D31.11a-native-qualification-h20064-02`.

## Overview

Completed the sole CPU-local immutable-input analysis -> full-frame export -> standard consumer -> candidate fit chain on clean `604385e0447c5d8bbe177ca941439f8b5b8b9a93`, preserving the approved device pricing and exact R2. All 21 source blobs match accepted main `083f1ac1`. No source, parent records, runtime, platform or cloud operation was performed.

## Deliverables

- Scratch root: `/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64`.
- Qualified CSV: `/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/qualified/h200_64/prefill/moe.csv.gz`, SHA-256 `9b0d9a7e59a0f6dfc57c35bdf7e9cc79294c97f25d4dcf0f61573d45148b3a40`.
- Persistent evidence root: `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/h200_64`.
- Report: `test_report_2026-11-01_h20064_native_qualification02.md` in that evidence root. Exact native/statistical/quality/cache/query receipts and original compressed heldout tables are retained beside it. `artifact_index02.json` enumerates exact artifact SHA/bytes.

## Validation

- All 216 physical cells / 4,320 paired samples / 252 applicable operator statistics pass exact local receipt recomputation and primary trace-SHA binding.
- Train: 84/84 admitted operators, all 72 complete physical frames retained, 123 native columns unchanged. Heldout: 167/168 quality-admitted operators, all 168 original rows preserved and supported. Joint heldout physical admission is 143/144 and changes no individual verdict.
- Seven candidate partitions / 14 duration-count models preserve exact source, configured PREFILL role, feature/target/count/layer identities and fitted state. Seven count pickle copies are byte-identical; seven duration pickle copies are republished by the existing warm paired writer with independently serialized state unchanged. The initial byte-assumption audit failure and corrected evidence are retained; no fit replay occurred.
- 167/167 qualified heldout predictions are within 10%, maximum error 4.569892473118289%, kernel-count mismatches 0. Gate/topk/GEMM/quantize maximum qualified errors are 1.4035087719298064% / 4.213388054467022% / 0.6750185073936432% / 4.569892473118289%.
- All 60 exact former cause-A queries, five operator/layer keys, pass native/width/physical-live/context-bound candidate support. Source-allocation pair comparison retains 84 paired rows and preserves global live positions.

## Open and deferred

Primary/analyzer numerical acceptance remains pending. The package contains no native same-physical active `(1,1)` gate measurement; those queries explicitly reject instead of sharing idle `(1,0)` prices. Current complete Simulator position coverage, runtime publication, routing review and clean G/E are not established or attempted here. One original heldout active topk observation remains rejected by unchanged CV/R2 and is retained for evaluation.
