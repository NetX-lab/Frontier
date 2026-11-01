# H20064 PREFILL native device-activity qualification 02

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Archive CPU-local qualification/export/consumer/candidate results. |

Task ID: `D31.11a-native-qualification-h20064-02`.

## Outcome

CPU evidence verification **PASS**. This is a candidate-only result. Numerical acceptance is **PENDING PRIMARY AND ANALYZER**, not an accuracy or E2E promotion.

- Native package `exp-1101-171832-859428`, source `604385e0447c5d8bbe177ca941439f8b5b8b9a93`, clean preflight. All 21 accepted source blobs and on-disk bytes exactly match promoted `083f1ac1`, verified in `source_blobs02.json`.
- Raw inventory: 72 train / 144 heldout physical cells; 216 bound traces and 4,320 paired samples. All six device statistics were exactly recomputed for 252 applicable operator observations; kernel counts match every native paired sample.
- Selected quality: 251/252 admitted versus raw event 210/252. Full-frame export retains 72/72 train frames; 0 rejected.
- Standard consumer PASS; candidate 7/7 partitions available. Heldout 167/167 qualified/supported of 168 retained rows; maximum qualified relative error 4.569892473%; kernel-count mismatches 0.
- Former cause-A: 60/60 exact saved queries supported across 5 operator/layer keys; width, physical/live, gating context and complete native binding checked unchanged.

## Fixed policy and exact admission

R2 is CV <= 0.05 OR kernel_count == 1 AND median < 0.010 ms AND exact std <= 0.001 ms. No threshold, fallback or verdict edits were made. Device time includes kernels plus copies, selected only for configured PREFILL/CUDA_EVENT/source-owned/actual live-zero rows. Active rows and gathered experts retain raw event medians. Raw event verdicts remain diagnostic.

| Split | Operator | Admitted / Total | Rejected | CV branch | Single-kernel/std branch | Raw admitted | Max exact std (ms) | Max CV |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | moe_gating_linear | 8/8 | 0 | 7 | 1 | 2 | 0.0107407549281 | 0.0787241319 |
| train | moe_gating_routing_topk | 8/8 | 0 | 8 | 0 | 2 | 0.000515696552643 | 0.025742308 |
| train | moe_grouped_gemm | 64/64 | 0 | 64 | 0 | 64 | 0.0302431849935 | 0.022516067 |
| train | moe_input_quantize | 4/4 | 0 | 4 | 0 | 1 | 0.0002228774362 | 0.0236899499 |
| heldout | moe_gating_linear | 16/16 | 0 | 11 | 5 | 4 | 0.0174505924922 | 0.117843316 |
| heldout | moe_gating_routing_topk | 15/16 | 1 | 15 | 0 | 3 | 0.00634606914722 | 0.130667893 |
| heldout | moe_grouped_gemm | 128/128 | 0 | 128 | 0 | 128 | 0.0369399128789 | 0.0273960496 |
| heldout | moe_input_quantize | 8/8 | 0 | 8 | 0 | 6 | 0.0003123034164 | 0.0334117723 |

The six R2-only observations are idle `moe_gating_linear` rows; all have one kernel. Exact values follow (ms):

| Split / input / group / lane | Median | Exact std | CV |
| --- | ---: | ---: | ---: |
| train / h200_64_prefill_00000 / 3-87 / 1 | 0.003072 | 0.00024776846046258586 | 0.0787241319424859 |
| heldout / h200_64_prefill_00004_heldout_source_order / 3-87 / 0 | 0.0030724999999999997 | 0.00034763786833427697 | 0.10907141527469667 |
| heldout / h200_64_prefill_00004_heldout_source_order / 3-87 / 1 | 0.003088 | 0.000286843210656972 | 0.09022638461757766 |
| heldout / h200_64_prefill_00004_heldout_source_order / 3-87 / 3 | 0.003072 | 0.0002790146008724273 | 0.08860278524393936 |
| heldout / h200_64_prefill_00004_heldout_original / 88-90 / 1 | 0.003104 | 0.00038068694159374555 | 0.11784331644004567 |
| heldout / h200_64_prefill_00004_heldout_original / 88-90 / 2 | 0.003072 | 0.00020108288713861254 | 0.06402180528793561 |

The only rejection is heldout active topk, `['h200_64_prefill_00004_heldout_original', '88-90', 'source_local', 3, None]`: raw median 0.04713600128889084 ms, exact std 0.006346069147219129 ms, CV 0.13066789306923968, kernel_count 12.0. It fails CV and is not a single-kernel R2 case; its original verdict is retained.

Exact per-observation min/max/mean/median/std/count, raw std/CV, verdict and branch: `exact_quality_branches02.json`. Native per-cell recomputation and trace identity: `native_statistics02.json`.

## Complete physical frames and source identity

- Full-frame exclusions: 0; every rejected operator and additionally removed admitted operator is listed in `frame_admission02.json`.
- Heldout joint physical admission: 143/144. The one joint-rejected source frame is identified in `heldout_frame_admission02.json`. All 168 original heldout operator rows and individual verdicts remain retained for evaluation; no joint-frame label is used to alter them.
- The export preserves all 123 CSV columns and every retained native field unchanged. `moe.csv.receipt.json` binds exact quality policy, raw source SHA, observation SHA, target SHA and retained-cell sequence; `export_identity02.json` adds exact original schema and per-partition duration target/features/native identities.
- Target: `/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/qualified/h200_64/prefill/moe.csv.gz`; SHA-256 `9b0d9a7e59a0f6dfc57c35bdf7e9cc79294c97f25d4dcf0f61573d45148b3a40`.
- Train IDs: h200_64_prefill_00000. Heldout IDs: h200_64_prefill_00004_heldout_original, h200_64_prefill_00004_heldout_source_order. Zero heldout training rows.
- Source duration target is `time_stats.<operator>.source_pricing_median`, with idle `device_activity_median` and live `median`; paired count target is `time_stats.<operator>.kernel_count`. The existing exact-key lookup averages repeated selected medians; it is not a new aggregation rule.
- 14 duration/count cache files verified for exact target, schema, native source, selected layer and configured PREFILL identity. 7/14 copied analysis-cache files remain byte-identical; all 14 preserve independently serialized estimator/lookup/identity attributes. Seven duration pickles are republished by the existing count-model rebinding writer (`prediction_family_trainers.py:1698-1708`); initial strict-byte audit failure is retained in `audit02.log.gz` and `issues.md`. State evidence is in `cache_copy_state02.json`. 7 candidate partitions reused both complete cache keys. No old CUDA_EVENT/diagnostic/width4 KERNEL_ONLY input was used for fitting.
- Gate feature schema is `(num_tokens, live_routing_token_count)`. Actual measured idle `(1,0)` and active `(6128,6128)` remain distinct. Unmeasured same-physical active `(1,1)` is explicitly rejected by each fitted gate model, rather than using its idle price. This package contains no native `(1,1)` measurement, so same-physical native live/idle numerical comparison is unavailable.

## Heldout accuracy and coverage

| Operator | Qualified / Heldout | Qualified supported | <=10% | Max qualified relative error | Worst actual ms | Predicted ms | Absolute error ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| moe_gating_linear | 16/16 | 16 | 16 | 1.403508772% | 0.00304 | 0.0030826666666666663 | 4.2666666666666114e-05 |
| moe_gating_routing_topk | 15/16 | 15 | 15 | 4.213388054% | 0.04708800092339516 | 0.045104000717401505 | 0.0019840002059936523 |
| moe_grouped_gemm | 128/128 | 128 | 128 | 0.675018507% | 1.3280959725379944 | 1.3370608661485754 | 0.00896489361058106 |
| moe_input_quantize | 8/8 | 8 | 8 | 4.569892473% | 0.001984 | 0.002074666666666667 | 9.066666666666685e-05 |

Every original heldout observation, including quality-rejected or unsupported rows, is retained in `candidate02/heldout_predictions.csv.gz`; it records actual/predicted duration and counts plus absolute/relative errors. Relative error is undefined when actual is zero; it is never forced to zero.
Declared source-allocation pair was evaluated from saved candidate results only: 84 paired rows in `heldout_pairs02.csv`, with identical global live positions. No refit or additional run was used. The original analysis summary remains unchanged (`heldout_pair_check=NOT_COLLECTED` because no pair flag was passed there).

## Verification commands and environment

Versions: Python 3.10.6 (main, Nov 14 2022, 16:10:14) [GCC 11.3.0]; NumPy 2.2.6; pandas 2.3.3; SciPy 1.15.3; sklearn 1.7.2.
CWD: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package`. `PYTHONPATH` points only to that clean source. `-B`, single-thread BLAS/OMP/NumExpr/vecLib and 32,212,254,720-byte virtual-memory limit are recorded in `preflight02.json`; logs/cache/TMPDIR stay under the owned `/data/ycfeng/tmp` root. Supervisor uses regular file stdout/stderr, not pipes.

```bash
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/run_workflow02.py > /data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/supervisor02.log 2>&1
```

| Phase | Exit | Seconds | Expected / actual |
| --- | ---: | ---: | --- |
| analysis_help02 | 0 | 1.598 | Zero exit and complete own receipt: PASS |
| analysis02 | 0 | 675.935 | Zero exit and complete own receipt: PASS |
| consumer02 | 0 | 3.090 | Zero exit and complete own receipt: PASS |
| candidate_help02 | 0 | 1.707 | Zero exit and complete own receipt: PASS |
| candidate02 | 0 | 4.903 | Zero exit and complete own receipt: PASS |

Exact subprocess argv, timestamps and logs are retained in `execution02.json`; analysis and candidate `--help` outputs were captured before use. Audit command/environment and final archive identity are in `audit_execution02.json` and `artifact_index02.json`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package TMPDIR=/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/tmp timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/audit_outputs02.py > /data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_64/audit03.log 2>&1
```

Initial byte-assumption audit: exit 1 (preserved); corrected read-only state audit: exit 0, PASS. No completed qualification job was replayed.

## Limits and next action

- Cloud trace retention is consumed solely from primary receipts, with exact trace SHA correspondence. Durable raw trace root: `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20064_prefill_device_activity_20261101_02`. No platform/cloud/SSH/network/credentials/worker-log access was performed by this subagent.
- Measured count/native partitions cover only this PREFILL CUDA_EVENT width6131 package and its declared source-allocation variants. Saved former source queries do not prove complete current Simulator position coverage, routing adoption, or G/E acceptance.
- No core source or parent requirements/plan/progress edits, Git commit, further delegation, runtime initialization/run, or price publication.
- Next action: primary plus analyzer judge the numerical result and any residual quality/domain gaps before authorizing downstream use.
