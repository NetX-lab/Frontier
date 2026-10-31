# D31 original decode collection and admission — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Complete original H20064 P/D support and independent missing-key review without repeating fits or queries. |
| 2026-10-31 | Complete original H20064 finite numerical review; retain domain/CV exclusions and original full support consumer. |
| 2026-10-31 | Complete original H20032 fitting, numerical review and full P/D support; preserve H20064 original fitting and sole consumer. |
| 2026-10-31 | Verify complete H20032 collection, raw CV/count admission and independent frozen-input/source-gap review; original fits continue. |
| 2026-10-31 | Identify small-read cloud latency, preserve lossless hash/compression probes and resume the remaining original files through sole collector04. |
| 2026-10-31 | Capture the large-file transfer failure and resume the same native CSVs through one collector with compressed, verified continuation. |

## H20064 complete P/D support and independent review

The original consumer completed2026-10-31T09:41:51.180355Z with exit0 and domain statusINSUFFICIENT_EVIDENCE. No original fit, native collection or support query was repeated. Independent review completed09:49:18Z and verifies all63 selected models, entire generations, source identities, original input/count enumeration and held-out training isolation.

| Role | Supported / queries | Missing queries | Unique missing keys |
| --- | ---: | ---: | ---: |
| PREFILL | 372 / 420 | 48 | 4 |
| DECODE | 286516 / 292404 | 5888 | 26 |
| Total | 286888 / 292824 | 5936 | 30 |

There are3486 input/mode groups, each84 queries: P5 andD3481. Complete groups:2668 (P1,D2667), so aggregate query coverage does not imply complete forwards. This isBALANCED_SCHEDULE_SOURCE_SUPPORT_ONLY; actual position-priced schedule coverage remains false.

D22 source gaps split into20 keys absent from the selected generation (5810 queries) and2 measured/CV-rejected BF16 gating-linear keys at width96/source24/live18,20 (8 queries; CV5.2192529816%,5.6026935827%). D20 are width64/source16/live0,1,15,16, FP8 three operators and BF16 two. None is a source-identity mismatch. P4 are the previously retained width6131 CUDA_EVENT dummy-source1/0 gating keys.

D4 grouped keys are one unseen ordered vector `[0,0,0,0,0,0,0,0,3,3,3]`, FP8/BF16 and source16/live13,14:70 actual queries across ranks0/8/16/24 with16/16/16/22 occurrences. Rank24 is only the deduplicated representative; old rank16 held-out rejects are separate evaluation observations. All70 query identities are retained in the independent metrics. No held-out row was promoted to training. No numerical price or G/E reading is admitted.

The exact original command/environment/source receipts and complete query/input files are retained in `evidence/d31_item2b_decode_collection_20261031/h20064_support01/`; read-only review scripts,logs,final report and metrics in `h20064_support_review01/`. `h20064_support_evidence_receipt.json` binds every source and retained copy. The original command uses clean16d83e79, runtimePython3.10.6, timeout7200s and30GiB virtual limit; independent review uses timeout60s. Initial reviewer classification assumed rank24 described all queries; enumerating actual rank IDs corrected that review-only claim. Native outputs and queries are unchanged. Exact commands are in command_receipt.json, support_review_receipt.json and write_review_receipt.json.

Next measured slice is only the20 unmeasured source keys and missing count vector; retain the2 CV-rejected D keys,4 P keys and L2 restrictions. Role-specific input359e142a passes104 checks and77/77 default fidelity with519 cache names each, separately reported. D31.5 and D31.10 remain unchanged.

## Current result

**H20064 finite-fit update (October 31, 09:04 UTC):** original fit completed at09:04:41.992744UTC, exit0, with49/49 fitted partitions. Held-out support is1172/1176;1132 predictions also pass CV admission, maximum duration error4.0479900915%, zero count mismatch. Four qualified held-outs remain outside the ordered-count domain. Independent finite review passes. Original collector04 exited naturally; original consumer02 started complete H20064 P/D support at09:04:48.340615UTC. This query is still running and has not been repeated.

**Full-fit update (October 31, 08:04 UTC):** the original H20032 analysis completed at 08:04:20.771281 UTC with exit 0. All 63 partitions fit. All 756 held-out queries are supported; 738 also pass observation quality. Their maximum absolute relative duration error is **4.470881%**, with zero kernel-count error. The original consumer completed H20032 P/D support at08:40:16.864700UTC, exit0. Independent numerical/support review completed at08:44:20UTC: no new defect, no held-out training promotion and no additional source gap. Support remains INSUFFICIENT_EVIDENCE; this does not release E2E acceptance.

**H20064 collection update (08:05 UTC):** the same collector completed full cloud/local hashes and exact row counts for both original files, then started its original fit at 08:05:27.126434 UTC. Train has 11,520 rows / 6,055,587,904 bytes; held-out has 1,008 rows / 529,908,004 bytes. SHA256 values are `bd5d723121988ee39742366eab24008e2d9ebfc661ca85016d7494bd570df2e1` and `8e66c586073a4ef2088cddc6dfa273788a8f9eaae997a3cfda3b9a04d1be4565`. The live fitter is PID982724 (timeout parent982722), collector04 remains PID3634682, and support consumer02 remains PID2504783. No GPU job or completed fit was repeated.

## H20064 completed fit and independent finite review

The frozen inputs have160 training and14 held-out IDs, with no intersection, at widths4,8,16,32,64,96,128. DP4/EP32 gives84 operator observations per input. All49 original partitions fit. Training qualification is12991/13440;449 exclusions comprise161 FP8 gating-linear,179 BF16 gating-linear and109 quantization observations. Held-out qualification is1136/1176;40 CV exclusions comprise14,17 and9 observations respectively. Every exclusion retains the unchanged CV≤5% rule.

| Held-out population | Rows | Maximum absolute relative duration error | Count mismatches |
| --- | ---: | ---: | ---: |
| Supported | 1172 / 1176 | 6.1681607575% | 0 |
| Supported and CV-qualified | 1132 / 1176 | 4.0479900915% | 0 |
| Supported but CV-rejected | 40 | 6.1681607575% | 0 |
| CV-qualified but unsupported | 4 | No prediction | No prediction |
| Supported unseen ordered vectors | 40 | 2.7182323267% | 0 |
| Estimated active rows | 16 | 2.2780829076% | 0 |
| Genuinely new histograms, within those16 rows | 12 | 2.2780829076% | 0 |

The qualified maximum is grouped-GEMM atwidth64,EP rank28,FP8 layers3–87, input `h200_64_decode_01294_heldout_source_order`: actual0.1087665ms,predicted0.10436364285714286ms,absolute error0.004402857142857139ms,relative error4.0479900915%,counts11/11. Supported actual values are positive, so no zero-actual relative error occurs. The6.1681607575% maximum over all supported predictions belongs to a CV-rejected quantization observation and is excluded from qualified claims.

Four unsupported rows are width64/rank16/source lane2 grouped-GEMM, both held-out order variants and both routed groups. Their vector `[0,0,0,0,0,0,0,0,3,3,3]` has a seen histogram and feature tuple but an unseen ordered vector. The seven admitted vectors with the same eight zero coordinates total at most6; their nonnegative convex combinations cannot produce total9. Independent review confirms the existing domain rejection. These evaluation-only rows have no prediction, are not promoted to training, and are not yet established as workload gaps.

Three genuinely new histogram shapes are supported and qualified. Two order variants and two precision groups give12 observations, not12 independent shapes:

| Gathered width / EP rank | FP8 maximum error | BF16 maximum error | Qualified/supported rows |
| --- | ---: | ---: | ---: |
| 64 / 17 | 0.5664897277% | 0.1436524761% | 4 / 4 |
| 64 / 29 | 0.5823913252% | 0.4686736000% | 4 / 4 |
| 96 / 13 | 2.2780829076% | 1.0271532750% | 4 / 4 |

The remaining four estimated-active rows atwidth96/rank24 differ from seen features only by4.4408920985e-16 entropy and are not extra histogram generalization. Independent Codex/Erdos review verifies all49 cache metadata/physical training input records, numerical arithmetic, original native binding and the four rejection reasons. Findings requiring correction:0. No held-out ID or rejected training observation entered training. Cross-family count checking is NOT_APPLICABLE_SINGLE_METHOD; optional paired-input comparison is NOT_COLLECTED.

Primary verification reads completed outputs without fitting or querying support:

```bash
ulimit -Sv 31457280
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B \
  /data/ycfeng/tmp/d31_decode_result_review_20261031_01/inspect_completed_decode01.py \
  --case h200_64 \
  --output /data/ycfeng/tmp/d31_decode_result_review_20261031_01/h200_64_numerical01.json
```

Main-worktree CWD,Python3.10.6,exit0/PASS. Eight original/result files are retained under `evidence/d31_item2b_decode_collection_20261031/h20064_fit01/` (6224638 bytes), with exact hashes and losslessly compressed logs; shared inspection source is in `h20032_fit01/`. Twelve independent review files are retained under `h20064_review01/`. The phase review is `review_2026-10-31_item2b_h20064_decode_quality.md`; its execution receipt records commands/environment. At this earlier finite phase, support review was READY; it has since completed as recorded above.

Historical lifecycle snapshot, superseded by the completed result above: the original P/D support query ran from clean `step5-d31-curves-16d83e7` under consumer02 PID2504783 (timeout1866973,worker1866974). Current receipt: `/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_64/command_receipt.json`. Selected generations remain the whole PREFILL CUDA_EVENT follow-up, original PREFILL KERNEL_ONLY and original DECODE KERNEL_ONLY. Wait for this query; do not refit or start another. The inventory uses the original balanced-priced schedule. Compatible input publication, actual position-priced coverage, dispatch validation, routing switch and new clean G/E remain incomplete. Existing L2/source gaps,queue2,cadenceoff,collectiveB,D31.10 and completed77/77 plus519/519 checks remain unchanged.

## H20032 full-fit and finite held-out result

The existing original model analysis consumed only qualified training observations. Its training quality totals remain 14,354/14,532; held-out quality remains 738/756. All 63 partitions fit, and all 756 predictions are inside their recorded domains. The 18 held-out CV failures remain excluded from numerical admission despite supported predictions. A single collected measurement family means cross-family count pairing is NOT_APPLICABLE; the invocation did not request the optional paired-input comparison, so that result remains NOT_COLLECTED.

| Qualified held-out operator | Layers | Observations | Maximum absolute relative duration error | Kernel-count mismatches |
| --- | --- | ---: | ---: | ---: |
| Gating linear | 3–87 | 27 | 3.832548% | 0 |
| Gating linear | 88–90 | 27 | 3.091518% | 0 |
| Routing kernels | 3–87 | 36 | 4.470881% | 0 |
| Routing kernels | 88–90 | 36 | 3.736700% | 0 |
| Grouped GEMM | 3–87 | 288 | 3.367973% | 0 |
| Grouped GEMM | 88–90 | 288 | 2.906250% | 0 |
| Input quantization | 3–87 | 36 | 2.409562% | 0 |

The worst qualified row is routing at gathered width16, source lane0, input `h200_32_decode_00416_heldout_original`, layers3–87: measured **0.014928 ms**, predicted **0.014260586956522 ms**, absolute error **0.000667413043478 ms**, relative error **4.470881%**. Both measured and predicted kernel counts are12.

Thirty-six qualified observations have unseen ordered-count vectors, while16 active grouped-GEMM predictions use the estimator rather than exact feature lookup. These are not36 independent unseen histograms: the prior reviewed input audit identifies only two genuinely new histogram cases. Their two source-order variants and two layer groups give eight evaluated rows:

| Gathered width / rank / layers | Measured ms, original / order variant | Predicted ms, both variants | Maximum absolute error ms | Maximum relative error |
| --- | --- | --- | ---: | ---: |
| 48 / 13 / 3–87 | 0.200863 / 0.200047 | 0.200337699522241 | 0.000525300477759 | 0.261522% |
| 48 / 13 / 88–90 | 0.232464 / 0.231840 | 0.231900701524907 | 0.000563298475093 | 0.242316% |
| 96 / 10 / 3–87 | 0.198400 / 0.199343 | 0.199121946299934 | 0.000721946299934 | 0.363884% |
| 96 / 10 / 88–90 | 0.227808 / 0.226368 | 0.226497834333279 | 0.001310165666721 | 0.575118% |

These finite cases support the recorded estimator behavior. They do not establish unseen-source accuracy: all held-out source keys have qualified training values, and none tests the eight previously reported consumed gating-linear gaps. The semantic train/held-out overlap at width80 and the nearly equal floating-point feature tuples at widths32/64 remain explicit limits from the prior review.

Verification reads the completed original summaries/observation/prediction CSVs once. It matches the original collection hashes to the fit's recorded raw hashes, verifies final counts, and independently recomputes every supported duration/count absolute and relative error (zero actual values would have undefined relative error). All checks PASS. No raw-quality extraction, fitting or support query is repeated.

```bash
ulimit -Sv 31457280
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B \
  /data/ycfeng/tmp/d31_decode_result_review_20261031_01/inspect_completed_decode01.py \
  --case h200_32 \
  --output /data/ycfeng/tmp/d31_decode_result_review_20261031_01/h200_32_numerical01.json
```

Runtime is Python3.10.6; command CWD is the main `step5-preview` worktree. Nine selected original/result files are retained under `evidence/d31_item2b_decode_collection_20261031/h20032_fit01/` (6922850 bytes; the analysis log is losslessly gzip-compressed). `h20064_collected01/` retains the subsequent collection receipt and transfer logs. The training CSV and models remain local. After this review completed, the held-out raw local duplicate was retired with its verified cloud restoration record; see `test_report_2026-10-31_cleanup_followup.md`, section08:49UTC. Independent numerical/support review is complete as recorded below; no price publication, routing switch or new clean G/E is claimed.

## H20032 complete P/D support and independent review

The sole original consumer completed at2026-10-31T08:40:16.864700Z, exit0, using the whole selected generations and unchanged source-support query. It did not refit any model. The inventory still represents the original balanced-priced schedule; it is not an actual position-priced schedule.

| Role | Supported / total queries | Missing queries | Unique missing keys |
| --- | ---: | ---: | ---: |
| PREFILL | 116 / 126 | 10 | 5 |
| DECODE | 151,026 / 151,452 | 426 | 8 |
| Total | 151,142 / 151,578 | 436 | 13 |

Independent enumeration agrees with every summary count and retained missing reason. All3609 input/mode groups have42 queries (32 grouped-GEMM ranks plus10 source-local operators);3609×42=151578. The older129924 total counted unresolved native partitions before expansion and is not the denominator for this completed query set. Of the3609 input/mode groups,3348 have all MoE queries supported:0/3 PREFILL and3348/3606 DECODE. These correspond to0/1376 PREFILL and3358/3616 DECODE forward records. A high aggregate query percentage therefore does not establish full-forward coverage.

PREFILL's five keys are unchanged from `test_report_2026-10-31_item2b_prefill_admission.md`: four CUDA_EVENT width6129 physical/live1/0 keys (FP8/BF16 gating-linear and top-k), and KERNEL_ONLY width2 BF16 gating-linear. The latter has0/2 qualified training observations and retains `missing_paired_source_operator`. DECODE's eight exact physical/live gating-linear keys match the earlier raw-quality review, including all426 uses,258 affected groups and420 FULL/6 PIECEWISE uses. No additional grouped-GEMM or ordered-count-domain gap appeared. Neither prepared H20032 source retry is reopened.

The independent Codex reviewer Erdos (`01a190ec-85c3-7f41-bdc0-fd879e281d4b`) verifies all76 selected models:63 DECODE KERNEL_ONLY,7 PREFILL CUDA_EVENT and6 PREFILL KERNEL_ONLY. The unfitted PREFILL partition remains absent. Cached training IDs, frozen physical inputs, role/native/layer/width metadata, model hashes and symlink targets agree with the three complete original generations. Held-out IDs never enter training. The arithmetic, two genuinely new histograms and all missing reasons agree with the primary's reading. Findings requiring correction:0. Admission remains **INSUFFICIENT_EVIDENCE**; canonical position coverage, dispatch-scope validation, price publication and routing switch remain false.

Six completed support artifacts are retained under `evidence/d31_item2b_decode_collection_20261031/h20032_support01/` (1777692 bytes). The complete query stream is retained, not only missing examples. Ten independent review files are retained under `h20032_review01/` (247534 bytes); log files are losslessly gzip-compressed. Each copy has a source/hash record and verifies byte identity after decompression. The review is integrated as a new phase in `review_2026-10-31_item2b_h20032_decode_quality.md`, preserving the earlier raw-quality phase. The reviewer scripts initially stopped on stored JSON text versus parsed objects; explicit decoding corrected only the review scripts. Initial errors and successful logs are retained; original results were unchanged.

The original support command is recorded in `h20032_support01/command_receipt.json`:

```bash
ulimit -Sv 31457280
timeout 7200s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B \
  /data/ycfeng/tmp/d31_decode_support_20261031_01/moe_curve_coverage01.py \
  --inventory-dir /data/ycfeng/tmp/d31_inventory_20261030/h200_32_source02 \
  --analysis-dir /data/ycfeng/tmp/d31_decode_support_20261031_01/h200_32/model_index \
  --cache-root /data/ycfeng/tmp/d31_decode_support_20261031_01/h200_32/model_index \
  --output-dir /data/ycfeng/tmp/d31_decode_support_20261031_01/h200_32/support01
```

This is a completed command for reproducibility; do not rerun it. CWD was clean `step5-d31-curves-16d83e7`, Python3.10.6, NumPy2.2.6, sklearn1.7.2, with single-thread BLAS/OMP. The two independent read-only recomputation commands and environment are recorded in `h20032_review01/metrics.json`; each uses timeout60s and the same clean core. Existing77/77 fidelity and519/519 cache equality are retained because no core changed. Initial `git diff --cached --check` found trailing whitespace in the original analysis log copy; gzip preserves its exact bytes while removing text-diff whitespace errors. The original log is unchanged. Full initial output is retained at `/data/ycfeng/tmp/d31_decode_result_review_20261031_01/staged_diff_check01.log`.

## Earlier raw-quality snapshot

**Latest verified state (October 31, 07:01 UTC):** H20032 original decode train/held-out CSVs are fully collected: 12,456/648 rows and 6,545,814,544/340,517,670 bytes, with complete cloud/local SHA256 agreement. Raw operator-quality audit passes 14,354/14,532 training and 738/756 held-out observations; all 196 exclusions are gating-linear CV failures. Independent Codex review confirms eight consumed source keys with no qualified training values, representing 426 source-operator uses across 258 balanced-schedule forward groups. The held-out source keys do not test these gaps. Full model prediction and P/D support are still pending. Sole collector04 PID3634682/session62586 continues the original H20032 fit, then the H20064 collection/fit; support consumer02 PID2504783/session15393 is unchanged. All eight original GPU jobs are terminal; no new submission or repeated fit is needed. See `test_report_2026-10-31_item2b_decode_collection.md` and `review_2026-10-31_item2b_h20032_decode_quality.md`.

## H20032 verified collection and raw sample-quality result

At 06:48:33 UTC, the original collector completed both H20032 files. Full remote/local SHA256 and expected-row checks pass. The training file is 6,545,814,544 bytes / 12,456 physical rows, SHA256 `124e20f0f59e0124ef30e1cc6e6578b35bea1e8db43a9432627be1cd2f4ceab6`; held-out is 340,517,670 bytes / 648 physical rows, SHA256 `ab587f81473b6f92cd5d524ae8c8b1dce8c7439a872293add344864fe4db32bb`. These remain the original native files and source generation.

| Raw operator-quality criterion | Expected | Observed | Result |
| --- | --- | --- | --- |
| Complete physical inventory | 346 training / 18 held-out inputs, both routed groups, two source lanes and 16 ranks | 12,456 / 648 exact physical rows; no missing or duplicate operator observations | PASS |
| Samples and measured count | 20 samples and positive integral count per observation | All 15,288 observations pass | PASS |
| Within-run CV admission | At most 5%; retain failures | Training14,354/14,532; held-out738/756;196 gating-linear CV exclusions | PARTIAL |
| Extracted quality matches original fit | Same original train/admitted counts | Primary10/10 completed partitions; independent reviewer7/7 at earlier snapshot | PASS for completed partitions |
| All consumed source keys available | Qualified training for each requested exact key | Eight keys lack qualified training;426 source-operator uses in258 distinct balanced forwards | FAIL / incomplete support |
| Full predicted timing/count and P/D support | Completed original fit and existing consumer | Still running / pending | NOT YET VERIFIED |

The paired raw-quality routine is the unchanged `observation_quality` from the original analysis, with `expected_samples=20,max_cv=0.05`. It reads only needed columns from the already verified files. One temporary JSON-serialization failure occurred after complete CSV extraction (`TypeError: Object of type int64 is not JSON serializable`); explicit numpy scalar conversion fixed serialization, and the summary resumed from that extracted CSV. No raw measurement, source row, fit or threshold changed. Full original errors and recovery commands are in `h20032_quality01/verification.json`, `initial_serialization_error.log` and `summary_resume.log` under this report's evidence directory.

Independent Codex review is complete in `review_2026-10-31_item2b_h20032_decode_quality.md`. It verifies the eight-key source join and explains the held-out limits: all75 held-out source operator/layer keys already have qualified training values, so they do not test the gaps; one width80 input is semantically identical across splits despite different IDs; only two new count-histogram candidates remain after distinguishing count-vector order and floating-point reduction differences. This is sample-quality and input-scope evidence, not a new model accuracy or E2E result.

The sole collector04 and consumer02 remain unchanged. The H20032 full fit, actual duration/count predictions and P/D domain results are pending. H20064's complete local training file is retained for the collector's subsequent full verification and held-out collection. No independent collector or fit was started.

Parallel bounded cleanup found no newly unused large files. All12,941,920,118bytes of current raw inputs stay protected. No deletion/upload and no repeat of the576 prior removals occurred.

## Previous collection observations

**Latest execution (06:26UTC onward).** Sole collector04 is PID3634682/session62586. The abandoned checksum's file position was529,629,184bytes after more than3minutes, and its wait channel was `request_wait_answer`. A bounded same-region8MiB comparison returned identical SHA256 in all four cases:32KiB reads took16.558769/15.773120s,8MiB reads1.212947/2.803714s. The collector now computes the complete remote SHA256 with8MiB reads and a3600-second bound. This preserves the algorithm and exact byte coverage. Local full-file hashing and CSV row checks remain unchanged. Actual full-file validation is pending.

An8MiB local zstd probe produced459,979bytes atlevel1 and60,488atlevel3; both decompressed byte-for-byte. Level3 now applies to remaining transfers. This is a compression-ratio observation, not proof of faster full-cloud I/O. H20064's first completed transfer reused594,345,984local bytes and received214,152,059wire bytes for the remainder; its final file size is6,055,587,904bytes. The source was not transformed.

The primary verified exact identities and stopped only CPU collector3255409, its checksum SSH3536426 and idle handoff3553846. Handoff03 never collected or fitted anything. The orphan remote checksum1972891 was still the exact task command; it receivedSIGTERM at06:27:29UTC. No GPU operation occurred. Collector04 follows the original ready-list order: remaining H20032 first, then H20064, reusing the already complete local H20064 training file. Six completed package analyses and supportconsumer2504783 remain unchanged. All original GPU jobs are terminal. The complete patch, probes and control receipts are retained in the matching evidence directory.


**Native completion update (06:08:57UTC):** both original decode packages are Succeeded with personal creator and launcher0; all eight original launchers are now complete. Original supervisor1352257 exited normally. Sole collector3255409/session21905 continues the original CSV transfer and subsequent fit; supportconsumer2504783/session15393 remains waiting. No new GPU job is needed for collection.


H20064 decode `exp-1031-120144-176857` is Succeeded with launcher exit0. The personal API snapshot at05:59:48UTC records the complete1008/1008 held-out loop. H20032 `exp-1031-120144-070196` is still Running, past its training phase and into648 held-out cells. These are the original one-GPU operator packages for the corresponding32/64-GPU cases, not new E2E references. Numerical admission and support results are pending.

The original collector's uncompressed scp timed out after600seconds while reading the6,055,587,904-byte H20064 training CSV. The held-out CSV is529,908,004bytes. The local training file was incomplete; it must not be treated as a complete cached download. The exact TimeoutExpired and pre-recovery six-package completed state are retained in `evidence/d31_item2b_decode_collection_20261031/collector_transport_recovery02.json`.

At06:03:41UTC the primary observed that explicit failure, verified original PID1468449/start-ticks388408597 and no child operation, and stopped only that idle CPU collector. The sole replacement is PID3255409/session21905, running `collect_completed02.py` in the same temporary root. The original GPU supervisorPID1352257/session58068 and support consumerPID2504783/session15393 remain unchanged. No GPU job was stopped or resubmitted.

## Cause, correction and checks

The transfer deadline was incompatible with the measured file size and throughput. Both installed rsync versions support zstd (local3.2.3, remote3.2.7). The replacement uses `--partial --append-verify --compress --compress-choice=zstd --compress-level=1`, with a3600-second transfer timeout, on the exact original files. It always completes/verifies the transfer before the existing full cloud/local SHA256 and expected-row checks. A partial file's existence no longer bypasses transfer. The remote full-file checksum has a600-second bound. The six completed packages stay in the processed set; only the explicit decode TimeoutExpired is reopened. The preserved patch shows the complete task-script changes.

Syntax compilation passes. Primary inspection confirms unchanged CSV parsing, inventory, native identity, sample/CV threshold, training command and model/source generation. Exact-PID serial replacement passes; duplicate collectors0, GPU-control operations0, already completed fits repeated0. Actual byte/row validation and numerical analysis remain pending, so this is not yet an admission PASS. No core, profiling producer, source CSV or predictor input changes were made; existing77/77 fidelity and519/519 cache equality are retained.

## Execution and evidence

Temporary root: `/data/ycfeng/tmp/d31_direct_profiling_20261031_01`. The authenticated local StepMind environment follows the handbook, with secrets loaded only into memory/environment and never recorded. The outer command is:

```bash
ulimit -Sv 31457280
# Personal StepMind environment initialized using the authoritative handbook.
timeout 22000s /data/ycfeng/tmp/stepmind-env/bin/python -u -B /data/ycfeng/tmp/d31_direct_profiling_20261031_01/resume_collector02.py > /data/ycfeng/tmp/d31_direct_profiling_20261031_01/collector02.log 2>&1
```

The wrapper waits only for the original explicit transfer failure, then execs the sole replacement. Exact rsync/analysis commands are in the retained collector and per-package receipts. Transfer stdout is in each package's `transfer_train.log`/`transfer_heldout.log`; analysis stays in `analysis01.log`. Runtime analysis uses Python3.10.6 at `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, clean16d83e79 core imports/CWD,30GiB virtual-memory limit, one BLAS/OMP thread and7200-second analysis bound. Raw cloud data remain confined to `/mnt/codesign-exp/ycfeng`, accessed through `/mnt/ws-jfs/ycfeng` on `shai-ycfeng`.

Next: finish original collection/fit, review actual CV/count/held-out results and role-separated support, then resolve necessary compatible-input gaps before the actual position-priced schedule, routing review and cleanG/E. L2/previously rejected source retries remain withheld. D31.5/D31.10, queue2, cadenceoff and collectiveB remain unchanged. G remains8/14 at10%; E remains14/14,max5.36%,exploratory.
