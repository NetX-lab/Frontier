# D31 original decode collection and admission — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Verify complete H20032 collection, raw CV/count admission and independent frozen-input/source-gap review; original fits continue. |
| 2026-10-31 | Identify small-read cloud latency, preserve lossless hash/compression probes and resume the remaining original files through sole collector04. |
| 2026-10-31 | Capture the large-file transfer failure and resume the same native CSVs through one collector with compressed, verified continuation. |

## Current result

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
