# H20064 completed-fit intermediate cleanup — 2026-10-31

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Complete the authorized49-file derived-CSV retirement after the original fit ended; preserve264 scoped dependencies,98 models and49 consumer links. |
| 2026-10-31 | Prepare metadata/source evidence while the original fit was active; wait for the main agent's completion notice without polling. |

**PASS:49 completed-fit intermediate CSVs removed**, totaling **6,831,716,579 logical bytes** and **6,831,812,608 allocated bytes (6.362621 GiB)**. Deletion finished at `2026-10-31T09:06:23.714424+00:00`. Allocation is the sum of each exact single-link regular file's pre-unlink `st_blocks *512`; it is not a host-wide free-space delta.

Only the immediate `admitted_*.csv` files under this exact directory were unlinked:

```text
/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_decode_kernel_only_20261030_01/analysis01/KERNEL_ONLY
```

The exact49 paths, inode/size/mode/link-count/timestamps, individual allocation totals, final partition mapping, retained model/link paths and reconstruction inputs are in `candidate_manifest.json`. Every path has exactly one entry in `deletion_receipt.jsonl` and is absent afterwards. None overlaps the652 previously deleted paths. No old deletion script was executed and no prior bytes were counted again.

The original fit completed naturally at `2026-10-31T09:04:41.992744+00:00`. Its receipt is `ANALYSIS_COMPLETE`, exit0, for the original run and job, with unchanged source hash, input records and command. The original fitter982724 and timeout parent982722 are absent. The final summary contains49/49 fitted KERNEL_ONLY partitions, which map one-to-one to the49 admitted filenames and49 duration-model PKLs. All98 duration/count PKLs and all196 cache entries remain.

The existing H20064 consumer index contains each exact original partition and49 symlinks to the original models. Its model-source record matches the final summary hash. Rechecking the known source files confirms the consumer loads PKLs and summaries, and does not reopen admitted CSVs. No cache was deserialized by this cleanup, no model/source/CV result was recalculated, and no support query was launched.

| Retention or acceptance check | Required condition | Observed result | Status |
| --- | --- | --- | --- |
| Original completion | ANALYSIS_COMPLETE, exit0, original fit process absent | Receipt and both original fit PIDs agree | PASS |
| Final candidate/model mapping |49 completed partitions and49 exact admitted files |49/49 mapped; all models exist and are nonempty | PASS |
| Consumer references | Exact completed-generation models and partition identity |49 exact symlink targets; index partitions and summary-source hash match | PASS |
| Raw CSV preservation | Both original files remain | Train6,055,587,904 bytes; held-out529,908,004 bytes; metadata unchanged during deletion | PASS |
| All cache/model files | Preserve every cache entry |98 PKLs and196 total cache entries retained | PASS |
| Inputs, outputs and known references | Preserve scoped protected files |264 distinct protected files have identical before/after metadata | PASS |
| Original completion receipt | No mutation | Parsed receipt and file metadata unchanged | PASS |
| Exact deletion accounting |49 unique absent paths; allocation sums agree |49 journal entries; 6,831,812,608 allocated bytes | PASS |
| Historical exclusion | No overlap with652 prior deletions |0 overlaps; old paths not inspected and old scripts not replayed | PASS |
| Consumer lifecycle | Do not change the original consumer | PID2504783 remains alive with unchanged cmdline/start ticks | PASS |

The scoped protected inventory includes both raw files, frozen train/held-out input JSONs, predictor options, all files under the original case except the49 selected CSVs, the49 original model links, consumer model-index summary, consumer model-source record and original analysis source. This follows the known source ownership; it does not expand into other task directories or scan all processes. Metadata parity is not a fresh full-content hash of every retained file.

Original collector3634682 was already absent at the first check after the completion notification and remained absent. The original support timeout process recorded in the consumer receipt, PID1866973, was also preserved with unchanged identity. No signal, stop, restart or other process-control operation was issued. The consumer may keep updating its own live support outputs; those outputs are outside the deletion selection and were not treated as immutable completion artifacts.

The retained raw paths are:

```text
/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_decode_kernel_only_20261030_01/artifacts/train/moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv
/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_decode_kernel_only_20261030_01/artifacts/heldout/moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv
```

The original raw receipt hashes are `bd5d723121988ee39742366eab24008e2d9ebfc661ca85016d7494bd570df2e1` and `8e66c586073a4ef2088cddc6dfa273788a8f9eaae997a3cfda3b9a04d1be4565`. They agree with the final summary's recorded input hashes. These existing values were compared as provenance; **neither large raw file was rehashed**. No cloud operation or upload occurred. The disposable derived CSVs need no archive: retained raw files, frozen input JSONs, predictor options and the exact original analysis source preserve their reconstruction inputs. No reconstruction was executed.

Preparation was recorded at `2026-10-31T08:57:42.359265+00:00` with44 provisional CSVs and zero deletions. It deliberately stopped and waited for the explicit main-agent notification. The final manifest was rebuilt after completion, then fsynced before any unlink. The script rechecked candidate identities and all protected metadata immediately before deletion and after the49 journaled unlinks. Final evidence verification independently reconciles the journal path set, unique count, byte sums, absences, historical exclusion and retained raw files.

Commands used `/usr/bin/python3`3.10.6 from `/data/ycfeng/Frontier/.worktrees/step5-preview`. Every heavy command used `ulimit -Sv31457280` and `timeout60s`. No conda runtime, fit or support execution was needed.

```bash
ulimit -Sv 31457280
timeout 60s python3 -B /data/ycfeng/tmp/d31_cleanup_completed_h20064_fit01/prepare_snapshot.py

ulimit -Sv 31457280
timeout 60s python3 -B /data/ycfeng/tmp/d31_cleanup_completed_h20064_fit01/complete_cleanup.py
```

These are records of completed commands. **Do not replay either preparation or deletion.** The final cleanup command returned0/PASS; there was no execution failure in this slice.

Durable evidence is `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_cleanup_followup_20261031/completed_h20064_fit01`: the original preparation/source/exclusion records, final `candidate_manifest.json`, `completion_receipt.json`, `consumer_evidence.json`, exact deletion journal, `result.json`, retained scripts and updated `validation.json`. The English draft is `/data/ycfeng/tmp/d31_cleanup_completed_h20064_fit01/test_report_2026-10-31_completed_h20064_fit01.md`.

The check-progress self-check marks all three scoped steps complete: preparation, final completion/reference verification, and precise deletion/retention/reporting. D1–D7 are CLEAR; S1–S6 reveal no scoped defect; BranchA. This finite cleanup is complete. No raw file, model, main task document, repository source, Git index/commit or original consumer was changed. Numerical/support acceptance remains with the parent agent.
