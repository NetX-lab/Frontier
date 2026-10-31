# D31 Item 2b: qualified MoE input export

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Verify all ten cloud artifacts and remove five obsolete local raw CSVs, freeing6.202GiB. |
| 2026-10-31 | Complete five whole-frame exports; verify all five production consumers and continue personal-cloud archival. |

## Scope and expected behavior

The production CSV consumer does not apply D31.5's task-level CV filter. The reviewed design retains an entire native physical frame only when every applicable operator passes the existing20-sample/CV<=5% rule. Every field in a retained row remains unchanged. All excluded observations and original train/heldout files retain their original provenance; no heldout enters a training input. Standard gzip is read by the existing `pandas.read_csv` path.

Independent reviewer: Codex/Ohm (`01a19169-1f17-7682-ac39-61e391dc383c`). The review accepts the concrete whole-frame export design and identifies no unresolved blocker to this input preparation. It does not approve old-model reuse or claim full workload support.

## Export results

Original exporter session54921/PID2970315 finishes naturally with exit0. All five target files pass original raw SHA256, full source-cell inventory, unchanged retained-field sequence and readback identity checks.

| Case / role / method | Original frames | Retained frames | Excluded frames | Compressed bytes |
| --- | ---: | ---: | ---: | ---: |
| H20032 PREFILL CUDA_EVENT | 36 | 34 | 2 | 3425821 |
| H20032 PREFILL KERNEL_ONLY | 36 | 33 | 3 | 3322750 |
| H20032 DECODE KERNEL_ONLY | 12456 | 12278 | 178 | 1238154887 |
| H20064 PREFILL CUDA_EVENT | 72 | 66 | 6 | 6652555 |
| H20064 PREFILL KERNEL_ONLY | 72 | 69 | 3 | 6947617 |

Total1258503630bytes. Files live under `/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/<case>/<role>/moe{,_kernel_only}.csv.gz`. Each has a `.csv.receipt.json` containing the original cloud path, source/target SHA256 and exact retained physical cells. `export_state01.json` records the five completed exports. H20064 DECODE is intentionally pending the sole width64 result and seven-partition replacement; it is not included in this count.

## Production consumer verification

The check uses the clean359e142a worktree and unmodified production functions: `position_moe_operator_facts`, `filter_moe_operator_rows`, `select_moe_operator_features` and `step5_operator_training_rows`. It checks the default pandas reader, every retained cell, the complete typed/physical contract, original source identity, physical features and unchanged sample/CV rule. It does not fit or reuse a model.

| Input | Selected partitions | Applicable observations | Maximum CV | Status |
| --- | ---: | ---: | ---: | --- |
| H20032 PREFILL CUDA_EVENT | 7 | 37 | 4.562087% | PASS |
| H20032 PREFILL KERNEL_ONLY | 5 | 35 | 3.265688% | PASS |
| H20032 DECODE KERNEL_ONLY | 63 | 14089 | 4.992536% | PASS |
| H20064 PREFILL CUDA_EVENT | 7 | 69 | 3.971599% | PASS |
| H20064 PREFILL KERNEL_ONLY | 7 | 76 | 4.571522% | PASS |

All five invocations finish with exit0: 12480 retained physical frames, 89 selected partitions and 14306 applicable operator observations pass. Pandas version is 2.3.3. The H20032 PREFILL KERNEL_ONLY file has five remaining selected partitions; this consumer PASS does not restore absent source contexts or establish full-forward coverage. Changed source subsets need new model evidence. Even unchanged source-key availability does not prove unchanged fitted statistics or latency. Old numerical/support results remain bound to their original inputs.

## Commands and environment

Exporter: system Python3, `ulimit -Sv 31457280`, `timeout 900s python3 -u -B /data/ycfeng/tmp/d31_h20064_width64_20261031_01/export_qualified_frames01.py`. Output log is beside the script. The exporter resumes the original execution; it was not rerun.

Consumer: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`3.10.6, clean worktree `/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031`, `PYTHONPATH` set to that worktree, `TMPDIR=/data/ycfeng/tmp`, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`, `ulimit -Sv 31457280`. Entry `/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/verify_consumer01.py` runs with `-u -B` and explicit input paths. The two PREFILL calls each pass both files of one case under `timeout 120s`; H20032 DECODE passes its single file under `timeout 1800s`. Logs: `verify_prefill32_consumer01.log`, `verify_prefill64_consumer01.log`, `verify_decode32_consumer01.log`. Per-file `.consumer.json` records interpreter/pandas versions, every selected partition and result.

Selected scripts, original result summaries and independent review are retained in `evidence/d31_qualified_moe_inputs_20261031/`. The first role-omitting frame-impact draft is superseded by `frame_impact02` and is not used as evidence.

## Storage and remaining work

The five exported gzip files and five original export receipts are archived through `ssh shai-ycfeng` under `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/d31_qualified_moe_inputs_20261031_01`, equivalent to the same suffix under `/mnt/codesign-exp/ycfeng`. All10 remote SHA256 values match the intended local files; total1259975257bytes includes receipts. Every local qualified input remains active.

At10:31:37–10:31:38UTC the storage worker removes exactly five obsolete original local training CSVs after production/archival verification. It retains original full cloud/local hash evidence, the current exporter raw hashes, fresh remote original-file metadata and an exact restoration index. Original raw cloud copies are not uploaded again or deleted. Released logical bytes6659314009; released allocated bytes6659325952 (6.201981GiB).25 protected files pass the worker's checks. Parent independently verifies exact deleted paths, allocation sums, export/consumer/remote-hash consistency and active input presence, without repeating large-file hashing.

Two operational failures are preserved. Initial creation of the new personal archive directory returned PermissionError; the worker created only that exact new directory through the available privileged path. The large gzip upload completed, but the subsequent remote `timeout 300s sha256sum` returned124. The existing transferred file was retained and only its verification continued; already verified files were not reuploaded. The resumed check passed. These failures did not alter GPU work, exported bytes or admission.

Scripts and exact command/exit logs: `storage_archive01/archive.py`, `cleanup_raw.py`, `commands.jsonl`. Results: `cloud_archive01.json`, `raw_deletion01.json`, `raw_restoration_index01.json`, `validation01.json`, `parent_check01.json`; persistent selected copies are in `evidence/d31_qualified_moe_inputs_20261031/storage01/`. Main's first update called124 a transfer timeout; the command record identifies it more precisely as the post-upload remote hash timeout.

The sole H20064 width64 job, original collector and affected-support consumer continue separately. Numerical review, residual source96/PREFILL/L2 gaps, complete compatible inputs, actual position-priced schedule support, routing review and clean G/E remain pending. No core change requires repeating the completed77/77 fidelity and519/519 cache-name comparison. D31.10 is unchanged; this step produces operator input evidence, not E2E accuracy.
