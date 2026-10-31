# D31 qualified MoE storage archive — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Archive five completed gzip inputs and their original receipts; reclaim only five subsequently authorized raw CSVs and preserve recovery evidence. |

**PASS.** Uploaded **5 gzip files + 5 original receipts**, totaling **1,259,975,257 bytes** (gzip **1,258,503,630**; receipts **1,471,627**). All **10/10 remote standard SHA-256 checks** passed. There were **10 successful file-upload commands and zero duplicate uploads**. All local qualified gzip files and original receipts remain intact.

Archive root on `shai-ycfeng`: `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/d31_qualified_moe_inputs_20261031_01/`. Worker equivalent: `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/d31_qualified_moe_inputs_20261031_01/`.

The authoritative result is `/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/cloud_archive01.json`. Scripts and logs are under the sibling `storage_archive01/`. Small durable receipts are in `evidence/d31_qualified_moe_inputs_20261031/storage01/`.

## Timeout 124 and recovery

The H20032 DECODE gzip upload completed successfully at **2026-10-31 10:24:59 UTC**, exit **0**, with **1,238,154,887 bytes** present remotely. Exit **124** occurred in the following **remote hash operation**, not the upload: `timeout 300s sha256sum -- <remote gzip>`. Its command receipt contains the correct remote size but no digest.

The existing `d31_direct_profiling_20261031_01/cloud_hash_block_probe04.json` attributes the slow path to FUSE small-read latency: the same 8 MiB sample took about 15.8–16.6 seconds with 32 KiB reads and 1.2–2.8 seconds with 8 MiB reads, with equal hashes. Recovery reused the already uploaded file and used `set -o pipefail` plus `timeout 300s dd if=<remote gzip> bs=8M status=none | timeout 300s sha256sum`. The full-file hash completed in **34.78 seconds** at **10:30:46 UTC** and equaled the original local receipt: `713ba80834c42446cd7f3bbdec6a46ce73b18b12d59f0f876e18c8186511e940`.

The four previously verified files were skipped. The large gzip was not uploaded again. Only its outstanding checksum, its receipt, and the four H20064 files remained. All archive work completed at **10:31:26 UTC**. `commands.jsonl` preserves the exact commands, times, exit codes and returned hashes.

An earlier directory-creation attempt failed before uploading because the remote parent was root-owned. The repair used existing `sudo -n` only to create the new archive directory and assign it to the current SSH user. Existing parent permissions were preserved.

## Subsequent explicit raw cleanup

The main agent selected only the five `export_state01.json` completed entries' `raw_source.path` files under the user's existing task-owned cleanup authorization after the corresponding `.consumer.json` was PASS, the new archive checksum passed, historical original-cloud full-hash evidence agreed with the current exporter raw SHA, original remote metadata/size matched, and no active consumer remained. This exact-file selection came from the main agent, not a new user request. Main owns the independent receipt review and archive commit.

All five consumers were PASS before deletion. Existing collection receipts establish original local/cloud full-hash equality; the current exporter rehashed each whole raw source and matched that receipt. Each local raw file's size matched and its mtime/ctime predated the exporter completion. Fresh, exact original-cloud metadata and sizes matched all five sources. Original raw cloud files were neither uploaded again nor deleted.

Immediately before deletion, root-readable local inspection saw **473 processes, zero matching references and zero denied fields**. Each raw file was a regular, single-link file with unchanged identity. Only five exact `/bin/rm -- <raw_source.path>` operations ran, with a fsynced restoration index and per-file deletion receipt. No directory was removed.

| Original raw input | Logical bytes |
| --- | ---: |
| H20032 PREFILL CUDA_EVENT | 18,913,611 |
| H20032 PREFILL KERNEL_ONLY | 18,909,305 |
| H20032 DECODE KERNEL_ONLY | 6,545,814,544 |
| H20064 PREFILL CUDA_EVENT follow-up | 37,843,390 |
| H20064 PREFILL KERNEL_ONLY | 37,833,159 |
| Total | **6,659,314,009** |

Actual reclaimed allocation, from each file's `st_blocks * 512`, was **6,659,325,952 bytes**. All five paths are absent; **25/25 protected files** retain identity, size and timestamps. The initial unrelated-test inspection found no new candidates and deleted nothing; prior cleanups were not repeated. Models, observations, all new qualified inputs, width64 files/jobs and collectors remained outside the deletion allowlist.

`raw_restoration_index01.json` includes each exact original local path, cloud/SSH recovery path, complete SHA256, bytes, original collection evidence, exporter receipt, consumer binding and fresh remote metadata. Restore to a new scratch path, then verify size and SHA256 before use. Restoration extraction was not executed; historical original-cloud full hashes were reused as explicitly authorized, rather than rereading those raw cloud files.

## Verification and handoff

Host Python: `/usr/bin/python3`, **3.10.6**; SSH remote Python: **3.12.3**. No conda environment was changed. Large operations used `ulimit -Sv 31457280`; upload and remote-hash limits were 1,800 and 300 seconds. Exact substantive commands, from `/data/ycfeng/Frontier/.worktrees/step5-preview`:

```sh
ulimit -Sv 31457280
timeout 7200s python3 -u -B /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/storage_archive01/archive.py
# Recovery used the same script and existing manifest with timeout 2400s.
timeout 120s python3 -u -B /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/storage_archive01/cleanup_raw.py prepare
timeout 120s python3 -u -B /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/storage_archive01/cleanup_raw.py remove
timeout 360s python3 -u -B /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/storage_archive01/validate.py
```

The final validator passed: ten preserved local files match their expected SHA256, remote inventory contains exactly ten expected paths and sizes, successful upload commands are unique, and all five raw deletion/allocation totals match the restoration index. This verification completed before Main requested that no additional full-file hashes run. No subsequent full-file hashes, additional cleanup, GPU operation, Pi operation, main-document edit or commit was performed by this storage subtask. Main receives the report and receipts for its independent review and separate commit. Production numerical/model acceptance remains owned by Main.
