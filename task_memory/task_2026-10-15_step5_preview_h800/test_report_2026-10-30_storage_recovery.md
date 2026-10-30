# D31 local storage recovery

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Add the completed analysis archive, remove nine derived CSVs and retain fitted caches; five archives verified. |
| 2026-10-30 | Complete user-authorized cleanup and verify the first four OSS archives before removing large local files. |

## Result and acceptance

PASS. Removed all 199 fixed temporary directories: 175 completed pytest directories,
17 reproducible git-archive bisect source exports and 7 obsolete smoke outputs.
The earlier duplicate/partial CSV cleanup removed 650,974,549 bytes. No worktree
was deleted. Root scripts/logs and selected smoke commands/summaries remain local.

Five archives preserve 8,375 files and 16,934,384,877 original bytes.
Total compressed size is 1,003,980,152 bytes. Remote verification checked
archive SHA256, gzip/tar readability, complete file inventory, each file size and
all member SHA256 values against manifests computed before upload. After those
checks, removed 1,168 archived large local files, totaling
16,430,931,335 bytes (16,433,512,448 allocated bytes).
All smaller files and per-directory OSS_ARCHIVE.json indexes remain local.
For the completed analysis archive, deletion is limited to nine derived CSVs;
all fitted model caches and result summaries remain local.

| Local directory under /data/ycfeng/tmp | Verified files | Original GB | Archive MB | Removed local GB | Integrity |
| --- | ---: | ---: | ---: | ---: | --- |
| `d31_diag` | 1,390 | 7.072 | 448.3 | 6.917 | PASS |
| `d31_item2b_e_fidelity_20261030` | 4,243 | 5.624 | 255.7 | 5.419 | PASS |
| `d31_agrs_fidelity` | 1,598 | 2.111 | 96.0 | 2.034 | PASS |
| `d31_item4_family_fidelity` | 1,065 | 1.406 | 63.9 | 1.355 | PASS |
| `d31_item2b_analysis_20261029` | 79 | 0.721 | 140.1 | 0.706 | PASS |

The filesystem had 63,878,393,856 available bytes
(59.49 GiB) at 2026-10-30T04:55:06.318879+00:00.
The fixed-directory removal snapshots were 15,310,020,608 bytes
before and 41,285,816,320 bytes after. Other sessions share the disk;
these deltas are observations, not an exclusive count of this task's reclaimed space.

## Exact commands and environment

Local host kun-workspace-vgen2, Python 3.10.6. SSH uses existing personal auth;
no credentials are printed. Task scratch: `/data/ycfeng/tmp/d31_storage_20261030/`.

```bash
timeout 600s python3 /data/ycfeng/tmp/d31_storage_20261030/remove_fixed.py
ulimit -v 31457280
timeout 7200s python3 -u /data/ycfeng/tmp/d31_storage_20261030/archive_retained.py > /data/ycfeng/tmp/d31_storage_20261030/archive01.log 2>&1
```

The archive script streams `tar --hard-dereference` through `pigz -p4 -1` and
SSH directly to the personal cloud volume, so no large local archive is created.
It checks tar/compressor/SSH exits, compares the transmitted stream hash remotely,
and verifies every archive member using Python tarfile before local removal.
Expected removal count 199, archive count 5 and all file hashes matching: actual
199/199,4/4,8296/8296 PASS; all completed commands exit 0.
No simulator tests were repeated for this filesystem-only operation.

First attempt failed before upload: `/mnt/ws-jfs/ycfeng/frontier` is root-owned
and the SSH user cannot create its archive subdirectory. Preserved `archive.log`;
the verified retry uses the writable personal root below. No permissions changed.

## Restoration index

- SSH host: `shai-ycfeng`.
- SSH root: `/mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01`.
- Worker/cloud root: `/mnt/codesign-exp/ycfeng/step5_archives/local_space_20261030_01`.
- The four initial files are named `<local-directory>.tar.gz`; each has a sibling
  `.manifest.json` and `.verification.json` on OSS.
- Durable local index: `evidence/d31_storage_20261030/archive_index.json`.
- Exact deleted-file lists and compressed original-file manifests are in the
  same evidence directory. Small smoke summaries are under `retained_smoke_summaries/`.

Restore a selected file into a new temporary directory, avoiding duplicate data
and overwrites of the retained local summaries:

```bash
mkdir -p /data/ycfeng/tmp/d31_restore_20261030_01
ssh shai-ycfeng 'cat /mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01/d31_diag.tar.gz' | tar -xz -C /data/ycfeng/tmp/d31_restore_20261030_01 d31_diag/dp4_tpot/curve/metrics/stepfun_ai_step_5_preview/online_serving/curve/frontier_ep_wave_lane_ledger.jsonl
```

This example was not executed; complete archive member verification already
establishes content preservation. Do not recreate whole diagnostic trees unless
needed. Active profiles `step5_d31_profiles_20261026`, runtime dependencies
`d31_item2b_env_20261029`, stage04 and native01 fitted caches remain local.
Item 2b resume02 completed with all six prior KERNEL_ONLY caches reused and the
RF grid unchanged. Finite numerical results are in `test_report_2026-10-30_item2b_native_curves.md`;
canonical coverage, routing and G/E remain open. Storage PASS grants no prediction acceptance.

## Completed analysis archive

The fifth archive is
`/mnt/codesign-exp/ycfeng/step5_archives/local_space_20261030_02/d31_item2b_analysis_20261029.tar.gz`;
use `/mnt/ws-jfs/ycfeng` for SSH. It preserves all 79 files present after finite
numerical evaluation, including fitted model caches. Archive/member hashes pass.
The nine removed local files are derived admitted CSVs (705,670,701 bytes).

```bash
ulimit -v 31457280
timeout 3600s python3 -u /data/ycfeng/tmp/d31_storage_20261030/archive_analysis.py > /data/ycfeng/tmp/d31_storage_20261030/archive_analysis.log 2>&1
```

This command exited 0. Its script, log, manifest and receipt are retained beside
the first four receipts. `archive_index.json` now includes all five archives;
every archive entry has its exact path. Total compressed bytes: 1,003,980,152.
