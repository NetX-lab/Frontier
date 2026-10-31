# D31: sixth qualified input archive and obsolete raw cleanup

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Verify the H20064 assembled input archive and remove eleven inactive task-owned files. |

## Result

PASS. The sixth input, its receipt, preparation manifest and recovery dependencies are archived under `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/d31_qualified_moe_inputs_20261031_01`, accessed through `ssh shai-ycfeng` as `/mnt/ws-jfs/ycfeng/...`. All41 archived files,1,169,520,697 bytes, have matching full remote SHA256. The gzip itself is1,152,427,928 bytes with SHA256 `e584e06e00976cb40204e2fe979f29354199a97976192d984ea846bbdab86f14`.

Four existing original raw cloud copies,7,948,419,436 bytes, were hash-verified without reupload. The exact recovery index was saved and uploaded before deletion: `storage_archive02/restoration_index.json`,475,269 bytes, SHA256 `eab5deff00ee26b79413401fe57b70f4353f3c0a24350ace05ef6b6830daf44d`. It includes original heldout recovery; qualified inputs cannot restore excluded or heldout observations.

Eleven obsolete local files were removed: original H20064 train/heldout, width64 train/heldout and seven completed width64 admitted CSVs. They released9,409,253,376 allocated bytes (9,409,227,940 logical bytes). The claim uses the removed files' allocated block sums, not shared-filesystem free-space changes. All eleven paths remain absent in the parent's readback. Six active qualified gzip inputs,168 static evidence files and381 recorded active cache files remain. Both original fit supervisors remain active; their dynamic cache contents may change normally.

## Verification and commands

Independent worker receipt `validation.json` is PASS at11:20:50UTC. Before deletion, a privileged local process snapshot at11:19:40UTC examined473 processes with zero permission blind spots or candidate readers; deletion completed within60 seconds. The operation removed only exact files with `/bin/rm -- <path>`, never a directory, cloud original, shared source or worktree. This is a point-in-time reader check; future raw consumers must restore from the index into fresh scratch paths.

Python `/usr/bin/python3`,3.10.6; `ulimit -Sv 31457280`; scratch root `/data/ycfeng/tmp`. Exact commands, SSH argv, exits and hash output are retained in `evidence/d31_qualified_moe_inputs_20261031/storage02/commands.jsonl`. Entries ran `archive_followup.py prepare/archive/verify-raw` with60/1800/720-second limits, and `cleanup_followup.py index/remove` with60/90-second limits. Two preparation boundary assertions and the first index attempt's dynamic-cache assertion failed before deletion; the exact exporter path and separate static/dynamic checks resolved them. No cloud-transfer failure occurred.

Detailed report, scripts, full archive/deletion receipts and recovery index are retained in `evidence/d31_qualified_moe_inputs_20261031/storage02/`. Parent verifies retained hashes and removal sums without repeating upload, native measurements, fits or support. D31 admission, current G/E and default77/77 evidence are unchanged.
