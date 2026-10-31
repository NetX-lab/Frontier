# D31 storage cleanup follow-up — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Complete bounded removal of 96 verified old fidelity ledger duplicates, preserve both diagnostic stages and L2 trainer caches, and record exact restoration and validation evidence. |

## Result and authorized scope

**PASS.** This follow-up removed **96 exact old test ledger files**, totaling **854,109,346 logical bytes** and **854,343,680 allocated bytes** (0.795670 GiB). Allocation accounting uses each file's immediately rechecked `st_blocks × 512`; every deleted file had one hard link. No directory was deleted.

The fixed root is `/data/ycfeng/tmp/d31_fidelity_dde`. The existing `test_report_2026-10-26_h200_profile_plan.md:86` records fresh baseline and candidate execution with **77/77 identical**, no failures. Those historical large JSONL duplicates are no longer the active test or profiling inputs. This follow-up selected only files already present in the previous exact-path inventory, of at least 1 MiB, below `baseline/cases/.../metrics/` or `candidate/cases/.../metrics/`. Their complete content remains available in the already verified personal-cloud archive. All logs, small ledgers, comparison outputs, metric summaries, caches and directories remain local.

Authority: the explicit user request for bounded timely parallel cleanup; task `requirements.md` lines 108–128, inspected again before closing; the prior storage-cleanup report and 2026-10-30/31 evidence. The follow-up protection instruction adds `d31_source_event_probe_20261031_02`, job `exp-1031-124021-199056` and PIDs 1965600/1965603, and retains stage01 evidence and the active L2 trainer cache.

The previous **288-ledger** cleanup was not rerun or included in this follow-up's totals. No other candidate root was selected. There were no core/main-record edits, Git commits, job controls, worktree changes or cloud uploads by this follow-up.

## Exact removed files and recovery

All exact old file paths, logical bytes, allocated bytes, inode/device, link count, modification timestamps and SHA256 values are recorded in:

- `evidence/d31_storage_cleanup_followup_20261031/candidate_files.json`: the fixed pre-deletion file inventory.
- `deleted_files.jsonl`: one durable journal record for each actual removal.
- `deletion_plan.json` and `deletion_receipt.json`: expected and observed totals and immediate disk snapshots.
- `restoration_index.json`: original local path to exact archive/member mapping, written before any deletion.

| Removed scope | Files | Logical bytes | Allocated bytes |
| --- | ---: | ---: | ---: |
| Completed `d31_fidelity_dde` baseline/candidate ledger duplicates | 96 | 854,109,346 | 854,343,680 |

No new archive or upload was necessary. The existing archive was fully reverified over SSH before local removal:

- SSH host: `shai-ycfeng`.
- SSH archive: `/mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz`.
- Worker/cloud archive: `/mnt/codesign-exp/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz`.
- Archive SHA256: `6721878d6761905deefec9a761623270f4ab47cf21d60da0374e7e60bea769c9`.
- Compressed size: **63,899,798 bytes**.
- Verification completed: `2026-10-31T04:40:07.670411+00:00`.
- All **1,065** regular members, totaling **1,405,983,931 original bytes**, matched the recorded inventory, member size and SHA256. Archive SHA256 and gzip/tar readability passed.
- All **96/96** selected local files matched their exact archive member size and SHA256. There were no unmatched candidates.

`archive_verification_command.json` retains the exact SSH argument array and remote Python command. The receipt, stdout and stderr remain in this evidence directory. SSH access read only the stated personal archive. No other cloud directory was accessed.

To restore a selected file, use its exact `restoration_index.json` member and extract into a new scratch directory under `/data/ycfeng/tmp`. The archive member path may differ from the old local path. No restoration extraction was performed, and no active tree should be overwritten.

## Protected files and live processes

The deletion allowlist has no overlap with any protected path. `protected_files_before.json` enumerates **257** exact protected roots/files; final validation confirms the same device/inode and existence for every entry, with **221** selected file SHA256 values unchanged.

| Protected scope | Evidence and observation |
| --- | --- |
| Original direct-profiling root | `/data/ycfeng/tmp/d31_direct_profiling_20261031_01` remains protected, including active inputs, collection outputs and native caches below it. |
| Original launch supervisor and collector | PIDs **1352257** and **1468449** exist after removal with their original process start times. |
| Original H20032 decode stage | `/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/decode_kernel_only/stage`, its manifest and original frozen train/held-out inputs remain protected. |
| Original H20064 decode stage | `/data/ycfeng/tmp/d31_h20064_supplement_20261030_01/stages/decode_kernel_only/stage`, its manifest and original frozen train/held-out inputs remain protected. |
| All eight original package stages and operation directories | Indexed from the original `ready_packages01.json`; stage manifests and available frozen input files are validated. Their source checkout is protected. |
| Diagnostic stage01 and all its evidence | `/data/ycfeng/tmp/d31_source_event_probe_20261031_01` remains fully outside the deletion allowlist. |
| Diagnostic stage02 and all its evidence | `/data/ycfeng/tmp/d31_source_event_probe_20261031_02`, its stage and manifest remain protected. The user identifies job `exp-1031-124021-199056`; this follow-up performs no platform inspection or control. |
| Minimal PREFILL follow-up stages | `/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01` remains fully protected. |
| Current L2 trainer cache | `/data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01`: **197** files preserved, including **55** model cache files; retained selected hashes match. |
| Other current native inputs and dependencies | Original supplement/inventory roots, `d31_moe_stages_20261030`, `d31_item2b_analysis_20261029`, `d31_item2b_curves_20261030`, `step5_d31_profiles_20261026`, and runtime dependency roots remain outside the allowlist. |
| Remaining old test evidence | **921** files are unchanged in inode, size, mtime and ctime, including **68** large `run.log` files totaling **500,746,954 bytes**. All directories and cache subtrees are retained. |

Both additional diagnostic PIDs **1965600** and **1965603** were initially observed through `/proc` after the user's instruction. They were absent when the protection snapshot was extended and remain absent in final validation. This is a process-exit observation only; it does not establish the RJob terminal state or initiating reason. No signal, stop, submission or retry was issued. Stage protection persists independently of process liveness.

The complete root-readable process snapshot immediately before deletion saw **238 processes**, **zero denied fields** and **zero references** to the selected root through cwd, command-path, open-file or memory-map paths. It was checked within 60 seconds of deletion. The earlier snapshot overlapped local content verification and was not used to authorize deletion. The process scripts do not read environment variables or credentials.

## Exact commands and environment

Host: `kun-workspace-vgen2`; workspace: `/data/ycfeng/Frontier/.worktrees/step5-preview`; shell: `zsh`; Python: `/usr/bin/python3`, **3.10.6**, GCC 11.3.0. No conda environment was activated or modified, and no dependencies were installed. The remote verifier uses the existing `python3` on `shai-ycfeng` and records its exact command; its version was not separately probed.

Every substantive local inspection or deletion invocation used `timeout 60s` and `ulimit -Sv 31457280`, a 30 GiB virtual-memory limit. Remote archive verification applied the same limit and 60-second timeout. Local hashing and remote archive verification ran independently in parallel; restoration-index creation, final process recheck, deletion and validation were sequential. Commands were run from the workspace root:

```bash
ulimit -Sv 31457280
timeout 60s python3 -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_followup_20261031/prepare_cleanup.py
timeout 60s python3 -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_followup_20261031/verify_archive.py
timeout 60s sudo -n /usr/bin/python3 -B /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_followup_20261031/inspect_processes.py
timeout 60s python3 -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_followup_20261031/extend_protection.py
# restoration_index.json was written and checked before the next command.
timeout 60s sudo -n /usr/bin/python3 -B /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_followup_20261031/inspect_processes.py active_references_before_delete.json
timeout 60s python3 -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_followup_20261031/delete_verified_files.py
timeout 60s python3 -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_followup_20261031/verify_cleanup.py
```

`commands.json` records exact invocation paths, parallel ordering, outcomes and the protection-snapshot failure. Do not rerun the deletion script: the indexed files are now absent. Each actual removal used the argument array `['/bin/rm', '--', exact_file_path]` after checking regular-file type, one hard link, no symlink path, inode/device, size, mtime/ctime and allocated blocks against the verified inventory. Every removal was journaled and fsynced.

Initial observations and corrections were bounded:

1. An exploratory read with unversioned `python` returned exit 127 (`command not found`); all subsequent inspection used the installed `python3`.
2. `timeout 60s systemd-run --scope -p MemoryMax=30G python3 - <bounded metadata inspection>` returned exit 1 with `Failed to start transient scope unit: Interactive authentication required.` No scope or inspection started. The existing 30 GiB virtual-memory limit was used instead.
3. One top-level directory iteration stopped at its explicit 20,001-entry cap without yielding a usable D31-root inventory. It was abandoned; candidate selection used only the existing exact-path evidence and one known test root. There was no full temp-tree or full-disk scan.
4. The first protection extension returned `AssertionError: 1965600`, before writing any deletion or changing stage files. The corrected auxiliary check records departed additional PIDs as observations while requiring the original supervisor/collector and preserving all stage roots. The successful protection check was run once after that correction. Original error evidence is retained in `protection_extension_initial_failure.json`.

No simulator test was rerun because this change only removes verified old file duplicates. The meaningful verification is filesystem state, content preservation and exact recovery evidence.

## Validation

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Task-owned completed-root candidates | 96 exact old ledgers | 96 | PASS |
| Local-to-cloud SHA256 and size matching | Every candidate matches | 96/96; zero unmatched | PASS |
| Complete existing archive verification | Inventory, sizes, archive/member SHA256 match | 1,065/1,065 | PASS |
| Restoration index precedes removal | Exact mapping exists before rm | 96 indexed files, index written first | PASS |
| Immediate process visibility | No denied fields or selected-root reference | 238 processes; 0 denied; 0 references | PASS |
| Exact deletion accounting | 96 files; no directory removal | 96; 854,109,346 logical / 854,343,680 allocated bytes | PASS |
| Deleted files absent | Every selected file absent | 96/96 | PASS |
| Other old evidence unchanged | Every recorded retained file unchanged | 921/921; all 68 large logs unchanged | PASS |
| Protected stage/input/cache paths | Same inode and existence; selected hashes match | 257/257 paths; 221/221 hashes | PASS |
| Original launcher identities | Both original PIDs remain alive | 1352257 and 1468449, start times unchanged | PASS |
| L2 trainer cache preservation | 55 models and recorded files remain | 55 model caches; 197 root files | PASS |
| Changes confined to requested artifacts | Separate report and follow-up evidence only | Exact list in `changed_paths.txt` | PASS |

## Disk observations and limits

| Observation | UTC timestamp | Available bytes |
| --- | --- | ---: |
| Immediately before deletion | 2026-10-31T04:43:27.733660+00:00 | 181,818,306,560 |
| Immediately after deletion | 2026-10-31T04:43:30.755923+00:00 | 182,672,560,128 |
| Final preservation check | 2026-10-31T04:43:31.241306+00:00 | 182,672,535,552 |

The immediate available-byte increase is **854,253,568 bytes**. It is a shared-filesystem observation, not exclusive cleanup attribution. The exact per-file allocated-byte total remains **854,343,680**.

This is a bounded cleanup, not an assertion that every obsolete file on the host has been found. All other candidate roots stay outside scope. Active directories can change concurrently; their full-tree hashes are not claimed unchanged. Selected protected input/cache hashes and existing-root identity are verified. Complete archive-member hashing establishes preservation; actual restoration extraction was not tested. Process observations do not establish platform job results. Storage PASS does not imply profiling admission, numerical accuracy or D31 G/E acceptance.

## Changed paths

- `task_memory/task_2026-10-15_step5_preview_h800/test_report_2026-10-31_storage_cleanup_followup.md`.
- Files listed exactly in `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_followup_20261031/changed_paths.txt`.

The evidence manifest retains file sizes and SHA256 values for the report and this evidence package, excluding its own self-hash. Shared main-session task-record changes are outside this follow-up's ownership. No main record was edited or staged here.
