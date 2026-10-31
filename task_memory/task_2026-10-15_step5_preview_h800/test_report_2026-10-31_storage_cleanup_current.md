# D31 current storage cleanup — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Remove 12 archived historical fidelity ledger duplicates above 50 MiB; reuse restoration evidence, preserve active packages and record exact allocation and process checks. |

**PASS; completed and closed.** Removed **12 files**, totaling **749,224,204 logical bytes** and **749,256,704 allocated bytes** (714.546875 MiB). Allocation is the sum of each immediately rechecked file's `st_blocks * 512`; every file had one hard link. No directory was removed. The earlier 288-file cleanup and separate 96-file follow-up were not repeated or included in these totals.

| Exact root under `/data/ycfeng/tmp` | Removed scope | Files | Logical bytes | Allocated bytes |
| --- | --- | ---: | ---: | ---: |
| `d31_fidelity_dfi` | Baseline/candidate large historical stage ledgers | 6 | 374,612,102 | 374,628,352 |
| `d31_fidelity_kvz` | Candidate large historical stage ledgers | 3 | 187,306,051 | 187,314,176 |
| `d31_fidelity_wave` | Candidate large historical stage ledgers | 3 | 187,306,051 | 187,314,176 |
| Total | | 12 | 749,224,204 | 749,256,704 |

Selection reused the exact `large_files.json` and archive-member index from `evidence/d31_storage_cleanup_20261031/`; no recursive temp-tree or disk scan occurred. One shallow temp-root pass identified D31 names only. Deletion was limited to previously indexed `frontier_stage_batch_ledger.jsonl` regular files in these three completed fidelity roots, strictly above 52,428,800 bytes. All 384 previously deleted paths were excluded. The ten other still-present indexed large diagnostic/raw/stage files were retained. Newly active roots, including `d31_l2_source_variance_20261031_01`, were protected rather than inspected for deletion.

Task ownership and completed use are recorded in `test_report_2026-10-26_h200_profiles.md:166`, `test_report_2026-10-26_workflow_port.md:34`, `test_report_2026-10-27_kv_block_zeroing_host_time.md:51–62` and the dated wave fidelity entry currently at `progress.md:2220–2225`. These historical tests ran their 77 cases; retained comparisons distinguish config-only differences from identical metrics. Their large derived ledgers are exact archived duplicates. Logs, configurations, comparison results, metric summaries, smaller ledgers and caches remain local. The current user explicitly authorized this bounded removal; no new approval or archive campaign was needed.

The evidence directory is `evidence/d31_storage_cleanup_current_20261031/`:

- `restoration_index.json` was fsynced before removal. It contains every exact local path, SHA-256, bytes, inode/device, timestamps, allocation and archive/member mapping, plus the protection snapshot and reused receipts.
- `deleted_files.jsonl` journals each actual `rm -- <exact-file>` and its deletion timestamp; `deletion_receipt.json` records totals and preservation checks.
- `archive_check.json` records the exact read-only SSH command and fresh compressed archive checksum. `process_snapshot.json` records immediate root-readable local process visibility.
- `cleanup_current.py` retains the exact scoped inspection/deletion implementation. `validation.json` records final assertions and the complete changed-path list.

All **12/12 local SHA-256 values and sizes** match three exact members of the existing archive on `shai-ycfeng`: `/mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz`. At **2026-10-31T05:00:03.111970+00:00**, its **63,899,798 compressed bytes** still hash to `6721878d6761905deefec9a761623270f4ab47cf21d60da0374e7e60bea769c9`. The unchanged compressed hash proves this is the same archive whose complete **1,065 members** were verified in the prior follow-up receipt at 04:40:07 UTC. That complete verification was reused; no member campaign, upload or remote deletion was repeated. Restore any selected file from its exact indexed member into a new scratch directory; never overwrite an active tree. Actual extraction was not performed.

Immediately before removal, the root-readable snapshot saw **244 local processes**, **zero denied fields** and **zero references** to the three candidate roots through cwd, executable, command paths, open files or mapped files. It was less than 60 seconds old when deletion began. No environments or credentials were read. Each file then passed regular-file, single-link, no-symlink-path, inode/device, size, timestamps and allocation checks against the hashed inventory.

After removal, **12/12 deleted paths are absent** and **259/259 protected paths** retain existence and device/inode. This includes the original direct-profiling package/stage/input roots, original decode stages, native dependencies, L2 trainer cache, both event-probe roots, PREFILL follow-up, H20064 source follow-up and L2 source-variance evidence. Original supervisor **1352257** and collector **1468449** remain alive with unchanged start ticks **388363783** and **388408597**. All worktrees and unrelated-session files were outside the deletion allowlist. No process control, platform operation, source/core edit, main plan/progress/summary/handoff edit or Git commit occurred.

Commands ran from `/data/ycfeng/Frontier/.worktrees/step5-preview` using zsh and Python 3.10.6, with streaming hashes, at most three independent local readers, a 30 GiB virtual-memory limit and 60-second command timeout:

```sh
ulimit -Sv 31457280
timeout 60s python3 -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_current_20261031/cleanup_current.py prepare
timeout 60s sudo -n /usr/bin/python3 -B /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_current_20261031/cleanup_current.py processes > task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_current_20261031/process_snapshot.json
# The parallel read-only SSH checksum command is recorded exactly in archive_check.json.
timeout 60s python3 -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_current_20261031/cleanup_current.py delete
```

These three substantive invocations and SSH checksum exited zero. Do not rerun the deletion action. A preliminary document read used a mistyped filename and exited 2; it did not change files or affect the indexed selection. No simulator tests were necessary for this filesystem-only action.

Available disk space was **181,752,164,352 bytes** at 04:59:38 UTC and **182,501,203,968 bytes** immediately after deletion at 05:00:08 UTC. The shared-filesystem increase of 749,039,616 bytes is an observation; exclusive cleanup attribution is the **749,256,704 allocated bytes** above. Protection validation checks root/file identity and allowlist separation, not full active-tree hashes. Local process observations do not establish remote job state or future use. No further candidates were pursued after this bounded set.

The check-progress self-check confirms the scoped inspection, verified restoration binding, exact deletion and validation are complete. The route stayed within the requested cleanup; broader archives, raw-evidence removal and repeated prior cleanup remain outside this sidecar. Changed durable paths are only this report and this evidence directory; the twelve removed scratch paths are listed exactly in the journal and validation record.
