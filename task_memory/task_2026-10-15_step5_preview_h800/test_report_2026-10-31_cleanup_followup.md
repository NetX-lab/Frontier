# D31 bounded cleanup follow-up — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Retain the single cleanup07 delta check after cleanup06; zero obsolete payloads, deletions, reclaimed bytes or uploads. |
| 2026-10-31 | Verify eight completed metadata-test CSV removals, freeing62636032 allocated bytes. |
| 2026-10-31 | Retire49 completed H20064 fit intermediates, freeing6831812608 allocated bytes; preserve raw files/models and the active support consumer. |
| 2026-10-31 | Retire the completed H20032 local held-out duplicate, freeing 340,520,960 allocated bytes; retain training data for production input assembly. |
| 2026-10-31 | Remove63 completed H20032 fit intermediates, reclaiming7,546,957,824 allocated bytes; retain all raw inputs/models and original H20064/support processes. |
| 2026-10-31 | Archive eight historical traces and delete twelve obsolete test files; verify853,168,128 allocated bytes reclaimed. |
| 2026-10-31 | Verify 168 additional archived obsolete ledgers removed, freeing 802,430,976 allocated bytes; preserve the complete recovery journal. |
| 2026-10-31 | Correct CPU-consumer lifecycle attribution to the main agent; retain the user's explicit cleanup authorization and all deletion evidence. |
| 2026-10-31 | Remove 12 additional archived wave/transfer ledger duplicates from one completed fidelity root; record deduplication, recovery, process visibility and preservation checks. |
| 2026-10-31 | Add the newly active decode-support directory and sole CPU consumer 02 to the protection record; no additional deletion or scan. |

## Recovery-era incremental cleanup07 — November 1, 2026

PASS for this bounded cleanup only. Independent worker Copernicus inspected the immediate recovery root once, using cleanup06's 2026-11-01 04:12:13.796620 HKT timestamp as the baseline. Of 46 entry names, 34 protected entries were excluded before metadata reads; the remaining 12 regular files received only lstat and were unchanged. No recursive scan or symlink traversal occurred. No new unprotected obsolete test payload of at least 64 MiB existed. Actual deletion paths [], deleted files 0, allocated bytes reclaimed 0, uploads 0. Do not repeat the inspection.

The worker used /usr/bin/python3 (3.10.6), ulimit -Sv 31457280 and a 60-second command timeout. The exact scoped command description, metadata observations, exclusions and zero-action checks are retained in evidence/d31_init_recovery_20261101_01/cleanup_consumed07_01/cleanup07_receipt01.json. Expected: inspect only new/changed unprotected task test files, stop at zero candidates, and preserve the original launchers, observers, options, inputs, caches and logs. Actual: all zero-action expectations PASS; both case trees and prior fixtures were excluded. No GPU, OSS, process-control or source action occurred.

Main integration parsed the receipt and verified copied SHA256/size for the receipt and current check-progress06.md, using timeout 45s /usr/bin/python3 under the same memory cap. retention07_receipt01.json records exact source/retained paths and hashes. Verification is filesystem/JSON evidence only; no model, support, simulator or fidelity test was repeated. The self-check keeps the existing actual runtime consumption before compatible inputs, routing review and clean G/E. This cleanup establishes no position coverage, numerical admission or new G/E result.

## Completed H20064 fit intermediates at 09:06 UTC

**PASS:49 completed `admitted_*.csv` intermediates removed**, totaling6,831,812,608 allocated bytes (6.362621GiB), after original49/49 fitting ended at09:04:41.992744UTC. Only the immediate `analysis01/KERNEL_ONLY` files in the original H20064 decode result directory were selected. The652 previously removed paths are excluded; no cleanup was repeated.

Worker Raman completed deletion at09:06:23.714424UTC. Both original raw CSVs,98 duration/count PKLs,196 cache entries,49 exact consumer model links and264 protected files remain unchanged. Main integration verifies retained evidence hashes,49 journal paths and allocation totals, all49 absences and264 protected metadata records. The initial parent checker expected an `event` field; this journal instead records `unlinked_at_utc` on each row. Only the checker was corrected. No deletion or underlying result was repeated or changed.

The user authorized task-owned cleanup; the main agent selected the exact slice and sent its completion notice. The retained manifest authority sentence and `expected_final_partitions_from_user` field attribute those parent decisions imprecisely. `parent_integration.json` records this correction; raw deletion evidence is preserved. The completed original summary independently establishes49 partitions.

Full commands, environment, exact manifest, source-use evidence, preservation checks and one-time deletion journal are in `evidence/d31_cleanup_followup_20261031/completed_h20064_fit01/`, including its English `test_report_2026-10-31_completed_h20064_fit01.md`. The executed command was `timeout 60s python3 -B /data/ycfeng/tmp/d31_cleanup_completed_h20064_fit01/complete_cleanup.py` with `ulimit -Sv 31457280`, system Python3.10.6 and main-worktree CWD; exit0/PASS. Do not rerun it. No raw hashing, fit, support query, cloud operation or process control occurred. Original support consumer2504783 and its child continue. This finite cleanup is complete; numerical/support admission remains separate.

## Completed H20032 held-out duplicate at 08:49 UTC

**PASS: one local held-out CSV removed**, freeing 340,520,960 allocated bytes (324.746094 MiB). The original fit, complete P/D support and independent numerical review had finished. The 6,545,814,544-byte training CSV remains local because compatible production input assembly is still pending. All models, frozen inputs, summary/observation/prediction files and consumer indexes remain. This is a new file after the preceding 651 removals; no old cleanup command was repeated.

Independent worker Raman inspected only the completed H20032 decode result directory and its exact dependencies. The retained cloud copy is `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20032_decode_kernel_only_20261030_01/heldout/moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv`, available through `shai-ycfeng:/mnt/ws-jfs/ycfeng/` with the same suffix. Expected size is 340,517,670 bytes and SHA256 is `ab587f81473b6f92cd5d524ae8c8b1dce8c7439a872293add344864fe4db32bb`. The exact local restoration target is in `completed_h20032_raw01/result.json` under this report's evidence directory.

The original complete cloud/local hash proof is reused. Before deletion, a fresh local hash and unchanged local identity matched; a read-only SSH check confirmed exact cloud path, size and earlier mtime. This metadata check does not independently rehash today's remote content. No cloud write or additional upload occurred. The unlinked file had one hard link; allocation is its pre-deletion `st_blocks * 512`, not a host free-space delta.

The initial user-level open-file scan stopped on insufficient `/proc` visibility, before deletion. A subsequent read-only root scan found no references or permission omissions. The deletion journal records one unlink at2026-10-31T08:49:45.063994Z, followed by264 unchanged scoped files and334 distinct protected dependencies. H20064 fitter982724, collector3634682 and consumer2504783 retained their command/start identities; no process was controlled. Main-agent integration verifies all11 retained artifact hashes, the exact single journal entry, absent held-out path and retained training source. PASS.

Commands (already completed; do not repeat the deletion) used `/usr/bin/python3` 3.10.6 from the main worktree:

```bash
ulimit -Sv 31457280
timeout 60s python3 -B /data/ycfeng/tmp/d31_cleanup_completed_h20032_raw01/inspect.py
ulimit -Sv 31457280
timeout 60s python3 -B /data/ycfeng/tmp/d31_cleanup_completed_h20032_raw01/retire_heldout.py
```

The scripts, original error context, read-only SSH argv, inventory, recovery mapping and final checks are retained in `evidence/d31_cleanup_followup_20261031/completed_h20032_raw01/`. The scoped check found no other disposable large file. This ends this cleanup slice; original H20064 numerical/support work continues. No profile admission, routing or G/E result changes.

## Completed H20032 fit intermediates at 08:13 UTC

**PASS: 63 newly obsolete training CSVs removed**, totaling **7,546,824,997 logical bytes** and **7,546,957,824 allocated bytes (7.028652 GiB)**. These are exactly the immediate `admitted_*.csv` files beneath the original H20032 decode `analysis01/KERNEL_ONLY` directory. They do not overlap any of the588 earlier deletions; this journal now accounts for651 distinct removed paths across the recorded batches. Allocation totals come from each file's checked `st_blocks * 512`, not from the host-wide free-space change.

The original fit completed naturally at08:04:20.771281UTC with63/63 fitted partitions and full held-out outputs. Its old PID3996963 no longer exists. The sole consumer loads retained `.pkl` models through verified model-index symlinks; source inspection confirms it does not reopen these CSVs. All original native CSVs (also retained on the recorded personal cloud paths), frozen input JSONs, predictor configuration, completed summary/observations/predictions and every fitted model remain. No archive upload is needed for these disposable derived files. The exact reconstruction inputs and selection source are in the retained manifest; no regeneration was performed.

Independent worker Avicenna prepared the final allowlist after the main agent narrowed the earlier blanket protection to the63 completed-fit intermediates only. Its initial active-fit exclusion remains historical. The main agent reviewed source use, completion,63 exact paths, stable metadata,63 model links and the588-path exclusion, then executed `remove_completed_csvs.py` at08:13:10–08:13:11UTC under the user's existing direct-cleanup authorization. Before unlinking, it rechecked every path, inode, size, mode/link count and timestamps. The post-check verifies63 absent paths,132 unchanged raw/config/model/link dependencies and the unchanged completion receipt. No directory, H20064 file, active model, job or consumer was removed or controlled.

```bash
ulimit -Sv 31457280
timeout 60s python3 -B \
  /data/ycfeng/tmp/d31_decode_completed_cleanup_20261031_01/completed01/remove_completed_csvs.py
```

The command ran from the main worktree with Python3.10.6 and returned0/PASS. Durable evidence is `evidence/d31_cleanup_followup_20261031/completed_h20032_fit01/`: exact manifest, preparation checks/source-use evidence, removal script, per-file deletion journal and final result. The original collector PID3634682, H20064 fitter PID982724 and support consumer PID2504783 remain active. Host free space was184GiB after removal; other sessions can also change that host-wide figure.

Mainline self-check: this is the user's requested parallel cleanup, limited to files whose lifecycle just ended. Stop cleanup here and return to the existing H20032 support/numerical review and H20064 original fit. No profiling input, admission threshold, routing policy or E2E result changed.

**Initial batch PASS; completed.** Removed **12 additional files**, totaling **156,973,638 logical bytes** and **156,999,680 allocated bytes** (**149.7265625 MiB**). Allocation is the sum of the immediately rechecked `st_blocks * 512`; each file had one hard link. No directory was removed. Operator profiling, price admission and D31 G/E acceptance are unchanged.

Author/reviewer: **Codex, the default reviewer in the current session**. Scope is the user's new bounded parallel cleanup instruction, plus `requirements.md:119–129`, reread before closing. Only this report and `evidence/d31_cleanup_followup_20261031/` were written in the repository. No core, main requirements/plan/progress/summary, other-session, `position_routing`, `.pi` or `.cortexkit` edit occurred. No Git staging/commit or GPU/platform operation occurred.

## Additional bounded batch at 06:02 UTC

Independent Codex worker Laplace removed 168 additional obsolete ledgers from the already inventoried completed `d31_fidelity_dfi`, `d31_fidelity_kvz` and `d31_fidelity_wave` roots. They total 802,020,850 logical bytes and **802,430,976 allocated bytes**. The prior 408 deleted paths were excluded. All 168 files match exact members and SHA-256 values in the unchanged cloud archive above. The preserved receipt contains the literal removal commands, exact paths, pre-removal identities, recovery mappings and timestamps; no directory was removed.

Main-agent integration verified all 168 paths absent, all 168 unique deletion journal entries present and allocation totals equal. The worker's deletion-time verification preserves all 260 protected entries and 136 indexed logs (1,001,322,886 bytes), with no active source/collector/support/model overlap. No GPU, Pi or Git operation was delegated. The archive remains unchanged; no upload or repeated member validation was necessary. Evidence: `evidence/d31_cleanup_followup_20261031/followup02_receipt.jsonl` and `followup02_integration.json`. The temporary source receipt is `/data/ycfeng/tmp/d31_cleanup_20261031_followup02/receipt.jsonl`.

Python3.10.6 and the same timeout/30GiB limits were used. This is a cleanup PASS only; no simulator, profile-admission or E2E result changes. The bounded cleanup stops here.

## Previous completion and exact selection

Read-only commit inspection confirms the existing completed deliverables:

| Prior commit | Recorded cleanup | Completion reconfirmed |
| --- | --- | --- |
| `6cede665956470e68e19417f888a9e3be1a6af0c` | `test_report_2026-10-31_storage_cleanup_current.md`; 12 stage-batch ledgers; 749,256,704 allocated bytes | Receipt/validation PASS; all 12 paths currently absent |
| `986f29296e898ebfe8221d99e28173073b619bee` | `test_report_2026-10-31_storage_cleanup_followup.md`; 96 old `d31_fidelity_dde` ledgers; 854,343,680 allocated bytes | Receipt/verification PASS; all 96 paths currently absent |

The earlier 288-file deletion receipts were also included in the exclusion set. **396/396 prior deleted paths are absent**, with no overlaps among the four journals. None was selected again, and their bytes are excluded from this report's totals. No historical deletion script was rerun.

Candidate selection used only the existing exact-path `evidence/d31_storage_cleanup_20261031/large_files.json`, not a recursive temp-tree or disk scan. The fixed root is `/data/ycfeng/tmp/d31_fidelity_dfi`; only remaining regular, single-link wave/transfer JSONL ledgers of at least **10,485,760 bytes** under `baseline/cases/.../metrics/` or `candidate/cases/.../metrics/` were selected. The selected paths have no symlink component and still match the previous inventory's device/inode, size, allocation and timestamps.

| Additional removed files | Count | Logical bytes | Allocated bytes |
| --- | ---: | ---: | ---: |
| `frontier_ep_wave_lane_ledger.jsonl` | 6 | 89,857,888 | 89,866,240 |
| `frontier_transfer_ledger.jsonl` | 6 | 67,115,750 | 67,133,440 |
| Total | 12 | 156,973,638 | 156,999,680 |

The wave ledgers are the baseline/candidate pairs for `dp_moe_coloc_online_lanes2`, `coloc_moe_offline_ep4` and `dp_moe_pdd_online_lanes2`. The transfer ledgers are the pairs for `pdaf_moe_online_ep2`, `pdaf_moe_offline_ep2` and `pdaf_moe_offline_ep2_many`. These are different files from the twelve previously removed stage-batch ledgers.

Completed use and task ownership are established by `test_report_2026-10-26_h200_profiles.md:165–174`, `test_report_2026-10-26_workflow_port.md:34` and the accepted preceding cleanup record. The historical baseline was used for completed 77-case fidelity comparisons. Logs, config differences, results and small summaries remain local; the exact removed content remains recoverable from the existing archive. No new fidelity comparison was run.

## Recovery and consumption checks

`selection.json` was fsynced at **2026-10-31T05:11:18.419513+00:00**, before any removal. It contains every exact local path, SHA-256, stat identity/allocation, archive/member restoration mapping, previous-receipt hashes and preservation snapshots. **12/12 local sizes and SHA-256 values match exact members** of:

- SSH host/path: `shai-ycfeng:/mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz`.
- Corresponding cloud path: `/mnt/codesign-exp/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz`.
- Compressed size: **63,899,798 bytes**.
- Fresh compressed SHA-256 at **2026-10-31T05:11:22.852510+00:00**: `6721878d6761905deefec9a761623270f4ab47cf21d60da0374e7e60bea769c9`.

The fresh hash proves the archive is unchanged from the complete **1,065/1,065-member** size/SHA-256 verification at `2026-10-31T04:40:07.670411+00:00`, totaling **1,405,983,931 original bytes**. That complete verification and member index were reused; there was no repeated member campaign, upload or full archive download. `archive_check.json` retains the exact bounded SSH command and outcome. Restore a selected file using its exact indexed member into a new scratch directory; actual restoration extraction was not performed.

Immediately before deletion, the existing root-readable local process inspection mechanism observed **249 processes**, **0 denied fields** and **0 references** to the candidate root through cwd, executable, command-path tokens, open files or mapped files. The snapshot was **0.31459 seconds old** at deletion validation. It read no environments and recorded no credentials or unfiltered command lines. This is point-in-time local consumption evidence; it does not determine remote job status or future use.

The deletion allowlist has no overlap with the **259** protected roots/files carried forward from the prior snapshot. These include original direct collector/package inputs, both decode stages, current L2 candidates/trainer cache, native dependencies, both event-probe roots and source follow-up/variance evidence. Current G/E inputs and fitted models remain outside the sole historical-root allowlist. All protected paths retain device/inode, file type and existence after deletion; no full active-tree content-hash claim is made.

After the completed deletion, the main agent added **`/data/ycfeng/tmp/d31_decode_support_20261031_01`** to the protection list. The entire directory and current fitted models are protected. Its fresh directory device/inode are **64784/679677476**; overlap with both the completed deletion journal and candidate allowlist is **0**. This adds one distinct directory to the original 259-path snapshot, for **260 protected path entries**. The original deletion-time snapshot and byte totals remain unchanged. `protection_extension.json` records this extension.

The main agent identifies **02** as the sole CPU consumer, continuation tool **15393**, and reports that the initial CPU consumer was stopped. 02 waits for the original collector, then reuses the existing `moe_curve_coverage.py` and fitted models. These lifecycle statements are attributed to the main agent; tool 15393 is not treated as an operating-system PID. No process control, consumer execution, model inspection, additional candidate search or deletion occurred for this extension.

Original supervisor **1352257** and collector **1468449** remain alive with unchanged start ticks **388363783** and **388408597**, respectively. The other **146 indexed large files** in the historical root retain exact stat identity, size, allocation and timestamps, including **68 run logs totaling 500,746,954 logical bytes**. Smaller evidence and directories were outside the file allowlist.

## Commands, environment and validation

Host: `kun-workspace-vgen2`; cwd: `/data/ycfeng/Frontier/.worktrees/step5-preview`; shell: zsh; Python: `/usr/bin/python3`, **3.10.6**. No conda environment was activated or changed. All substantive hashing, SSH checks, process inspection and deletion ran with **`timeout 60s`** and **`ulimit -Sv 31457280`**, the existing **30 GiB virtual-memory limit**. This follows the previous cleanup's recorded fallback because a systemd memory scope required interactive authorization. Remote checksum inspection used the same limits.

The exact substantive child commands were:

```sh
ulimit -Sv 31457280
# Independent preparation and checksum commands ran in parallel.
timeout 60s python3 -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_cleanup_followup_20261031/cleanup_followup.py prepare
timeout 60s python3 -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_cleanup_followup_20261031/cleanup_followup.py archive
# Process stdout was parsed, checked and fsynced to process_snapshot.json before deletion.
timeout 60s sudo -n /usr/bin/python3 -B /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_cleanup_followup_20261031/cleanup_followup.py processes
timeout 60s python3 -B task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_cleanup_followup_20261031/cleanup_followup.py delete
```

All four commands exited **0** with empty stderr. The retained script imports only the prior stat/hash/launcher/process readers; it never calls their preparation or deletion actions. Each actual removal used `['/bin/rm', '--', exact_selected_path]` after another identity, allocation, single-link and no-symlink check. `deleted_files.jsonl` journals and fsyncs every removal. **Do not rerun the deletion action.** A preliminary document-read invocation used unavailable `python` and exited 127; subsequent reads used `python3`. It made no changes.

| Acceptance check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Deduplication | Prior cleanup not repeated | 396 prior paths excluded; all absent; zero new-path overlap | PASS |
| Content recovery | Every new candidate matches preserved content | 12/12 exact size/SHA-256 member matches; unchanged archive hash | PASS |
| Consumption visibility | No candidate references or denied fields | 249 processes; 0 references; 0 denied | PASS |
| Removal | Exact selected files only | 12/12 absent; 156,999,680 allocated bytes; 0 directories | PASS |
| Protected stage/input/cache identity | Preserve every snapshot entry | 259/259 present with same device/inode/type | PASS |
| Other indexed historical evidence | Preserve every retained file | 146/146 unchanged; 68/68 large logs retained | PASS |
| Original collector/supervisor | Preserve process identity | Both PID/start-tick pairs unchanged | PASS |
| Durable deliverables | Independent report and small receipt evidence only | Exact artifact list/hashes in `validation.json` | PASS |

Filesystem verification settles this cleanup's criteria; no simulator/pytest/GPU test was run. The evidence package is small and contains no ledger payload, full trace, environment dump or credential data.

| Disk snapshot | UTC timestamp | Available bytes |
| --- | --- | ---: |
| Before removal | 2026-10-31T05:12:01.540436+00:00 | 182,528,172,032 |
| After removal | 2026-10-31T05:12:01.967206+00:00 | 182,685,155,328 |

The shared-filesystem increase was **156,983,296 bytes**; it is an observation. Exclusive file-allocation accounting is **156,999,680 bytes**. No further root or batch was pursued.

The check-progress self-check covers this explicitly requested sidecar: prior completion/deduplication, fixed candidate/recovery validation, exact deletion/preservation, and report/receipt delivery are complete. **D1–D7: CLEAR; S1–S6: no scoped defect found; Branch A.** The inspection stopped when the bounded batch verified. Main D31 training, collectors and numerical reviews remain independently owned; this record does not assess their completion. No main task-document update or new campaign is required.

## Additional historical test cleanup at07:20UTC

Independent worker Einstein completed the explicitly requested parallel cleanup. The finite selection reuses the original1,203-file inventory and excludes all576 previously deleted paths. Removed12 distinct files:2 old `d31_frontier_b` wave ledgers,6 `d31_kvz_structural01` traces/ledgers and4 disposable CPU-test CSVs. Logical bytes853,144,617; allocated bytes853,168,128(813.64MiB). Parent verification confirms12 unique absent paths, the exact allocation sum and8 archived source mappings. Preservation checks cover261 protected paths and42 retained files. Active raw inputs, collector3634682, fitter3996963, consumer2504783 and the new gating diagnostic remain untouched.

The8 traces are preserved at `/mnt/codesign-exp/ycfeng/step5_archives/d31_cleanup_20261031_151432_900566/historical_test_traces.tar.gz` (SSH `/mnt/ws-jfs/ycfeng/...`). Compressed bytes52,448,729; SHA256 `c677e33463a020c4e82df90876f30f83ce85677054db62b53edbfdf92aa9cf48`. Remote compressed hash and all8 member sizes/hashes match. Exact restoration members remain in `evidence/d31_cleanup_followup_20261031/historical_tests01/candidate_manifest.json`. Archive extraction was not tested. The transient local upload archive was removed and excluded from the reclaimed total.

Commands use `/usr/bin/python3`3.10.6, `ulimit -v2097152` and `timeout60s` with `/data/ycfeng/tmp/d31_cleanup_20261031_151432_900566/cleanup.py {prepare,pack,upload,verify_archive,delete}` and `finish.py`; exact structured commands and receipts are retained in that tmp directory and selected durable evidence. `inspect_processes.py` used root-readable local process inspection:258 processes,0 denied fields,0 candidate references. This is point-in-time local evidence, not remote inactivity proof. An initial read-only journal-schema assertion was resolved by joining `selection_index` to its existing selection; it caused no mutation. No repository code, GPU operation, repeat cleanup or additional test run occurred. PASS; do not repeat the mutation commands.

## Width64-era parallel cleanup of completed metadata tests

Euclid executed `timeout 60s /usr/bin/python3 -B /data/ycfeng/tmp/d31_cleanup_width64_20261031_01/cleanup.py remove` under `ulimit -Sv 31457280`, Python3.10.6. At10:02:53–10:02:54UTC it removed only eight deterministic CSV fixtures from four completed14/14 metadata tests. Expected: no live references, eight absent paths, preserved test log/source/fixture inputs. Actual:8/8 absent, four retained hashes unchanged,62636032 allocated bytes reclaimed. PASS. No raw native evidence or active model/input was removed; no cloud, platform or Git operation occurred. Main agent independently verifies absence, totals and retained hashes. Receipt and exact commands: `evidence/d31_h20064_width64_20261031/cleanup01/`. Shared filesystem free-space movements are not attributed to this cleanup.
