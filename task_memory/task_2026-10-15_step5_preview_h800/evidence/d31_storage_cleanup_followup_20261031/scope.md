# D31 storage cleanup follow-up scope

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Record the explicit bounded parallel cleanup request and exact acceptance path. |
| 2026-10-31 | Add live diagnostic stage02, its supervisor/child, failed-stage01 preservation and the L2 trainer cache. |

## Request and boundaries

The user explicitly requests timely parallel removal of obsolete invalid large test files introduced by the current D31 task, in the shared step5-preview workspace. Requirements lines 108–128 authorize removal of unused task files and personal-cloud archival of needed files. Protect launchers 1352257 and 1468449, both original decode stages, every active input/native cache/stage, d31_source_event_probe_20261031_01 and d31_prefill_source_followup_20261031_01. Do not repeat the completed 288-ledger cleanup. Do not edit core code or main task records, commit, control jobs, remove worktrees or touch unrelated files.

## Plan and acceptance

Evidence and protection inspection -> {fixed local file SHA256 comparison, personal archive verification} -> exact restoration index -> immediate process/state recheck -> exact removal -> retained-file/protection validation -> separate English report.

The local comparison and remote archive check are independent and may run in parallel. Every deletion must be a previously recorded regular, singly linked, non-symlink JSONL file of at least 1 MiB under d31_fidelity_dde/cases/.../metrics, including the baseline and candidate prefixes. The existing 2026-10-26 H200 profile-plan report records that both sides completed with 77/77 identical results. Preserve all logs, metrics summaries, cache files and directories. Limit this follow-up to this one completed fidelity root; leave all other candidate roots untouched. If matching, archive integrity, active-reference visibility or state checks fail, do not delete affected files.

Archive hash/member verification and an exact original-path-to-archive-member restoration index precede removal. Record logical and allocated bytes per file, deletion receipts, protected paths and validation. Use each scan with timeout 60s and a 30 GiB memory limit. Stop after acceptance; no simulator tests or broad disk traversal are needed.

## Follow-up protection instruction

The user additionally protects /data/ycfeng/tmp/d31_source_event_probe_20261031_02, diagnostic job exp-1031-124021-199056 and supervisor/child PIDs 1965600/1965603. Preserve all current/failed-stage01 evidence. The original direct-profiling root and L2 trainer cache remain in use. The exact L2 cache root is /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01, as recorded by test_report_2026-10-31_item2b_l2_trainer_consumption.md. This instruction changes only the protection list; the 96-file d31_fidelity_dde allowlist remains fixed.
