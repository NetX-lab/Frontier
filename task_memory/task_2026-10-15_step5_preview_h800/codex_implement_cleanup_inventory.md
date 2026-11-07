# Task: Inventory the large scratch artifacts of the Step-5 calibration task and classify which are no longer valid (phase 1 of a cleanup; no deletion)

## Goal

YC asked to clean up promptly, through codex-implement, the large artifact files this task produced, where they are no longer valid ("通过codex implement及时清理当前task产生的大产物文件（if它们已经无效）"). Earlier, YC approved deleting invalid or stale task artifacts, provided each deletion is listed in `progress.md` and worktrees and branches are listed before any removal.

The cleanup has two phases.

- **Phase 1 (this assignment):** produce a reviewed deletion manifest. Delete nothing.
- **Phase 2:** the lead reviews the manifest and then assigns the deletion of the approved entries with matching write permissions.

### Acceptance

1. **Inventory.** Cover every top-level entry under `/data/ycfeng/tmp` that is at least 100 MB (apparent size) and was produced by this task, `task_memory/task_2026-10-15_step5_preview_h800/` (D29–D31, H800 and H200 calibration of Step-5). Also cover large subdirectories where only part of an entry is invalid, and large untracked or ignored outputs inside this task's worktrees under `/data/ycfeng/Frontier/.worktrees/`. Give each item its path, size, producing step or run, and the evidence of ownership (task-record references, run IDs, timestamps).
2. **Classification.** Each item gets exactly one class:
   - **delete:** invalid. It is superseded by a later run of the same purpose; or it comes from a failed or aborted run whose failure is recorded in small retained files; or it is a duplicate or stale copy; or it is an intermediate whose results are retained in committed task evidence and that no retained report's reproduction path, current step or pending step reads.
   - **keep:** still valid or still needed.
   - **ask YC:** the evidence is mixed.

   Each decision cites file:line evidence from the task records or scripts. If only part of an item is deletable, list the exact sub-paths.
3. **Never classify as delete:**
   - native traces, native or vLLM ground-truth runs, collective benchmark raw data, profiling tables (for example `step5_d31_profiles_*`, `step5_d31_comm_*`), or anything downloaded from GPU or cloud jobs. Re-collecting these costs GPU time.
   - anything referenced as an input, frozen source or evidence by a retained test report, `progress.md`, `plan.md`, `requirements.md`, or the running or most recent assignments: `codex_implement_transport_estimator.md` (step 9, request `bdb1247b`) and `codex_implement_post_option4_budget.md`. This includes `/data/ycfeng/tmp/d29_published_sources01/`, `/data/ycfeng/tmp/d31_item5_20261029/`, `/data/ycfeng/tmp/d31_13_dispatch/`, `/data/ycfeng/tmp/d31_13_p1_20261102/` and the native E trace stage under `step5_d31_devtl_20261026`, unless a narrower sub-path is shown to be unreferenced and invalid.
   - artifacts of other tasks, for example `task_memory/task_2026-10-22_step5_position_routing/` (names such as `d29-position-*` and `d29-parent-position-*` are likely its own; check). Service directories such as `codex-implement`, `codex-review`, `ds4_runs` and `ds4_host` are not task artifacts.
   - the frozen worktrees `step5-d31-13-payload`, `step5-d31-13-option4` and `step5-d31-11a-verify`, and the current worktree. List any other worktrees and branches this task created, with their state. Their removal is a separate decision for YC.
4. **Manifest.** Write the manifest:
   - a short summary: total size per class and largest items;
   - an exact list of delete paths, ready for phase 2;
   - the ask-YC items, each with the decision needed.

   Also check earlier cleanup records in `progress.md` (entries "deleted on 2026-11-03 under YC's cleanup approval" and similar) so that already deleted items are not listed and the same criteria are used.
5. **Read only.** Nothing is deleted, moved or modified outside the new manifest files.

## Approach

- Find ownership and validity from the task records (`requirements.md`, `plan.md`, `progress.md`, test reports, `evidence/*` scripts and their recorded commands). Use run IDs and output roots, and directory timestamps and contents.
- Size scans: use `du --apparent-size` with a `timeout`; do not read large binary files.
- Prefer a reproducible script that scans for references (path strings in the task records and evidence scripts) and writes the inventory JSON. Then a short human-readable manifest that explains each decision.

## Scope and context

- Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`, branch `feat/step5-preview`.
- **T** = `task_memory/task_2026-10-15_step5_preview_h800/`.
- **Writable:**
  - new directory `T/evidence/cleanup_2026-11-07/`, for the inventory script, `inventory.json` and `manifest.md`;
  - scratch in your private `/tmp`.
- **Preserve:**
  - Do not edit existing task records, reports or evidence.
  - Do not touch the step-9 outputs being written by request `bdb1247b` (`T/evidence/d31_13_transport_estimator/`, `T/test_report_2026-11-07_transport_estimator.md`) or `task_memory/task_2026-10-22_step5_position_routing/*`, `.pi/`, `.cortexkit/` or `tests/integration/step5_pd/attention_census.py`.
- **Environment:** `/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python`, with `PYTHONDONTWRITEBYTECODE=1`.

## Expected return

- Report language: English.
- Return:
  - the manifest path;
  - totals per class;
  - the exact delete list with sizes and one-line reasons;
  - the ask-YC items;
  - the list of worktrees and branches;
  - the checks run, including a check that no file outside the new manifest directory changed.
