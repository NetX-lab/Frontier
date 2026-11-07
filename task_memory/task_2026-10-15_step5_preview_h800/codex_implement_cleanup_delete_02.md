# Task: Delete 13 approved pytest temporary directories — correction of the child-type condition (phase 2, second assignment)

## Goal

The first phase-2 assignment, `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/codex_implement_cleanup_delete.md` (request `7598ca61`), asked you to delete the contents of 13 approved pytest `--basetemp` directories. Read it for the path list, phase-1 sizes and context. The request skipped every path correctly. Its condition "every direct child is a directory whose name starts with `test_`" was too strict: each root also holds pytest's own `test_*current` symbolic links, 601 in total, each pointing to the newest numbered test directory of the same test. Its receipt shows that every link destination is a real direct `test_` directory inside the same root (`/data/ycfeng/tmp/codex-implement/7598ca61-d422-45ea-b546-2fbaf1711b47/cleanup_phase2_receipt.json`).

The lead corrects the condition. A direct child qualifies when it is either

- a real directory whose name starts with `test_`, or
- a symbolic link whose name starts with `test_` and ends with `current`, and whose target resolves to a real directory that is itself a direct child of the same root.

Every other check of the first assignment stays unchanged. Then delete the contents of each root that passes.

### Acceptance

1. **Check before deleting.** For each of the 13 paths, immediately before deletion, apply the first assignment's checks with the corrected child condition: real directory, owner uid 10250, every direct child qualifies, apparent size within 1% of the phase-1 value. A path that fails any check is skipped and reported with the evidence; continue with the others.
2. **Delete without following links.** Remove everything inside each qualifying root. Unlink symbolic links at any depth; never follow a link out of the root. Leave each root directory itself in place, empty. The lead removes the empty entries afterwards.
3. **Check after deleting.** Each deleted root exists and is empty. Its parent holds the same other entries as before, with unchanged metadata, including the sibling logs.
4. **Receipt.** Per path: the checks and their values, the number of files, directories and links removed, the apparent bytes removed, the parent listing before and after, and any error. Give the commands. You may reuse and narrowly update your script `/data/ycfeng/tmp/codex-implement/7598ca61-d422-45ea-b546-2fbaf1711b47/cleanup_phase2.py`; copy it into your own scratch first.
5. **Nothing else.** Delete, move or modify nothing outside these 13 roots. No Git operations, no edits to task records, no GPU, cloud or remote operations.

## Scope and context

- **Working directory:** `/data/ycfeng/tmp`.
- **Writable:** only the 13 roots listed in the first assignment, and your private `/tmp` for scratch.
- **Readable:** the first assignment, its receipt and script under `/data/ycfeng/tmp/codex-implement/7598ca61-d422-45ea-b546-2fbaf1711b47/`.
- **Environment:** `/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python` with `PYTHONDONTWRITEBYTECODE=1`.

## Expected return

- Report language: English.
- Return the per-path receipt, the total apparent bytes removed, the paths skipped with the reason, and the checks with expected and actual results.
