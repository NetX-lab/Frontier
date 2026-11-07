# Task: Delete 13 approved pytest temporary directories of the Step-5 calibration task (phase 2 of the cleanup)

## Goal

YC asked to clean up, through codex-implement, the large artifacts of this task that are no longer valid, and earlier approved deleting invalid or stale task artifacts, provided each deletion is recorded. Phase 1 (request `0efb35a5`) produced the manifest `/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/manifest.md`. The lead reviewed it and approved exactly the 13 paths below. Each is a pytest `--basetemp` directory of synthetic CPU tests (children named `test_*0`, `test_*1`, …) from a failed or superseded run, or from a completed run whose result is in a committed report. No retained record reads any file inside them.

Delete the contents of these 13 directories and nothing else:

| Path | Apparent bytes in phase 1 |
| --- | ---: |
| `/data/ycfeng/tmp/d31_13_review2/pytest` | 155,688,427 |
| `/data/ycfeng/tmp/d31_causea_clean_20261101_01/pytest01` | 772,522,795 |
| `/data/ycfeng/tmp/d31_causea_clean_20261101_02/pytest01` | 802,890,987 |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/pytest_affected02` | 419,673,928 |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/pytest_affected03` | 419,673,928 |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/pytest_training04` | 217,379,131 |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/pytest_training05` | 238,323,222 |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/pytest_final07` | 582,679,097 |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/review01_p2/pytest_p2_02` | 109,091,428 |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/review01_p2/pytest_p2_03` | 109,095,748 |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/review01_p2/pytest_affected04` | 691,877,920 |
| `/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest01` | 320,424,506 |
| `/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest03` | 321,964,856 |

Total: 5,161,285,973 apparent bytes.

### Acceptance

1. **Check before deleting.** For each path, confirm immediately before deletion that it is a real directory (not a symlink), that its owner is uid 10250, that every direct child is a directory whose name starts with `test_`, and that its apparent size is within 1% of the phase-1 value. If any check fails for a path, do not delete that path; report it with the evidence and continue with the others.
2. **Delete.** Remove everything inside each path that passed the checks. Your write permission covers exactly these 13 directories, which are mount points in your sandbox, so the directory entries themselves cannot be removed; leave each one empty. The lead removes the empty entries afterwards.
3. **Check after deleting.** Each deleted path exists and is empty. Its parent directory still contains the same other entries as before (list them before and after), including sibling logs such as `pytest01.log`, `pytest03.log` and `unit_affected.log`.
4. **Receipt.** Report, per path: the pre-deletion checks with their values, the number of files and directories removed, the apparent bytes removed, the parent listing before and after, and any error. Give the commands you ran.
5. **Nothing else.** Delete, move or modify nothing outside these 13 directories. No Git operations, no edits to task records, no GPU, cloud or remote operations.

## Approach

- Use a short script so the checks and the deletion run in one pass per path, and a path that fails a check is skipped.
- Use `du --apparent-size --block-size=1` with a `timeout` for sizes.

## Scope and context

- **Working directory:** `/data/ycfeng/tmp`.
- **Writable:** only the 13 directories above, and your private `/tmp` for scratch and the receipt draft.
- **Environment:** `/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python` with `PYTHONDONTWRITEBYTECODE=1`, or standard shell tools.

## Expected return

- Report language: English.
- Return the per-path receipt from acceptance item 4, the total apparent bytes removed, the paths skipped with the reason, and the checks run with expected and actual results.
