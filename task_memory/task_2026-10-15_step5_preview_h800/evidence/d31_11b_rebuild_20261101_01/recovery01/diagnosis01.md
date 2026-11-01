# D31.11b postprocess pipe failure

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Preserve original failure, reproduce the actual write seam and confirm the regular-file fix before recovery. |

## Observed evidence

- Original supervisor `3332872`: FAILED, `BrokenPipeError(32, 'Broken pipe')`, `commands=[]`, started `06:51:34Z`, finished `08:01:13Z`. Exact archived receipt SHA256: `ee4d1a836106086b35a7e5b5969099b9886b5ba71bed8623901b8920866711ca`.
- Five original analyses all finished with exit 0. The two main DECODE wall times are 4,677.011115 s and 3,671.778393 s. All observation/prediction rows, fitted partitions and duration/count cache file inventories pass `artifact_preflight01.json`.
- None of the eleven captured original supervisor/analysis PIDs exists; no matching analysis, qualified fit or postprocess is live. No prior DECODE postprocess artifacts exist.
- Original launcher `.out` files are empty; no separate `.err` file is available. Their exact bytes are archived. **No original traceback or historical fd snapshot is available.** The following traceback is explicitly from the cheap reproduction, not the original execution.

## Tight failure loop

Commands, both under the fixed clean worktree:

```bash
timeout 30s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B <recovery01>/pipe_seam_repro01.py red
timeout 30s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B <recovery01>/pipe_seam_repro01.py green
```

The fixture extracts the actual `print('ALL_FIVE_ANALYSES_COMPLETE', flush=True)` statement from the original script using AST and executes it at its original line 71. It does not import or run the workload.

- RED: stdout is a pipe with its reader closed before spawn, stderr is a regular file. 3/3 child runs exit 1 with `BrokenPipeError: [Errno 32] Broken pipe` at the actual line 71. Fixture exit 1 is expected.
- GREEN: only stdout changes to a regular file opened before detached spawn; parent closes its own descriptor before waiting. 3/3 child runs exit 0, retained stdout is exactly `ALL_FIVE_ANALYSES_COMPLETE\n`, stderr is empty.
- Artifacts: `red_result01.json`, `green_result01.json`, `red[1-3].stderr.log`, `green[1-3].stdout.log`, `green[1-3].stderr.log`.

## Ranked hypotheses and results

| Hypothesis | Prediction | Result |
| --- | --- | --- |
| Launcher restart closed the stdout pipe reader | Actual first print fails with closed pipe and passes with preopened regular stdout | CONFIRMED by deterministic 3/3 RED and 3/3 GREEN. |
| Incomplete analysis artifacts | Analysis terminal, row-count, partition or cache checks fail | REJECTED: five complete analyses and all inventories pass. |
| State filesystem or stderr is responsible | A regular-file state/stdout check fails independently of stdout destination | REJECTED: FAILED state is regular and successfully written; fixed regular stderr captures RED while GREEN passes. |

## Root cause and bounded fix

The failure is the first supervisor status write to launcher-owned stdout after waiting for original processes. With `commands=[]`, this is before any postprocess `run()` appends a command. Prior steps use regular files and pidfd/select, not stdout. The server-restart notification plus the exact error and deterministic reproduction establish the pipe-closure cause; the historical reader fd itself cannot be inspected after process exit.

Fix the invocation, not training/data behavior: open retained regular stdout first, pass it as `stdout` and `stderr=STDOUT` to `subprocess.Popen(..., start_new_session=True, stdin=DEVNULL)`. Reuse the existing supervisor and guards, changing only its receipt to `NEW/recovery01/postprocess_execution02.json`, task metadata, and the final evidence copy. No exception suppression, fallback or retry is added. Original script snapshot: `run_postprocess01_original.py`; minimal diff: `run_postprocess01_recovery.diff`.

The existing failed receipt, five analyses, both PREFILL exports/consumers/fits, raw symlinks and restored sources remain protected. Recovery performs only the missing DECODE postprocessing/fits and final read-only acceptance.
