# Cold Normal Initialization: Launch Verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Record read-only resume verification and completed terminal/observer readiness; actual normal completion remains unverified. |
| 2026-11-01 | Record accepted execution decision and actual parallel launches; normal completion remains in progress. |

Task: `D31.11-runtime-init-decision03`, primary execution.

## Configuration and command

- Workdir/source: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`, clean `604385e0447c5d8bbe177ca941439f8b5b8b9a93`; initialized clean collective-sim `3dac53c544e546574cb6e8078cd14053d0916113`.
- Training interpreter: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python 3.10.6. The supervisor uses system `/usr/bin/python3` for standard-library process and file operations only.
- Frozen input/options root: `/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01`. Both options and all commands passed primary SHA checks. The frozen preparation manifest is not edited to change its historical false-state fields.
- Per case: `timeout 7200s`; existing `num_training_job_threads=4`; single-thread OMP/OpenBLAS/MKL/NumExpr; inherited 30 GiB soft address-space limit. WANDB is disabled. Zero external cache seeds; normal misses are allowed to fit.
- Entry script: `start_normal_init03.sh` in this directory. It retains the existing Popen/wait and exclusive regular-log protocol, without the old observer autochain. A detached session preserves actual terminal evidence if the OpenCode waiter is lost. No retry loop or model/hash change is added.

The following commands were each executed once in independent background tool calls:

```bash
bash /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_execution03/start_normal_init03.sh h200_32
bash /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_execution03/start_normal_init03.sh h200_64
```

Shell IDs: H32 `sh_196ace9e5001dWFbOyvOz4XTTT`; H64 `sh_196aceb980014SwJgPGOWeV9qS`. Completion notifications, not polling, determine the next inspection.

## Expected and observed launch results

| Check | Expected | Observed | Status |
| --- | --- | --- | --- |
| Shell/embedded Python | Valid syntax before launch | Bash `-n` and `ast.parse` pass | PASS |
| H32 actual process | Once-only initializer, parsed configuration, no observer | Supervisor 2683641; timeout 2683646; Python 2683648; RUNNING, parsed, 0 seeds | PASS |
| H64 actual process | Independent once-only initializer, parsed configuration | Supervisor 2683752; timeout 2683756; Python 2683758; RUNNING, parsed, 0 seeds | PASS |
| Actual fitting | Normal configuration misses, not just queued wrapper | Each had 4 estimator creations and 3 completed calls at the one-time startup snapshot | PASS |
| Lifecycle/resource evidence | Real PID/start identity/process tree/cgroup/limit | 9 processes per case; inherited limit recorded; shared memory cap 128 GiB | PASS |
| Normal completion | Actual exit 0 and native COMPLETE, registered roles, valid cache/pairs | Not available; both runs in progress | IN PROGRESS |
| Observer/full coverage/routing/G-E | Separate later acceptance | Not started | NOT VERIFIED |

Native starts: H32 `2026-11-01T10:34:38.441577Z`; H64 `2026-11-01T10:34:38.809318Z`.

Startup evidence: `startup_telemetry03.json`. Its one-time process-tree snapshot is a launch/resource verification, not completion polling. It does not reserve 128 GiB or bound aggregate child RSS; RLIMIT_AS is per process. Root cumulative memory fail counts are not attributed to this run.

## Terminal acceptance and limits

Actual external exit receipts: `<frozen root>/<case>/external_terminal03.json`. Native output: `<frozen root>/<case>/normal_init02/state01.json`, cache, joblib and `fit_calls.jsonl`; exclusive logs `normal_init02.log` and `launch03.log`.

Require actual exit 0 plus native COMPLETE/normal_initialization_complete, registered prefill/decode, unchanged command/options/entry SHA, 0 selected seeds, consistent fit/load records and duration/count markers before accepting normal initialization. Seed-refit zero is vacuous with seed=0. Historical 187/163 models and 382/318 calls are not hard targets for this generation.

On timeout, signal or failure, preserve partial cache/state/log/exception/temp artifacts and actual process identity/exit; confirm the case tree exited before any future recovery decision. A stale RUNNING state is not success. No automatic retry, cap increase, observer, cleanup or price publication is authorized by this launch. Existing A/B numerical admission is not revoked by an initializer timeout.

## Continuation and acceptance preparation

The user-requested resume check read both existing `normal_init02/state01.json` files and ran:

```bash
ps -p 2683641,2683646,2683648,2683752,2683756,2683758 -o pid,ppid,lstart,etime,stat,pcpu,rss,args
```

At about 11:23Z the original process trees were live, with approximately 49 minutes elapsed. H32/H64 state reported 119/118 completed fit/load calls and 85/83 estimator creations. PASS for continuity of the original once-only executions; not a completion verdict or estimate. No active pickle was read and no process or notification was restarted.

Read-only terminal acceptance preparation is complete in `acceptance_readiness04.md`. Existing scripts' old source/root, seed assumptions, expected command differences and observer autochain cannot be reused unchanged. New-generation reuse accounting comes from per-call model hashes and estimator-creation fields. The shared trainer checks MoE duration/count exact-key parity after both new fits and warm loads; retained current-cache markers are checked only after terminal evidence, without refitting.

Analyzer's `observer_decision04.md` is CONFIRM and adopted by primary for the unchanged post-completion step. Each accepted case may then run one strict observer under the existing environment. Coverage joins must use source frames and the semantic query set rather than a query's first forward-group ID; local lane live rows differ from the global source live total. All 29 historical keys retain explicit reached-success / not-reached / reached-reject dispositions. No observer, full coverage, routing or G/E result is claimed by these source/artifact inspections. No implementation change needs new tests in this preparation slice.
