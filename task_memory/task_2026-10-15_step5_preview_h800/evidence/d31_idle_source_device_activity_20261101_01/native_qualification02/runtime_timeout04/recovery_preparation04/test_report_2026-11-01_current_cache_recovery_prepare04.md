# Current-cache recovery preparation04 test report

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Record16 passing preparation checks, exact commands and explicit execution limits. |

Task ID: `D31.11-current-cache-recovery-prepare04`.

## Outcome

**PASS:16 checks,0 failures. Preparation only.** No initializer, manager, fit, observer, Simulator, GPU or network operation occurred. No pickle was read/copied and no original file was changed. Both new `normal_init02` directories remain absent.

## Exact commands and environment

Preparation, working directory `/data/ycfeng/Frontier/.worktrees/step5-preview`:

```bash
timeout 60s /usr/bin/python3 -B /data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04/prepare_recovery04.py > /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04/recovery_preparation04/preparation04.log 2>&1
```

Verification, working directory `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`:

```bash
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04/verify_recovery04.py > /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04/recovery_preparation04/verification04.log 2>&1
```

Both commands exited0. Both Python executables report `3.10.6 (main, Nov 14 2022, 16:10:14) [GCC 11.3.0]`. No conda activation was needed; verification uses the existing explicit runtime environment. Verification executes only the unchanged stdlib imports/constants and actual preflight functions extracted by AST; it never imports the entry's Frontier manager. An audit hook rejects Frontier/pandas/sklearn imports, any pickle open and any original-root write.

## Checks

| Criterion / expectation | Actual | Verdict |
| --- | --- | --- |
| Compile all4 prepared Python files without import/execution | All4 compile | PASS |
| Actual current clean source/submodule | Exact604/3dac; both status outputs empty | PASS |
| Planned supervisor/environment unchanged | Current init-only supervisor SHA matches; root substitution only;7200s/30GiB/4workers/single-thread BLAS/OMP/WANDB-off | PASS |
| Protected behavior identical | `record_fit`, `record_create`, entire manager try/except/finally and seed-copy loop AST identical to current origin | PASS |
| Frozen argv/options, independently per case |181 elements; differing indexes exactly118/120; both decision04 command SHA match; options byte-identical | PASS |
| Current seed selection and nominal pairs |143 exact names/sizes/SHA per case;53 MoE+13 generic pairs; all endpoints selected; zero retained pair failures | PASS |
| Real current terminal reader, no manager | Actual124/native RUNNING-incomplete;258/268 completed calls; current Python PID/start ticks match startup telemetry | PASS |
| Actual current process/group exits | All18 current identities absent; all4 recorded groups empty, checked by real `/proc` reader | PASS |
| Observer unchanged | Byte-identical SHA `e57b34fdf9974b4015b25620c825e4e044c3b1c1831e23a080d3becde9ba64f5` | PASS |
| New controlled terminal boundary faults | Non124, wrong timeout PID, startup timestamp mismatch, startup ticks mismatch and native COMPLETE substituted as origin all reject | PASS |
| New process identity semantics | Parenthesized/spaced comm parses correctly; same PID+start rejects; different start permits PID reuse; live original group rejects even with reused PID | PASS |
| Preserve original records/cache and leave outputs absent | Pinned originals unchanged; all286 cache name/size/mtime metadata unchanged; no new launch/normal/runtime outputs; audit hook0 forbidden operations | PASS |

These grouped rows summarize16 named checks in `verification04/result04.json`; they are not additional tests. `verification04.log` records16 PASS/0 FAIL. No failed attempt exists to preserve. Controlled rejecting fixtures are retained under `verification04/`; they are not normal COMPLETE evidence.

## Entry diff review

`entry_diff04.patch` is the exact comparison against `R/run_recovery_init01.py`.

| Changed area | Reason and scope |
| --- | --- |
| `ORIGINAL_ROOT` and preflight provenance | Replace erroneous legacy origin/terminal with the current actual external124, startup identities, incomplete native state and accepted audit. Hash-pin current original records, prepared options/commands/seeds and unchanged observer before any output creation. |
| Process reader and exit boundary | Parse `/proc/stat` after the last closing parenthesis; reject any same PID/start or recorded process-group member; allow different-start PID reuse. |
| Prepared argv validation | Assert exact output/cache/log values rather than rewriting argv. This preserves all181 frozen elements at actual launch and changes only the two intended destination values against current actual argv. |
| Original fields in new state | Record current258/268 completed calls, original root/Python PID/start ticks and preflight-pins SHA. No inherited legacy count/PID or frozen false snapshot is relabeled. |

The actual seed copy loop, model hash/source/fit entry, worker setting, manager invocation, hooks and exception/finally logic are unchanged. No optimization, fallback, automatic observer, retry or new launcher was added. The primary must independently accept this diff before launch.

## Exact launch commands — NOT RUN

The existing current `runtime_execution03/start_normal_init03.sh` is init-only, detached, exclusively records original launch/terminal files and returns the actual child exit code. Each command below changes its root strings only and is reserved for the primary after independent acceptance:

```bash
sed 's#/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01#/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04#g' /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_execution03/start_normal_init03.sh | bash -s -- h200_32
```

```bash
sed 's#/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01#/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04#g' /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_execution03/start_normal_init03.sh | bash -s -- h200_64
```

Machine-readable commands/environment/child argv and the pinned supervisor SHA are in scratch `launch_commands04.json` and retained `prepared_snapshot04/launch_commands04.json`. No launcher file was created. Each case may be launched once; no automatic observer or third try.

## Limits

- Seed completeness/measurement identity/pair integrity is the primary-accepted independent audit result. Here only retained metadata and current filesystem stat were checked;286 pickle files and raw CSVs were not reread, and model hashes were not recomputed.
- Controlled process fixtures test the new reader/boundary semantics; they do not reproduce kernel PID reuse timing. Real current process exits were separately checked through actual `/proc`.
- No dictionary-only mock was accepted as normal COMPLETE. The native COMPLETE fixture tests rejection only. The old fit-unit suite was inspected for reuse but not rerun; AST identity settles unchanged behavior for this preparation scope.
- A future launch may still time out. Structural386/318 calls and191/163 unique-key expectations are not hardcoded completion gates. Actual exit0+COMPLETE/registered roles, frozen identities, per-seed reuse/SHA, seeded refit0 and consistent final cache/call/pairs require independent primary acceptance after execution.
- The unchanged observer remains separately prepared and not auto-chained. Actual position coverage, routing admission and clean G/E remain unfinished.
