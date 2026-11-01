# D31.11 Current-Cache Recovery

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Preparation16/16 and primary preflight pass; both cases actually start, each with143 copied seeds and80 observed seed hits, zero refits. |
| 2026-11-01 | Adopt the corrected recovery decision and verify the init-only supervisor; entry, launch and completion remain pending. |

## Decision and preserved origin

Primary accepts `recovery_decision04.md` CONFIRM WITH CHANGES and the independent current-cache audit. All 286 files are readable; each case has 53 valid persisted MoE pairs and 13 valid generic gap pairs, with no malformed, unmatched or incomplete recorded pairs. The 50 retained audit artifacts match index SHA `7b0694ca38c3caa227e65f2efa391f040b4773cc0bf04e8411f9f4b82bb17850`. Original exit124 and incomplete native states remain unchanged.

The production inventory has 18/14 decode groups. The cost report's 692/328 counts are input_id×layer-group examples; its 100h/43h estimate and mandatory source-change recommendation are rejected. Completed-call wall and CSV-containing gaps are not isolated CV/parse measurements. Expected totals of 386/318 calls and 191/163 keys are estimates, not acceptance shortcuts. A prior successful same-cap warm run supports this attempt but does not guarantee completion.

- Origin: `/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01`.
- Recovery: `/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04`.
- Source: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`, clean `604385e0`, with collective-sim `3dac53c5`.

## Execution contract

Each case executes once, copying only its 143 current exact-name/SHA seed files into a fresh cache. Preserve input paths, predictor options, source/hash behavior and four CV workers. Exactly two values in the 181-element argv change: metrics output/cache destinations. Keep 7200 s, 30 GiB per-process address-space limit, single-thread BLAS/OMP and disabled WANDB. Preserve original and new outputs on failure; no automatic observer, third attempt, larger cap or cleanup.

Receipt basenames `launch03.log`, `launch_start03.json` and `external_terminal03.json` are intentionally reused inside the new root. The original files remain untouched.

## Verification

| Check | Expected | Observed |
| --- | --- | --- |
| Current partial cache | 286 readable files, exact current names/SHA, valid pairs | PASS; audit plus primary retained-index verification |
| Supervisor diff | Only ROOT/TMPDIR change | PASS; exact textual replacement, identical embedded Python AST |
| Supervisor syntax | Bash syntax and embedded Python compilation succeed | PASS |
| Entry provenance and prepared inputs | Current terminal/start identities; no legacy origin; options identical; argv diff2; 143 seeds | PASS;16/16 preparation checks plus independent primary source/entry/real-preflight/six-link checks |
| Actual launch | One supervisor per case, exact command and resource records | PASS; two actual processes at13:12:14Z, one-time startup/resource snapshot |
| Actual seed reuse | Copied seeds verified before load, seeded refits0 | PASS at startup:143 copies and80 seed-load calls per case, estimator creations0 |
| Normal completion | Actual exit0, COMPLETE, both roles, zero seeded refits, frozen identities and consistent current calls/cache/pairs | UNVERIFIED |
| Observer / coverage / routing / clean G/E | Separate downstream execution and acceptance | NOT RUN |

Supervisor verification used `timeout 60s /usr/bin/python3 -B` with stdlib AST/hash/subprocess checks in step5-preview: `bash -n start_recovery04.sh`, compile its embedded Python, compare the AST with the used launcher, and require the whole script to equal the original with exactly two root-string substitutions. Result: `launcher_review04.json`, candidate SHA `83eb3dac256d5ffc7606f6af357079d5b82a521eed91c2f7a3bdf849209872e1`. No initializer was invoked.

## Actual execution

Executed from the clean source directory in two independent background calls:

```bash
bash /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04/start_recovery04.sh h200_32
bash /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04/start_recovery04.sh h200_64
```

H32 shell `sh_1973d31a4001tWEVDVZMKyxtu2`, supervisor963466, timeout963478, Python963498, native start2026-11-01T13:12:14.378167Z. H64 shell `sh_1973d31b900109xKYavm6x3z26`, supervisor963475, timeout963501, Python963503, start13:12:14.487698Z. Both are RUNNING with configuration parsed and the accepted entry SHA `f3081930d4848283cd12d2648e0c1dc3fa5059e386c310ceed88eb7eed6af126`. Python is the unchanged `frontier-runtime-py310-d29-20261025` interpreter; full version and actual thread environment/limits are retained in `startup_telemetry04.json`.

Primary `primary_preflight04.json` binds reviewed entry bytes, source/submodule cleanliness, original actual terminals, unchanged options, two command-value changes, six input links/receipt SHA checks and absent output directories before launch. Its only executed entry functions were stdlib preflight functions, without manager import or fit. Initial startup evidence proves each case copied143 SHA-verified files and loaded80 seeds without estimator creation/refit; it does not prove all future loads, normal completion or downstream coverage. Original cache files were not modified. Parent inspected the copied observer's paths: it reads this new root's completed normal state/options/command and keeps the profiling paths from that command; no additional observer edit is needed.
