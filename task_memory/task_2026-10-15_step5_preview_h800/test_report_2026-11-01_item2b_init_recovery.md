# D31 Item 2b: original initialization timeout and exact-cache recovery

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Accept independently reviewed H20032 normal completion; both unchanged automatic observers continue, with no new G/E result. |
| 2026-11-01 | Accept independently reviewed H20064 normal completion; retain the automatic observer and running H20032 recovery. |
| 2026-11-01 | Verify real141/146 seed copies and initial76/80 cache loads after the two accepted recovery starts. |
| 2026-11-01 | Close the sole P2 launch-evidence defect with nine affected direct checks; preserve the original review and sources. |
| 2026-11-01 | Preserve actual exit124 results, completed exact cache inventories and failed original consumer; prepare conditional recovery. |

Both original exact-config initializers timed out before COMPLETE. Their completed cache files are retained. Both H20064 and H20032 exact-cache recoveries now have actual exit 0 and COMPLETE, independently accepted for normal initialization only. Actual Simulator initialization and complete position coverage remain pending. No new G/E result, routing admission or timing publication follows from this record.

## Original results

Original root: `/data/ycfeng/tmp/d31_input_integration_20261031_01/`. Candidate source is clean `cabcff41ad79be34adff4e971288e26a717f5b36`. Runtime is `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python` (Python3.10.6/GCC11.3.0), timeout7200s,30GiB virtual-memory cap and four training workers with single-thread BLAS/OMP.

| Case | Original PID/tool session | Actual exit | Completed fit/load calls | Complete pickle files | Pickle bytes | Normal COMPLETE |
| --- | --- | --- | --- | --- | --- | --- |
| h200_32 | 3691163/35284 | 124 | 256 | 141 | 93858701 | false |
| h200_64 | 3691192/29428 | 124 | 271 | 146 | 94772399 | false |

Expected original result was actual exit0 and COMPLETE. Actual: FAIL, timeout at about2026-10-31T17:51:19Z / November1 01:51:19HKT. Original state files still say RUNNING and are preserved byte for byte. The external receipt supplies the actual TIMED_OUT result. The original consumer119660/tool3324 returned1, both cases ORIGINAL_NOT_COMPLETE, runtime_started=false. No Simulator executed. These results supersede earlier running snapshots.

The original timeout occurred during H20032 DECODE KERNEL_ONLY moe_gating_routing_topk (11 rows) and H20064 moe_gating_routing_topk_kernel_count (121 rows). This identifies unfinished calls, not a new model or data-quality defect. Completed calls are a mix of loads/fits;141/146 complete published pickle files form the seed set. No active/unpublished model is included. `terminal01/receipt01.json` preserves every original cache name/SHA/size, command/options and exact log/state copies.

## Recovery preparation and verification

Scratch root `/data/ycfeng/tmp/d31_init_recovery_20261101_01/`. Conditional design01 is independently ACCEPTED by Kepler. New scripts parse the original command and change only metrics/cache destinations and log level. Input paths, predictor options, trace, source commit and training configuration remain identical. Complete original files are copied to new cache paths under exact names and verified SHA; originals stay intact. The normal manager completes cached keys before estimator creation. New missing keys use normal production fitting. A seeded-refit contradiction invalidates recovery. The unchanged reviewed observer is bound to the recovery root and released only after actual normal exit0+COMPLETE+seeded_keys_refit0, once per case.

New direct checks pass 13/13 with Python 3.10.6, timeout 60s and the same memory/thread limits. They exercise exact seed copies, normal cached-key/missing-key call separation, seeded-refit rejection, production signature/syntax, actual-exit/COMPLETE/refit release conditions, duplicate-launch refusal and retained runtime failure through isolated lightweight fixtures. No real model was fitted and no Simulator was constructed. The first two checker attempts failed because the subprocess mock intercepted Git queries and then omitted STDOUT; scripts/logs are retained, only the checker changed, and the corrected check passed. Implementation review remains pending; no recovery initializer or observer has started at this recorded boundary. The original observer's30/30 checks, accepted reviews and SHA `fe1d436700c8ac1e1d1783ccc8d6581bdee177b835e263d22b038e66bd807ef1` are reused, with no original file edit.

Exact direct-check command, from the clean candidate checkout:

```bash
ulimit -Sv 31457280
env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031 \
  PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B \
  /data/ycfeng/tmp/d31_init_recovery_20261101_01/verify_recovery03.py \
  > /data/ycfeng/tmp/d31_init_recovery_20261101_01/verification03.log 2>&1
```

Expected release and rejection outcomes pass all 13 checks, exit0. Results and all prepared sources/reviews are retained in `evidence/d31_init_recovery_20261101_01/preparation01/`. Check-progress identifies and corrects stale active-PID instructions (S5); actual recovery execution is the next mainline action.

## Implementation review and launch-evidence correction

Independent Kepler implementation review found one P2: the launcher recorded `runtime_started=true` before exclusive log-open and Popen. The fix moves the flag and its timestamp after successful Popen, alongside the actual child PID; pre-spawn RUNTIME_RUNNING remains for the unchanged observer bootstrap. The initializer and observer-binding files are unchanged. Original review and pre-fix launcher remain evidence.

Nine affected direct checks pass, including successful launch, incomplete/timeout/refit refusal, duplicate refusal, actual runtime failure, and injected runtime log-open/Popen errors. The two startup faults retain `runtime_started=false`, no start timestamp, no runtime child PID and no runtime exit. These expected injected error tracebacks appear in the PASS log; they are fixture outcomes, not real recovery failures. The checks do not repeat seed fitting, numerical support, the original observer checks or fidelity.

Command is the same as the earlier direct verification, with `verify_recovery04.py` and `verification04.log`; runtime Python 3.10.6, timeout60s,30GiB virtual-memory cap and single-thread BLAS/OMP. Exit0,9/9PASS. Packet: `evidence/d31_init_recovery_20261101_01/accepted01/`. The primary verified the exact prescribed remediation; Kepler’s bounded follow-up closes the sole finding, final verdict ACCEPTED, without a second full review. Actual initializer/cache/Simulator results remain pending. Final launcher SHA is `ec7d3a1b5efcea03f64ee7d5525425d5edfc7fab2734a1be84d108b4d84c8dcd`; launch_commands02.json binds that exact source. Check-progress now finds no new drift or document defect and requires actual recovery execution next.

## Retention and cleanup

Retained packet `evidence/d31_init_recovery_20261101_01/terminal01/`; `retention_receipt01.json` verifies every selected copied file. Original completed pickles remain at their original paths and are not duplicated into Git. The authorized parallel cleanup04 scanned only the two exited original joblib directories once: both empty,0deletions,0allocatedbytesfreed,0uploads. Original caches/logs/state/options/inputs, recovery and observer are protected.

## Real recovery launch and seed reuse

Both accepted case launchers start once at2026-10-31T18:11:32Z / November1 02:11:32HKT. H20032 tool58151/launcher1614718/initializer1614771; H20064 tool63789/launcher1614717/initializer1614770. Exact command per case, from clean candidate:

```bash
ulimit -Sv 31457280
env PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031 \
  PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp FRONTIER_TMP_ROOT=/data/ycfeng/tmp \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1 \
  timeout 15000s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B \
  /data/ycfeng/tmp/d31_init_recovery_20261101_01/launch_recovery01.py <case> \
  > /data/ycfeng/tmp/d31_init_recovery_20261101_01/<case>_launcher01.log 2>&1
```

The two7200s child stages use the same interpreter and inherited limits. Actual initializers verify141/146 seed files with exact original names/SHA/sizes. Command comparison finds only two changed output/cache destinations; options/inputs/trace remain identical. Actual `/proc` memory limit is32212254720bytes and all four thread variables are1. The first76/80 observed completed calls are seed loads, with zero estimator creation/refit. PASS for this observed prefix and launch evidence; full normal exit/COMPLETE and actual Simulator remain pending. Selected evidence, source paths and exact inspection time are in `launched01/launch_snapshot01.json`; live states own subsequent outcomes. No additional consumer/observer is launched manually.

## H20064 actual normal completion and independent result review

H20064 normal completes at 2026-10-31T19:25:40.840752Z / November 1, 2026, 03:25:40 HKT, with actual exit 0 recorded by the sole launcher. Expected result is exit 0, COMPLETE, registered prefill/decode roles and no seeded refit. Actual result: PASS NORMAL INITIALIZATION ONLY.

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Normal terminal result | Actual exit 0 and COMPLETE | Exit 0; normal_initialization_complete true | PASS |
| Exact seed reuse | Original completed keys loaded without estimator creation | 301 seed loads; 146 original names; zero seeded refit | PASS |
| Missing keys | Normal production fit only for unseeded keys | 17 fits, 17 new names; 163 total final files | PASS |
| Configuration binding | Only metrics/cache destinations change | Two argv differences; options and inputs unchanged | PASS |
| Observer release | Sole launcher starts unchanged observer after real success | Launcher 1614717 starts observer 2852301 via timeout 2852300 | PASS |
| Independent result review | Evidence consistent within its claimed scope | James: ACCEPTED, no actionable findings | PASS |
| Actual Simulator / position coverage | Complete initialization and full demand evidence | Still initializing at the recorded snapshot; no forward calls | PENDING |
| H20032 normal result | Actual exit 0 and COMPLETE | Still RUNNING at the recorded snapshot | PENDING |

Evidence capture uses the existing `capture_normal_result01.py h200_64`, from the main worktree, runtime Python 3.10.6, `ulimit -Sv 31457280` and `timeout 60s`. Capture exits 0; it reads the complete normal records and copies selected evidence without fitting or simulating. Exact command:

```bash
ulimit -Sv 31457280
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B   /data/ycfeng/tmp/d31_init_recovery_20261101_01/capture_normal_result01.py h200_64
```

Do not repeat this capture: its retained destination already exists. Packet is `evidence/d31_init_recovery_20261101_01/normal_complete01/h200_64/`. Independent reviewer James inspects the complete retained packet, original terminal/accepted launch bindings and unchanged observer identity, using bounded standard-library reads. No model/cache rehash scan, initialization, Simulator, tests or implementation review is repeated. Review is `normal_consumed01/review_normal_complete01.md` under the same evidence root.

At 2026-10-31T19:45:12.903772Z / November 1, 03:45:12 HKT, H20064 observer records 138 complete cache loads (saved state 120), zero forward/operator/position calls, no rejection and no recording failure. The observer saves state every 20 loads; the difference is expected. H20032 records 337 completed calls, 306 seed loads and 31 missing-key fits, zero seeded refit, with its 32nd estimator creation in progress. Its launcher has no normal exit or observer start. Snapshot: `normal_consumed01/live_snapshot01.json`. Neither prefix establishes full Simulator coverage.

The consumed cleanup05 receipt reports no obsolete recovery fixture payload at least 64 MiB: 0 deletions, 0 allocated bytes freed, 0 uploads. It is retained without rescanning earlier sparse logs or empty joblib directories.

## H20032 actual normal completion and independent result review

H20032 normal completes at 2026-10-31T20:04:31.778099Z / November 1, 2026, 04:04:31 HKT. Sole launcher 1614718 records actual exit 0, then starts observer 3609458 through timeout 3609447 at 20:04:32.489136Z. Expected exit 0, COMPLETE, prefill/decode registration and zero seeded refit all pass. James independently accepts NORMAL INITIALIZATION ONLY with no actionable finding.

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Normal terminal result | Actual exit 0 and COMPLETE | Exit 0; normal_initialization_complete true | PASS |
| Exact seed reuse | Original keys loaded without estimator creation | 336 loads over all 141 original names; seeded refit 0 | PASS |
| Missing-cache keys | Normal production fit only for unseeded keys | 46 fits and 46 new names; 187 final files | PASS |
| Complete calls | State and retained JSONL agree | 382 = 336 + 46; PREFILL CE32/KO44, DECODE KO306 | PASS |
| Configuration binding | Only metrics/cache destinations change | Two of 181 argv entries differ; options/inputs/trace unchanged | PASS |
| Observer release | Unchanged observer starts after real success | Normal terminal 20:04:32.487502Z precedes Popen 20:04:32.489136Z | PASS |
| Independent result review | No evidence contradiction within scope | James ACCEPTED, no actionable findings | PASS |
| Actual Simulator / position coverage | Complete initialization and full demand evidence | Both observers still initializing at 04:11:29 HKT | PENDING |

Exact evidence-only capture from the main worktree:

```bash
ulimit -Sv 31457280
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B \
  /data/ycfeng/tmp/d31_init_recovery_20261101_01/capture_normal_result01.py h200_32
```

Runtime Python is 3.10.6/GCC11.3.0. Actual exit 0; packet is evidence/d31_init_recovery_20261101_01/normal_complete01/h200_32/. Neither completed case capture is repeated. The review, retention receipt and live snapshot are in normal_consumed_h20032_01/ under the same evidence root. At 2026-10-31T20:11:29.613798Z / November 1, 04:11:29 HKT, H20032/H20064 have 94/240 complete actual cache-load records, saved checkpoints 80/240, and zero forward/operator/position calls, first rejections or recording failures. The reviewer inspected the earlier immutable H20032 captured prefix with 60 saved cache loads; the later snapshot supplies progress, not runtime acceptance.

The 46 unseeded H20032 cache fits do not close the retained 19 H20032 / 10 H20064 profiling query gaps. Original timeout/consumer failures, whole-frame CV exclusions, full physical timing scope and other admission limits remain unchanged. Review used bounded standard-library reads and small-artifact SHA checks; no model/Simulator, fitting, tests, implementation rereview or cache-content rehash was performed. Existing 77/77 fidelity and 519/519 cache-name equality remain complete and were not repeated.

Parallel cleanup06 is COMPLETE with zero obsolete new test files at least 64 MiB, zero deletions, allocated bytes freed or uploads. It inspected only metadata after the cleanup05 timestamp and protected active case files/cache/inputs. No old sparse logs or verification fixtures were rescanned. Exact receipt and scope limits are retained in normal_consumed_h20032_01/cleanup06_receipt01.json. No GPU or cloud operation occurred.

## Limits and next action

Recover exact-cache initialization -> actual unchanged Simulator observation -> supported input gaps and complete position coverage -> routing review -> cleanG/E. All19/10 balanced missing keys, whole-frame CV exclusions, full physical timing scope, PREFILL/source96/L2 and BF16live11 limits remain. An initialization failure establishes no forward/pricing coverage; a strict runtime prefix does not enumerate later queries. D31.10 excludes whole-step timing tables from prediction. No frontier code change, repeated standalone fit/support/fidelity, GPU operation or external publication occurred. G remainsw01_q2 8/14 at10%; E14/14,max5.36%,exploratory;queue2accepted,cadenceoff,collectiveBunchanged.
