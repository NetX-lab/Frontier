# D31 current execution handoff — November 2, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-02 | ge08 consumed: E PASS 14/14, G FAIL 2/14 (TTFT −12.2%, TPOT −11.5%); native G PREFILL slows while the previous request's KV transfer runs; next steps wait for YC. |
| 2026-11-02 | H200_32 attempt 06 failed at the same PIECEWISE check, audit FAIL. D31.12: the routing switch changes TPOT by under 1.5%, so C3 (balanced G/E only); ge07 failed on its profile; ge08 balanced G/E running. |
| 2026-11-01 | H200_64 attempt 06 FAILED at its first PIECEWISE decode group (FULL-only check in the frozen source); audit FAIL; profile done; decision C1/C2/C3 is with YC; H200_32 still constructing. |
| 2026-11-01 | Attempt 06 launched by YC from a host terminal at 17:38:10Z; both observers running; profile running in the sandbox. |
| 2026-11-01 | YC adopted option A plus B step 1; attempt-06 observer, start script, host launcher and audit option are checked; launch waits for a host terminal. |
| 2026-11-01 | H200_32 observer ended exit 124 before Simulator construction finished; audit FAIL; decision on a complete position-priced run is with the user. |
| 2026-11-01 | H200_64 observer ended exit 124 with a 5-group prefix; terminal audit FAIL with no claim; full position-priced run estimated at about 27 h; H200_32 observer still running. |
| 2026-11-01 | H200_32 normal accepted and its observer started once; coverage audit tool accepted; both observers running. |
| 2026-11-01 | H200_64 normal accepted and its observer started once; H200_32 still running; coverage audit delegated. |
| 2026-11-01 | Both current-cache recoveries actually start once; retain PID/start records, 143 seeds and 80 observed seed hits per case, with no observer autochain. |
| 2026-11-01 | Accept the partial caches and analyzer's same-cap recovery decision; prepare the new current-provenance entry without launching. |
| 2026-11-01 | Both cold initializers time out with exit124; consume actual terminal evidence and investigate preserved-cache recovery, with no automatic restart. |
| 2026-11-01 | Replace obsolete diagnostic/decision instructions with accepted D31.11 candidates and the two running cold initializers; preserve downstream coverage and G/E gates. |
| 2026-11-01 | Consume the corrected H20064 runtime: it stops at the predicted idle-lane source key; release the same-pass diagnostic and record causes for all 29 missing keys. |
| 2026-11-01 | Accept reviewed H20032 input replacement design; defer unsupported capture and retain the original corrected H20064 runtime. |
| 2026-11-01 | Close scheduler fidelity and reviews; replace completed prerequisites with corrected runtime and paired-source continuation. |
| 2026-11-01 | Record actual H20064 runtime exit1, retain the original H20032 run, and own the DP4 scheduler geometry correction. |
| 2026-11-01 | Consume the conditional masked-source same-pass design review; exact static selection verified, actual runtime release remains pending. |
| 2026-11-01 | Accept independently reviewed H20032 normal completion; both unchanged automatic observers continue, with no new G/E result. |
| 2026-11-01 | Accept independently reviewed H20064 normal completion; retain the automatic observer and running H20032 recovery. |
| 2026-11-01 | Consume both normal initializer timeouts and failed consumer; continue exact-cache recovery from preserved complete pickle files. |

## Current state

**D31.11 numerical admission is complete.** YC selected idle PREFILL source pricing by device activity (kernels plus copies), and R2 admission (CV ≤5%, or one kernel, median <10 µs and exact std ≤1 µs). Both implementations and numerical decisions were confirmed with analyzer. Source `604385e0` passes 345 tests with 36 skips, clean 77/77 fidelity and 519/519 cache-name equality; its 21 accepted blobs are integrated as `083f1ac1`. No further diagnostic, source review or native profiling is pending for these two corrections.

The two complete PREFILL packages succeeded: 324 cells, 6480 paired samples and retained raw traces passed integrity checks. All 10 former A keys and 19 B keys have candidate support. A heldouts: H32 84/84 qualified, maximum error 6.70393%; H64 168/168 supported, 167/168 qualified, maximum qualified error 4.56989%. Keep the H64 active topk rejection and unsupported physical/live `(1,1)` queries. B: 712 new training and 69 heldout rows satisfy exact R2; 2058/2058 selected heldouts are supported, maximum error 9.090909%, with 126 valid duration/count pairs. Candidate support does not establish the actual runtime schedule's coverage.

**Update 15:08Z:** both normal initializers are accepted (`runtime_timeout04/normal_acceptance05/`): H200_64 wall 4631.2 s, H200_32 wall 6856.4 s. Each observer started once, H200_64 at 14:35:33Z and H200_32 at 15:07:06Z; do not restart either. Check `<case>/observer_terminal05.json`. The terminal coverage audit is accepted as `tests/integration/step5_pd/position_coverage_audit.py` (commit `6021bb0f`); run it per case from the frozen source after each observer ends, with the command in the task report. The session now runs in Claude Code, inside an isolated process namespace where host PIDs are invisible; GPU jobs go through `ds4-exec`, and Codex work through `codex-implement`.

**Update 16:50Z:** the H200_64 observer ended with exit 124 at 16:35:33Z. Simulator construction alone took about 6446 s, so only 5 forward groups (8480 position calls, 2284 supported queries, 0 rejections) ran before the cap. SIGTERM skipped the observer `finally`, so the input exports are missing; the terminal audit is FAIL with no coverage claim (`normal_acceptance05/coverage_audit/h200_64_terminal/`). Measured rate: about 30 s per H64 forward group; inference: a full run needs on the order of 27 hours. No 7200 s run can finish, so a complete position-priced run needs a user decision (new launch with a longer cap and an interrupt that keeps the exports, or source speed-up first). Do not start any run, raise a cap or restart an observer without that approval. The H200_32 observer cap ends 17:07:06Z.

**Update 17:15Z:** the H200_32 observer also ended with exit 124 (17:07:06Z), still inside Simulator construction, with 0 forward groups; its audit is FAIL with no claim (`coverage_audit/h200_32_terminal/`). Both observers are terminal and consumed. The next step is the user's decision in `normal_acceptance05/position_run_options06.md`; do not start a run, change a cap or edit source before it.

**Update, attempt 06:** YC adopted option A plus step 1 of option B. The attempt-06 files are checked (report section "Attempt 06"): entry `observe_runtime02.py` (SHA `894b5cee`), `start_observer06.py` (48 h, `runtime02`, `06` receipts), `launch_observer06.sh` and `position_coverage_audit.py --attempt 06`. The launcher must run from a host terminal; it refuses inside this sandbox and refuses a second start. **Launched by YC at 17:38:10Z** (h200_64 observer PID 1200932, h200_32 PID 1200934, host namespace); the cap ends about 2026-11-03T17:38Z. Do not launch it again. Never start attempt 06 twice: check `<case>/observer_start06.json` first. Early stop of attempt 06 and B steps 2-3 need YC's decision.

**Update 19:55Z, attempt 06 result:** the H200_64 observer FAILED (exit 1) at its first PIECEWISE decode group. Cause, read in the frozen source: `step5_moe_curves.py:129` and `:143` treat only FULL as a graph step, while the DP shape (`ep_wave_inputs.py:109-115`) and the measurement family (`step5.py:40-44`) treat PIECEWISE as a graph step too. Every request's first DECODE step recomputes the 16-token NIXL tail, so its DP group is PIECEWISE and is rejected. No position-priced run can finish on `604385e0`; the balanced runner does not build this source and is unaffected. Terminal audit: FAIL with no claim, caches unchanged (`coverage_audit/h200_64_terminal06/`). The profile (option B step 1, `attempt06/profile06/`) reproduced the same failure and measured the hot spots: repeated reads of the same gzip CSV tables during construction, repeated JSON parsing of constant registry keys during the run, and 98.3% of operator calls repeating an earlier question; inference: a full H200_64 run needs 30-56 h even with the check fixed. H200_32 attempt 06 is still in Simulator construction (380 cache loads at 19:55Z) and is expected to fail the same way at its first PIECEWISE group. The decision is with YC in `normal_acceptance05/position_run_options06.md`, section "Decision after attempt 06": C1 (recommended: one new source with the PIECEWISE check fix plus price-neutral speed-ups), C2 (check fix only, 48 h cap) or C3 (balanced G/E only); and whether H200_32 keeps running (recommended) or is stopped. Do not edit source, start a run or stop H200_32 before that decision.

**Update 2026-11-02, D31.12:** H200_32 attempt 06 failed at 20:12:18Z at the same PIECEWISE check (DECODE group 4); its audit is FAIL with no claim and unchanged caches (`coverage_audit/h200_32_terminal06/`). Attempt 06 is fully consumed. YC adopted D31.12 (`requirements.md`): estimate the routing effect on TPOT first, and run the balanced clean G/E on `604385e0` now. The CPU-only estimate (`test_report_2026-11-02_d31_12_routing_estimate.md`) uses native per-token timestamps, Frontier's own count functions and measured grouped-GEMM medians: switching to `position_cyclic` changes DECODE TPOT by +0.85% for G and −0.63% for E, against a G gap of −10.2%, because with 40-66 decoding requests both routings fill the slowest rank's experts. By the recorded rule this selects **C3**: no source change, no further position-priced run; the coverage and routing-review steps are parked, and the PIECEWISE check defect stays recorded for any later position work. The first balanced attempt (ge07) failed after 49 s because the D31.11 `inputs02` MoE files have only `position_cyclic` rows; **ge08** started at 02:53Z with the accepted `w01_q2` profile (`options05/predictor_options_<case>_host.json`). It runs inside this session (wrapper PIDs h200_64 483492, h200_32 483493) and ends if the session ends. Never start ge08 twice: check `/data/ycfeng/tmp/d31_ge08/<case>.launch.json`.

**Update 2026-11-02 08:30Z, ge08 consumed:** both runs exited 0 and pass verification (`verify_ge08.py`; archives `evidence/d31_12_routing_estimate_20261102/ge08/<case>_results_20261102/`). E: 14/14 within 10%, maximum 5.30%. G: 2/14 within 10%, TTFT mean −12.19% (w01_q2 −7.99%), p95 −20.75%, TPOT mean −11.50%, E2E mean −11.52%. The G TTFT change comes from Frontier PREFILL waiting (56.2 → 0.1 ms), not compute. Native G has no request queueing in PREFILL, but its PREFILL stage slows when the previous request's KV pull and first decode step are still running: 39 non-overlapping G requests match Frontier within +0.7% client TTFT, the 345 overlapping ones are about 160 ms slower (`ge08/ttft_prefill_overlap/`; report section "G TTFT"). The resource behind the slowdown is not measured. ge08 is fully consumed; do not start it again.

**Both current-cache recoveries started once at 2026-11-01T13:12:14Z.** Root: `/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04`. Supervisor/timeout/Python PIDs are H32 `963466/963478/963498` and H64 `963475/963501/963503`. Each copied 143 audited seeds and, at startup, completed 80 actual seeded loads with zero estimator creations/refits. Entry 16/16 and primary checks pass. Keep 7200 s, four workers, single-thread BLAS/OMP and 30 GiB. Source remains clean `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify` at `604385e0`, with collective-sim `3dac53c5`. Original cold exit124 evidence and 258/268 calls at `/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01` remain unchanged. Current startup/provenance/decision records are under `native_qualification02/runtime_timeout04/`. Do not relaunch either original or new command.

Cold lifecycle evidence is archived through `ca184fbb`. Original shell IDs `sh_196ace9e5001dWFbOyvOz4XTTT` and `sh_196aceb980014SwJgPGOWeV9qS` are closed; their actual exit124 results are consumed. Each attempt's root owns `<case>/launch_start03.json`, `normal_init02/state01.json`, `external_terminal03.json`, `normal_init02.log` and `launch03.log`. A restarted server can lose notification while detached work survives: check exact PID/start identity before replacing it. A stale native RUNNING state never overrides the external terminal result.

Both observers run under this session's process namespace, supervised by `start_observer05.py` (H64 PID 4889, H32 PID 27283); after a session restart, read `<case>/observer_terminal05.json` and state freshness before concluding anything. No third attempt is automatic.

Next: normal completion → actual position-priced coverage → analyzer routing review → clean G/E. No observer autochain is enabled. Preserve partial cache/state on timeout or failure; no automatic retry or cap increase. G remains `w01_q2`, 8/14 at 10%; E remains exploratory, 14/14 and maximum 5.36%. Queue2, cadence off, collective B and D31.10 are unchanged. Mainline details and evidence paths are in `plan.md` and `progress.md`.

Earlier result and lifecycle snapshots below are historical; completed initializers, support checks, reviews and old runtime observers must not be restarted.

## Next actions

1. ge08 is consumed (E PASS 14/14, G FAIL 2/14). Report to YC and wait for the decision on the two G gaps; do not start source work or GPU runs before that.
2. G TTFT gap (−12.2%): native PREFILL slows while the previous request's KV transfer runs, which Frontier models as independent. Options to propose: measure the interference on GPUs before any modeling, or accept it as a recorded limitation.
3. G TPOT gap (−11.5%): DP dispatch/combine cost in the decode context (Item 5). Options to propose: a decode-shaped collective measurement (needs a `frontier/profiling` change and GPUs), or accept it as a recorded limitation.
4. Parked by C3: coverage audit, routing review, the PIECEWISE check fix (`step5_moe_curves.py:129`, `:143`) and position-pricing speed-ups. Do not restart attempt 06 or any observer.

GPU operations go through `ds4-exec` with personal StepMind RJobBackend; stops only exact task-owned jobs with `rjob_stop.sh`. Cloud access only `/mnt/codesign-exp/ycfeng` (`/mnt/ws-jfs/ycfeng` through `ssh shai-ycfeng`). Runtime Python `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, 30 GiB virtual-memory cap, finite timeout, BLAS/OMP one thread; scratch `/data/ycfeng/tmp`. Preserve position_routing, .pi, .cortexkit, attention_census.py unrelated edits. Stage only the current step; task files need `git add -f`; every verified step gets a separate commit.

## Historical handoff snapshots

The sections below preserve prior records only; their process-preservation and next-action text is superseded above.

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Retain trainer/stage completion and exact successful source diagnostic without new pricing. |
| 2026-10-31 | Record reviewed L2 candidates, four PREFILL admission gaps and verified parallel cleanup. |
| 2026-10-31 | Collect six terminal packages, recover the CSV reader and preserve explicit L2/MoE admission gaps. |
| 2026-10-31 | Verify eight direct RJob submissions and keep launchers plus the single result collector alive. |
| 2026-10-31 | Resume directly in Codex with eight verified packages; original H20064 collector and stages complete. |
| 2026-10-30 | Verify original H20064 source completion and reuse existing L2 shapes; queue actual supplements behind the sole coverage collector. |
| 2026-10-30 | Archive actual H20032 source-derived stage evidence and the exact five-package Pi submission list; retain original H20064 collection. |
| 2026-10-30 | Record completed L2 stage checks and H20032 collection; preserve Pi login blocker and original H20064 collector. |
| 2026-10-30 | Verify MoE supplement selection and focused review; retain original collection and pending L2 linear measurements. |
| 2026-10-30 | Verify isolated MoE supplement staging and close frozen-payload review; retain the original inventories and sole collector. |
| 2026-10-30 | Close source-support review and constructed CLI verification; retain original source02 runs with one automatic coverage collector. |
| 2026-10-30 | Preserve active source02 inventory processes and cached-model coverage-query verification. |
| 2026-10-30 | Complete cached native curve evaluation and count-domain gap check; archive derived CSVs and retain fitted models. |
| 2026-10-30 | Replace obsolete active-job handoff with terminal collection and storage/analysis recovery. |
| 2026-10-29 | Record the sole stage04 submission and resume exact-job collection; no source or measurement change. |
| 2026-10-29 | Collect stage03 dependency failure; CPU image reproduction confirmed, offline dependency repair in progress. |
| 2026-10-29 | Verified fresh_03 from16d83e79 and sole Pi job exp-1030-040958-272607; actual results pending. |
| 2026-10-29 | Verify EP32 constructor correction: reproduced old failure,71 checks and ordinary review0 findings; new stage next. |
| 2026-10-29 | Verify C ordinary review, public5/5 and clean77/77 with519/519 cache equality. |
| 2026-10-29 | Collect failed operator stage: EP32 constructor rejected before timing; C implemented with verification pending. |
| 2026-10-29 | Record verified finite operator stage and sole queued1-H200 job; C boundary design review continues. |
| 2026-10-29 | Close runtime review and final77/77 fidelity with519/519 clean-cache equality; prepare finite native measurements. |
| 2026-10-30 | Verify A3/D producer/identity: ordinary review, affected regressions and clean77/77 fidelity; continue count-domain queries. |
| 2026-10-30 | Close original G w02 collection: 128 verified requests, 13/14 at 10%, TTFT +4.2%; E still rejects cadence. |
| 2026-10-30 | Verify L2 producer source/CPU and clean 77/77 fidelity; continue reviewed A3/D implementation with native L2 timing pending. |
| 2026-10-30 | Complete E native shuffle/cache correction, 134 passing checks, actual DES reconciliation and clean 77/77 fidelity; continue L2. |
| 2026-10-30 | Verify E w02 formal results; reject cadence on its E acceptance condition and continue reviewed Item 2b while original G finishes. |
| 2026-10-29 | Record original w02 processes still active at 23:34 HKT; retain the existing waiter and unchanged acceptance dependency. |
| 2026-10-29 | Complete A3/D operator-curves design review with ordered-count domain evidence; retain shared-manager scope and pending Item 4 G/E verdict. |
| 2026-10-29 | Complete Item 2b preparation review; apply E/L2 conditions and retain the A3/D coverage-design follow-up while original G/E runs continue. |
| 2026-10-29 | Start clean c6526b39 G/E w02 wave reruns; preserve the cadence acceptance gate. |
| 2026-10-29 | Reconcile the completed c6526b39 commit and clean G/E run checkout. |
| 2026-10-29 | Preserve reviewed native bounds and their coverage limits; continue Frontier component split. |
| 2026-10-29 | Verify Item 4 real-batch join; continue native bounds and dummy component attribution. |
| 2026-10-29 | Close the queue diagnostic with no price admission; resume Item 4 step 4 from retained evidence. |
| 2026-10-29 | Accept no-price review and start the single-shape queue-matched diagnostic. |
| 2026-10-29 | Record stage04 terminal success, complete paired artifacts and active numerical analysis. |
| 2026-10-29 | Record stage04 CPU acceptance and preserve prior exact-job failure. |
| 2026-10-29 | Lead verified latest Failed receipt and preserved the exact import repair/verification handoff. |
| 2026-10-29 | Record rejected stage02 and verified collective03; preserve exact next-run scope. |
| 2026-10-29 | Supersede queued handoff with failed-job RCA, count correction and pending recovery review. |
| 2026-10-29 | Record collective sequence verify/dry-run and sole queued 32-H200 job. |
| 2026-10-29 | Replace Running instructions with terminal success and the active local analysis state. |
| 2026-10-29 | Preserve four representative DP4 operator baselines and record the original RJob running on all replicas. |
| 2026-10-29 | Preserve the final reviewed analyzer command and regression evidence; original job remains queued. |
| 2026-10-29 | Continuation: Item 5 stage prepared and submitted once; preserve the queued job and use the new DP4 analyzer. |
| 2026-10-29 | First version, written at the end of the session that ran item 4 and the DP4 diagnostics. |

## Historical continuation — reviewed actual Simulator observation before timeout (2026-11-01)

Main worktree remains `/data/ycfeng/Frontier/.worktrees/step5-preview`, branch `feat/step5-preview`; candidate source stays clean at `cabcff41` in `step5-d31-gating-physical-20261031`. Both original `normal_init02` manager/cache-generation processes remain active: H20032 PID3691163/session35284 and H20064 PID3691192/session29428. Their exact options02, normal manager and new caches are unchanged. Do not restart them, six completed model fits, either support02, or77/77 fidelity.

The actual Simulator observation design and implementation are independently accepted. Both P1 findings are closed, with 30 direct exception-injection/signature/syntax checks passing: original calls delegate once and retain their return/error; recording failures invalidate observation and coverage; position binding errors retain actual role/layer/EP/ordered counts before context restoration and do not invent operator queries. Durable report/evidence: `test_report_2026-11-01_item2b_position_demands.md` and `evidence/d31_position_demands_20261101_01/`.

The sole consumer is already running as PID119660/tool3324, script `/data/ycfeng/tmp/d31_position_demands_20261101_01/consume_normal_init01.py`, log `consumer01.log`, live state `consumer01/state01.json`. It started at2026-10-31T16:32:35Z and binds observer SHA256 `fe1d436700c8ac1e1d1783ccc8d6581bdee177b835e263d22b038e66bd807ef1`. It waits for the original PIDs, then runs exactly one `runtime01` observation per COMPLETE manager result, keeping the same exact cache. Do not edit the observer after consumer start or launch another consumer/runtime. Monitor its terminal outputs. A cache miss stops at estimator creation; no refitting or relabeling is allowed by this diagnostic. Initialization failure leaves forward/pricing/coverage unverified; a runtime rejection retains only its successful prefix and first actual rejected context.

Simulator setup is verified for the four H20032/H20064 roles. Its replica-count and quantization setup preserves the 34 predictor parameters included in cache hashes, the model quantization signatures, and the four FFN layer identities of each role. `cluster_num_replicas` is absent before Simulator and becomes 1. The check constructed no manager or Simulator, fitted no models and wrote no original cache. The sole consumer still needs to verify actual cache loads and initialization. Evidence: `evidence/d31_position_demands_20261101_01/setup_inputs02/result.json`. Parallel cleanup03 found no safe new large file; it deleted no files and freed no allocated bytes within its recorded scope.

Completed evidence stays unchanged: candidate2205/2219 qualified/supported,max7.347796%,count mismatch0; fidelity77/77 and519/519 cache names identical. Balanced support is150925/151578 and289871/292824, with all19/10 missing keys and whole-frame exclusions retained. No new G/E: G remainsw01_q2,8/14 at10%; E14/14,max5.36%,exploratory. Queue2 admitted,cadenceoff,collectiveB unchanged,D31.10 mandatory.

Next: consume original manager terminal results -> inspect actual Simulator initialization/position demands -> preserve or resolve only supported input gaps -> actual complete position coverage -> routing review -> clean G/E. PREFILL/source96/L2 limits and closed CV diagnostics remain explicit. New parallel cleanup is complete with no safe candidate,0 deleted/0 allocated bytes freed; receipt `/data/ycfeng/tmp/d31_cleanup_20261101_02/cleanup_receipt.json`. Do not rescan prior sparse logs or protected caches.

GPU operations run directly in this Codex session through local personal StepMind `RJobBackend`, with no Pi login. At most64 non-preemptible step_main H200; stop only exact task-owned jobs via `rjob_stop.sh`; cloud access only personal ycfeng directories. Preserve unrelated position_routing/.pi/.cortexkit/attention_census.py edits. Runtime Python is `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`; large commands use30GiB virtual-memory limits and timeout, scratch stays `/data/ycfeng/tmp`.

## Historical continuation — eight verified packages, direct Codex execution (2026-10-31)

**Immediate continuation (2026-10-31).** The current Codex session executes GPU operations directly through the local StepMind Python `RJobBackend` as `i-fengyicheng`; the user explicitly superseded the Pi requirement. Preserve the existing verified packages and original measurements. Source/CPU `16d83e79`, selector `b8600b8a`, 77/77 fidelity and 519/519 cache equality remain complete.

Both original source02 inventories and the sole coverage collector are complete. H20032: 128 requests, 4,992 forwards, 129,924 queries, 0 supported and 9,702 unique missing queries; three verified packages plan 13,284 cells. H20064: 128 requests, 4,512 forwards, 275,640 queries, 101,624 supported and 6,064 unique missing queries. Its original continuation reached STAGES_VERIFIED at 2026-10-30T11:52:41.869689Z: 162 training inputs, 17 held-out inputs, 12,888 planned cells and six passing original dry runs. No inventory, coverage, build or dry run was repeated. Report: `test_report_2026-10-31_item2b_h20064_supplement.md`.

The direct ready list is `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/ready_packages01.json`: two L2, three H20032 MoE and three H20064 MoE packages, total eight 1-H200, step_main, non-preemptible jobs. All eight were submitted once at 2026-10-31T04:01:44Z. Exact platform identity and suffix-aware duplicate checks pass. The 2026-10-31T04:12:10Z snapshot verifies six Succeeded packages and two Running decode packages; all eight identities pass. Preserve supervisor tool58068/PID1352257 and recovered sole collector tool7958/PID1468449, inspect live submission_state01.json/collection_state01.json and each ops/submission.json. Do not submit or start a second supervisor/collector. Old idle collector10029/PID1409039 was replaced after its CSV reader hit the128KiB provenance-field limit; only csv.field_size_limit(sys.maxsize) and recovery state changed. No GPU job stopped or was resubmitted. Native files are unchanged. L2 has44/44 CSV rows but94/264 CV failures; embedding counts40/21 are pending review. H20032 P CUDA_EVENT has76/84 supported held-out queries and no estimated active held-out evidence. See test_report_2026-10-31_item2b_collection.md. Collect terminal/device/source/CSV evidence. The earlier five-package Pi list remains historical.

Four original PREFILL analyses are complete:540 physical rows,560/630 quality-passing observations,342/378 supported held-out queries and331 simultaneously quality-passing/supported rows; zero kernel-count mismatch. No non-exact-count or estimated-active held-out evidence exists. Original balanced-workload PREFILL demand has116/126 supported queries atH20032 and368/420 atH20064, five unique gaps each. Paired BF16 initialization rejects missing qualified gating_linear atH20032 KERNEL_ONLY width2 and gating_routing_topk atH20064 CUDA_EVENT width6131. Codex review accepts candidate retention and confines follow-up to three source-input shapes; retained timing diagnosis precedes another attempt.

L2 review accepts169 frozen candidates, with95 exclusions and all22 embeddings excluded. Only101 candidates belong to observed families; DECODE CUDA_EVENT and its shared-family omission stay parked. Actual trainer consumption is running independently with unchanged APIs and isolated caches. Both original decode jobs continue Running at2026-10-31T04:24:57Z; preserve supervisor58068/PID1352257 and sole collector7958/PID1468449. Native admission, fitted consumed-shape support and actual position-schedule coverage precede input publication, routing review and new clean G/E. Keep finite BF16 active error12.6176%, cadence off, collective B unchanged, queue2 and deferred topics.

Parallel cleanup is verified and committed96131fe1:288 obsolete/archived ledgers removed,2,563,031,040 allocated bytes freed;192 needed files have exact verified cloud restoration mappings. Active source/stages/cache inputs remain protected.

Do not restart collector50581, continuation90070 or either source02 inventory; they completed. All eight original stages and verification receipts are retained. Current task files are on feat/step5-preview. Preserve unrelated position_routing, .pi, .cortexkit and attention_census.py changes. No core code changed in this checkpoint. Use the direct ready list and the per-package ops receipts to avoid duplicate submissions. All stops use the exact task-owned job through rjob_stop.sh. Retain the 64 non-preemptible H200 limit and personal cloud path.

## Previous continuation — supplement stager verified; return to original input collection (2026-10-30)

New tests-only `tests/integration/step5_pd/moe_curve_stage.py` is verified for all four H20032/H20064 P/D combinations. Constructed fixtures pass12 actual dry runs and5,184 planned cells. Review is closed with0 Standards/Spec findings after JSON comparison, python3 -B preflight, output-outside-stage and committed_source reuse corrections. Fresh review03 passes both rejected output paths, two actual dry runs and7,732/7,732 identical before/after file hashes. Report/review: `test_report_2026-10-30_item2b_moe_stage.md` and matching review. Fixtures are explicitly constructed, never canonical coverage or measurements. No GPU submitted and no G/E update.

Original source02 sessions27426/26050, Python2247848/2247895 remain running from clean16d83e79. Sole collector50581/Python2759170 remains `/data/ycfeng/tmp/d31_inventory_20261030/collect_coverage01.py`; never duplicate it. At09:18:16UTC prefixes were3,351/2,216 forwards and108/79 seen request IDs, not completed-request counts. Inspect its eventual complete128-request summaries and actual coverage outputs. Then generate only necessary measured train/heldout inputs; build a new stage, verify/dry run and submit through Pi. Verify actual position-schedule support before routing acceptance and clean G/E. Existing fitted models,77/77 and519/519 are retained; cadence off and B unchanged. Do not repeat completed fits, core tests or fixture campaigns.

## Previous continuation — source-support capability verified; original inventories still running (2026-10-30)

Both original source02 runs remain active: sessions27426/26050, Python2247848/2247895, clean16d83e79, existing options05 and source01 caches. Do not restart them. A single automatic collector is running in session50581, script `/data/ycfeng/tmp/d31_inventory_20261030/collect_coverage01.py`, log `coverage_collection01.log` beside it. It waits for complete original128-request outputs and then invokes each actual coverage CLI once into `h200_{32,64}_coverage01`; check its receipt/output before any new collector action.

The two tests-only scripts have zero Spec findings (Bernoulli) and zero locally completed Standards findings after Meitner's HTTP429 failure. Constructed full-CLI validation passes:336 DECODE supported and288 PREFILL role rejections,16 unique missing queries. Original validation02 negative checks are retained and passed; no direct checks were repeated. See `test_report_2026-10-30_item2b_source_support.md` and matching review. Exact current prefixes are recorded in `evidence/d31_item2b_source_support_20261030/resume_snapshot01.json`; they are not complete-request acceptance. Actual inventory coverage, required supplements, position schedule, routing and G/E are still pending. Core remains16d83e79-equivalent;77/77 is not rerun. B stays unchanged and cadence stays off.

## Previous continuation — source02 inventory running; measured-support queries ready (2026-10-30)

The original source02 runs are active. Do not restart or duplicate them. H20032 session27426/Python2247848 and H20064 session26050/Python2247895 use `/data/ycfeng/tmp/d31_inventory_20261030/run_inventory.sh`, clean16d83e79 and options05 host inputs, reusing source01 caches. At15:33HKT they had333/228 forwards. Both P/D roles occur. Complete128-request inventories remain pending in `h200_{32,64}_source02/`, with adjacent logs. Source01's two exit1 KeyErrors are preserved; the recorder now handles the optional routing_token_count argument correctly.

Tests-only `tests/integration/step5_pd/moe_curve_coverage.py` directly reproduces336/336 KERNEL_ONLY held-out support using nine existing fitted models and real role/family/native selection. Validation script, log and rows: `/data/ycfeng/tmp/d31_inventory_20261030/coverage_validation01/`. Full inventory CLI verification and ordinary review are pending. After source02 completes, enumerate topology/role/family/width/source-local/ordered-count gaps, then supplement only required measured operator cells. `prefill_hot` is not enabled for Step-5. Keep explicit limits: balanced-schedule demand capture is not position-schedule coverage; no price or new G/E result has been accepted.

## Previous continuation — numerical evaluation complete; coverage next (2026-10-30)

Simulator/analyzer code remains at cb7373e3; storage records were committed
7cef81ad. Later completion records do not change core source. No task GPU job remains. The later source02 inventory processes listed above are active; the numerical fitting processes are complete. Do not resubmit stage04 or repeat finished fits.

Stage04 `exp-1030-042456-955638` succeeded at 2026-10-29T20:50:12Z;
container/launcher/Pi56087 exited0. Four CSVs contain864/864/288/288 cells,
10/10 file hashes match and7,733 stage hashes are unchanged. Raw local stage:
`/data/ycfeng/tmp/step5_item2b_curves_20261029_04`; clean source16d83e79:
`/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`.

`/data/ycfeng/tmp/d31_item2b_analysis_20261029/run_resume02.sh` completed.
It reused CUDA_EVENT results and six completed KERNEL_ONLY model caches;
RF grid unchanged. Results: `resume02/summary.json`, `heldout_predictions.csv`,
`heldout_pairs.csv`, `coverage_probe.json`. Fitted models remain in
`native01/{CUDA_EVENT,KERNEL_ONLY}/cache`. Do not rerun the whole analysis.
KERNEL_ONLY: seven fitted partitions,984/1008 training observations admitted,
332/336 held-out observations meet CV,336/336 queries in support,zero count
prediction errors. Active FP8/BF16 max duration errors8.4460%/12.6176%.
CUDA_EVENT: two fitted partitions,144/336 predictions,192 unavailable.

Coverage is the next mainline step. Current native inputs are only DP4/TP8/EP32,
source width16,gathered width64,DECODE contexts6160/6161. A direct constructed
valid-source probe at6162,rank1,nine requests per source is outside the measured
count domain. Only8/44 common contexts support every rank in that constructed
probe; this is not canonical schedule coverage. Derive the actual intended
P/D input inventory, enumerate missing topology/width/context/count directions,
and supplement only needed operator cells under the reviewed design before
switching routing and rerunning G/E. Do not substitute prices or weaken support.
Report: `test_report_2026-10-30_item2b_native_curves.md`.

Storage cleanup is complete under the user's explicit rm/SSH authorization.
Removed199 old pytest/bisect-export/smoke directories, two duplicate/partial
CSV files, and1,168 verified archived large files. Five archives preserve8,375
files; exact receipts and current restore paths:
`evidence/d31_storage_20261030/archive_index.json`.
SSH cloud root `/mnt/ws-jfs/ycfeng/step5_archives/` on shai-ycfeng corresponds
to `/mnt/codesign-exp/ycfeng/step5_archives/` on workers. Four original evidence
archives are in local_space_20261030_01; the completed analysis archive is in
local_space_20261030_02. Every member hash was verified before local deletion.
Small summaries, scripts, original stage04 CSVs, runtime environment, active
profiles and all fitted caches remain local. The nine admitted analysis CSVs
are archived; restore selectively if needed. Do not restore whole smoke trees.

No price is published, B stays unchanged and cadence stays off. Existing77/77
fidelity and519/519 cache equality remain the last verified core evidence.
Preserve unrelated position_routing, .pi, .cortexkit and attention_census.py edits.

## Historical continuation — A3/D producer verified; covered inference next (2026-10-30)

Original G and E w02 are complete and verified. G: 128 requests, exact summary
and compare rebuilds, 14/14 at 30%, 13/14 at 10%; TTFT +4.1959%, TPOT p95
-10.3122%. E's failed 5.4% band rejects cadence. No restart, new watcher or GPU
run is needed. See test_report_2026-10-29_item4_w02_reruns.md.

E source correction is committed as 3f34d6c0 and L2 as 90f74790. Their scoped
checks and clean77/77 fidelity are complete. A3/D producer/identity code is
implemented with ordinary review (0 findings) and regression05 (166 passed,
142 skipped); clean candidate ee4959724ff5552389119eddd07c40da8893b261 passes
77/77 identical fidelity, comparator0 and equal clean-cache inventories. Do not
repeat these checks. Continue reviewed count-domain/runtime integration and actual H200 rows/held-out checks. Existing
B and C limits remain. No new curve prediction or measurement is admitted.

## Historical continuation — E w02 rejected cadence before G completed (2026-10-30)

E w02 completed with exit 0 and 128/128 formal requests. Exact IDs, 6144/1024
counts, finite/ordered time fields, summary and both comparisons are verified.
TTFT mean +19.058%, p95 +34.975%; 12/14 rows pass 30%, 10/14 pass 10%.
Cadence is not admitted because E fails the required all-rows 5.4% band.
Archive: `evidence/d31_item4_w02_20261029/h200_32_results_20261030/`.
G remains on its original frozen c6526b39 checkout, wrapper978135/simulator978278.
Keep collecting it with the existing waiter48512; do not restart it. Its result
must still be archived but cannot change the failed E condition. Reviewed E
operator code can now proceed in the development checkout. No new GPU run.

E/L2 retain the completed ordinary review in `review_2026-10-29_item2b.md`.
E omits shuffle duration/count using the actual selected grouped model even
when shuffle is queried first. L2 evicts before each existing linear repeat
and every actual MoE observation, preserving embedding/MTP/hot-prefix order.
Physical-cell CV requires repeated observations. B has no new price; C has
only two known boundary-owned gaps. These steps follow the Item 4 verdict.

A3/D's revised design is in `design_2026-10-29_item2b.md`, reviewed by Darwin
in `review_2026-10-29_item2b_coverage.md`. Use its dated follow-up disposition;
the initial exact-vector proposal and statistics-hull recommendation were
superseded. The approved design scope is explicit:

- Preserve `physical_point` and old identities. New `operator_curves` estimates
  admitted source loads under fixed physical-width/native partitions; no
  intermediate exact-vector capability or whole-step timing input.
- Domain membership uses ordered local counts. RF features remain gathered
  `num_tokens` plus the existing 14 load statistics. Do not accidentally enforce
  observed nonlinear-statistic min/max after successful count admission.
- Propagate the declaration through input/cell serialization, producer rows,
  facts and complete registered identity; preserve legacy absence. Separate
  DP2/DP4 role packages fix both producer EP16 assumptions. Register models
  separately by gathered width, including source-local rows.
- New support is D31 shared `ExecutionTimePredictionModelManager` only.
  Explicit curves in independent/standalone construction must fail clearly;
  legacy native training is not claimed repaired. Select experts first, then
  compatible source operators with full actual native source/metadata.
- Keep exact source-local and empty-launch prices, constant positive integral
  active-partition kernel counts, count recording on caches, payload dtype/
  layout validation and merge ownership from assembled operators.

The completed CPU probe is retained in
`evidence/d31_item2b_coverage_20261029/`. Statistics hull accepts1/30 DP2 and
0/29 DP4 non-exact query rows; count hull accepts30/30 and29/29 at zero reported
residual. These are constructed inputs at one rank/width per topology, not
GPU rows, distinct-case counts, canonical coverage or accuracy. Do not repeat
these probes. Producer/native binding, samples/CV, held-out accuracy and
complete P/D coverage remain implementation/measurement acceptance.

Next order: E and L2 source/CPU verified (collect original G concurrently)
-> A3/D source-profile production and covered inference
-> new clean G/E/residual judgment. Use profiling/step5/job.py and
common/step5_job.py for operator stages. No completed native timeline,
collective/queue, host bounds, dummy split or family fix is to be repeated.
The detailed commands and limits are in `test_report_2026-10-29_item2b_design.md`.

## Current continuation — Item 4 family fix verified (2026-10-29)

This section supersedes all older continuation blocks below. Main source is committed as `c6526b39`; the reviewed two-file patch and its
verification are complete. Do not repeat this code step.
Core and tests are complete: non-attention captured PREFILL KERNEL_ONLY selection,
independent PREFILL manager initialization, actual first dummy32.232165ms with
1.88e-12ms component closure and92 unchanged attention roots. Regression234 passes
across final applicable invocations, same7 deferred failures. Numerical fidelity
77/77 identical; observed cache filenames519/519 match. Official comparator exits1
for omitted --clean-cache; raw flags/manifests are unchanged. See
`test_report_2026-10-29_item4_family_fix.md` and its evidence.

Clean G/E w02 wave runs are active from clean `step5-d31-family-c6526b3`,
started 14:11 UTC. G wrapper PID 978135; E wrapper PID 978137. Read
`/data/ycfeng/tmp/d31_e06_run/h200_{64,32}_w02_wave.launch.json`, wrapper logs,
output folders and `.exit` files before any action; do not duplicate the runs.
Runner: `/data/ycfeng/tmp/d31_e06_run/run_w02.sh <clean-repo> <case> wave`.
Next: collect both results, then decide cadence; Item 2b design can be prepared
while these CPU runs execute, without changing their source or inputs.
Do not repeat completed native/collective/queue runs or the native/dummy attribution.
No GPU job is active. Item5 device residual remains; Item2b follows Item4.
Accept cadence only if G TTFT improves on w01_q2 and E stays within5.4% on every row;
E stays exploratory. Whole-step tables remain diagnostic only (D31.10).

## Latest continuation — Item 4 join complete

`summarize_wave_probe.py` restores 16/16 real batches on both retained logs; dummy
summaries are unchanged. Lead reproduced the checks. Do not repeat this repair.
Native host-bound review is complete: 2,976/2,976 segment bounds independently
reproduced; 14 preceding pending dummies is conditional and excludes 4,392 edge
launches, not a capacity. Report `test_report_2026-10-29_item4_dummy_diagnosis.md`.
Next: finish Frontier112ms component split, then
design/Codex review before a simulator change. Scratch `/data/ycfeng/tmp/d31_item4_20261029/`.
No task GPU job, new prediction input, or G/E rerun.

## Latest continuation state — queue diagnostic complete

HEAD before this verified step: f46f1ac7. Pi d31-dp4-queue-submit-1029g has exited 0;
exp-1029-211126-168000 Succeeded on all four replicas at 13:14:04 UTC. No task GPU
job remains. Do not submit queue01 or the completed native/stage04 jobs again.
Nine numeric rows and 864 diagnostic samples are complete at
/data/ycfeng/tmp/d31_item5_queue_20261029/scratch/artifacts; analysis02 is final.
Report: test_report_2026-10-29_item5_queue_diagnostic.md. Evidence:
evidence/d31_item5_queue_results01/. Only diagnostic sleep-kernel matching changed;
all duration values are unchanged, 864 landmarks recognized, six queue failures retained.
No new price: unprofiled increment reproduced, but CV and profiler drift prevent
causal pricing. Franklin's independent review agrees; this diagnostic branch is closed.
Item 5 correction/G is still pending. Next is Item 4 step 4: repair summarize.py real
batch join, native hostprobe01 dummy run-ahead, Frontier 112 ms decomposition, then
design/review and G/E. Do not assume queue depth two limits dummy graph work.
Previous G/E metrics and 77/77 fidelity are unchanged. Six deferred topics stay deferred.


## Latest continuation — stage04 complete; no new price admitted

- New `d31_item5_collective04` at clean checkout `/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9` passes **39/39** CPU checks and inert dry-run. Exact worker-file import replaces ambient `tests.integration`; shared worker, benchmark/timing and shell wrapper are unchanged. Old CLI failure and new success were verified under a regular shadow `tests` package with both Python interpreters. Lead independently verified diff, frozen files and actual CLI/dry-run. Archive `evidence/d31_item5_collective_recovery04/`; scratch `/data/ycfeng/tmp/d31_item5_collective_recovery04/`. Verified source/evidence commit `0db8250a`; CPU Pi settled exit 0.
- Completed exact job: `exp-1029-202330-990614`, created 12:23:31 UTC, all four replicas Succeeded at 12:31:52 UTC on the same 32 non-preemptible H200/step_main. Launcher 3214716 exited normally. Measurements 30/36/36/36, kernels 10/12/12/12, all 16 exits zero; outputs end `_20261029d`. Receipts are `scratch/stage04/status_terminal.json` and `facts_stage04.json`; original facts has a GPU string-arithmetic typo (8888), while the actual platform is 4×8=32. Main evidence `evidence/d31_item5_collective_results04/lead_runtime_verification.json` verifies the resources.
- Numerical artifacts from Pi `d31-dp4-collective-analysis-1029e` are complete in its scratch; authoritative interpretation is the final section of `test_report_2026-10-29_item5_collective.md`. All 36 single1 comparisons exceed both five-call baselines, but single1 fails CV on 35/36 max-rank and 29/36 group-min rows. Independent profiler kernels carry large first-entry waiting and cannot locate the timed difference. No new price is admitted.
- Original submission Pi turn 3 settled exit 0: all 16 logs show Stepfun-IB/GDRDMA, zero Socket data channels; parser only matches NET/IB. Corrected GPU receipt is 32. Evidence including compressed raw rows is `evidence/d31_item5_collective_results04/`. No active GPU job; no resubmission/control required. Codex reviewer Godel (`01a187ab-4e71-70a2-93de-c75a2bf6e41e`) accepted the no-price decision. The next check is only b16 BF16 dispatch with profiler calls using the same gpu_repeat/queue path. See the final collective design section and review_2026-10-29_item5_collective_scope.md. Tests-only implementation is committed8134b796 (246 tests +6directchecks). Fresh clean stage task_memory/step5_comm/d31_item5_queue01 in .worktrees/step5-d31-queue-8134b79 passes verify/dry-run. Pi f exited130 before submission after a stalled showmount/broad search; no stage marker existed. Current executor is Pi d31-dp4-queue-submit-1029g, session5752421f-b43e-4cd0-8170-28a8d5be4c76, using exact supplied environment/monitor commands to submit the same stage once and retain terminal outputs. Read its scratch/output before any new action; do not duplicate. Actual platform name/status pending. No simulator/predictor change or G/E rerun yet. Native timeline and prior phase/count attribution are complete and must not be rerun.

## Prior runtime failure — collective03

- Latest exact job: `exp-1029-201214-534695`, created 12:12:14 UTC, Failed 12:12:36 UTC. 32 H200/step_main/non-preemptible, two Failed/two Stopped replicas. `collective_worker.py:19` fails on `from tests.integration.step5_comm import worker` with `ModuleNotFoundError: No module named 'tests.integration'`; no collective measurement began. Read `/data/ycfeng/tmp/ds4_runs/d31-dp4-collective-submit-1029c/scratch/terminal_status.json` and `replica_logs_first.json`. Pi completed exact-job RCA (exit 0): four output directories absent, all measurement/kernel/exit counts zero, launcher 3005138 exited. Its 12:12:38.590 UTC Stop log is later cleanup.
- Preserve stage03; do not retry it unchanged. New CPU-only Pi `d31-dp4-collective-import-1029d`, session `1dbc6a22-4750-428f-8a92-491184f345e5`, owns recovery04 scratch and new stage04. Lead selected exact-file loading of the existing repo worker, no package/worker/schema changes. It must reproduce the actual CLI import failure under a regular shadow tests package, verify the new actual CLI and worker origin, then pass existing 38 checks and inert dry-run. No new submission is authorized to this CPU executor.

## Prior verified preparation — stage03 (now superseded by runtime failure)

- Main HEAD at resume: `6aa944cb`. Completed native timeline and 50-group phase attribution stay complete; do not rerun them. G remains 6/14 failures at 10%; E remains exploratory.
- **The collective job `exp-1029-193456-740626` Failed at 11:46:54 UTC.** All four control5 collective subprocesses returned 0, then native probes failed at argument parsing: `Bound position probe requires explicit input file/IDs, not a legacy token vector`. No profile manifest was attached, so the shared worker generated legacy token arguments. Exact CPU reproduction and Pi RCA are complete. Container exit lookup returned HTTP403. Launcher PID 2316384 has exited; do not keep monitoring it as active or resubmit that stage.
- Original selected outputs: `/data/ycfeng/tmp/ds4_runs/d31-dp4-collective-submit-1029a/scratch/artifacts/control5/`. Cloud: `/mnt/codesign-exp/ycfeng/frontier/step5_comm/d31_h200_dp4_burst_control5_20261029a`. Actual measurement counts 30/0/0/0, kernel counts 10/0/0/0. No price is admitted; old control cannot establish 5→1→5.
- Recovery design is the final section of `design_2026-10-29_item5_collective.md`: invoke the existing standalone collective CLI, reusing worker topology/source/runtime/output/command/run_phase functions in a task-local launcher. Do not run unrelated native-layer qualification, alter probe parsing, invent positions, or add a shared-worker flag. All four invocations must run on one new 32-H200 non-preemptible step_main allocation; new stage/output names and CPU verify/dry-run precede Pi submission.
- Recovery review: Banach **Proceed**, archived `review_2026-10-29_item5_collective_recovery.md`; reviewer is closed. Pi CPU session `d31-dp4-collective-recovery-1029b` was stopped (exit 130): its node-zero fixture was wrong and induced an incorrect output-root change. Stage02 is rejected and remains unsubmitted. The lead corrected the fixture using real `prepare_output` and restored common-root artifacts. Fresh `d31_item5_collective03` passes 38 CPU checks and dry-run. Scratch `/data/ycfeng/tmp/d31_item5_collective_recovery03`, archive `evidence/d31_item5_collective_recovery03`; outputs `_20261029c`. This is the only new submission candidate; no GPU submission yet. Clean experiment checkout remains `/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9` at `dde68f92`. Old stage `d31_item5_collective01` is frozen and must remain untouched.
- Kernel-count review is archived in `review_2026-10-29_item5_kernel_counts.md`: correct total 2,654 explicit gaps, 88 waves, 1.140882 ms; old approximately 1,400 came from a bad source-batch join. FULL attention includes internal gaps. Native 4,398 events minus explicit counts is not a price. Routing/padding scope and duplicate shuffle are real discrepancies for the ordered correction, not permission to start deferred Item 2b now.
- Next: verified collective03 → Pi submit/observe → scoped diagnostic analysis → supported correction/review/tests/G rerun. D31.10 prohibits whole-step prediction tables. Then Item 4 step 4 and remaining Item 2b.

## Current continuation state — 2026-10-29

This update supersedes the Item 5 build/submission instruction in the original handoff below.

- Item 5 stage is built and verified: `/data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage`, clean native source `/data/ycfeng/Frontier/.worktrees/step5-d31-native-f111e1c` at `f111e1c3`. 780 s sweep, windows 36/48/60 s, pinned image/source listing, 64 H200 non-preemptible on `step_main`.
- Completed exactly once: **`exp-1029-175619-544883`**, created 09:56:19 UTC, all Running 10:18:35 UTC, all Succeeded 10:50:32 UTC. Formal requests 384/384, warmups 48/48, 96 traces retained. Do not rebuild or resubmit. Pi has settled successfully; no launcher needs to be kept alive for this completed job.
- Pi session: `d31-h20064-devtl-submit-1029a`; output `/data/ycfeng/tmp/ds4_runs/d31-h20064-devtl-submit-1029a/output.md`, continuous phase history `scratch/poll_1029a.log`. Platform operations stay through Pi. The lead may read these local receipts. If that executor turn has ended, resume the same label with an exact-job read/analysis assignment, not another submission.
- Cloud output: `/mnt/codesign-exp/ycfeng/frontier/step5_native_pd/d31_h200_64_devtl01_20261029`; worker evidence is archived in the stage's `evidence/` directory.
- Commits: `88a9c27f` (stage and records), `abdf2fda` (DP4 phase analyzer and regression checks), `d56a049f` (review correction and final evidence). New `tests/integration/step5_pd/native_decode_critical_path.py` accepts the existing compact export from `/data/ycfeng/tmp/d31_diag/critpath/extract.py`; use `--dp-size 4 --tp-size 8 --moe-layers 88`, supply a clock-offset tolerance and inspect all matching/closure fields. All DP peers are included; old `critpath5.py` cannot be used directly for DP4. 24 checks pass; retained DP2 summary and all steps are unchanged. Reviewer P2 (jointly truncated forwards accepted) is closed after requiring the configured MoE layer count and terminal TP logits AllGather. This output is diagnostic only.
- Full records: `test_report_2026-10-29_item5_device_timeline.md`, `evidence/d31_item5_devtl_20261029/`, and the first section of `progress.md`. Native measurements are complete; prediction prices and G/E results remain unchanged. G remains 6/14 failures at 10%; E remains exploratory.
- Frontier comparison is ready: `evidence/d31_item5_devtl_20261029/frontier_components_sample.json` retains four existing FULL steps at 9/12/15/16 requests and their operator/phase values; each has 88 waves. These are representative individual steps, not replacement aggregate medians.
- Next: DP4 phase attribution is complete: 50 groups, 8 mixed excluded, no unmatched ranks, closure <0.007 us; use `--max-clock-offset-us 6000`. Both windows now finish within 35 s, with 24 passing checks and exact retained DP2 equality. Choose and review an operator/collective correction, then rerun G. The mean phase budget and raw collective statistic comparison are retained in the Item 5 evidence directory. Item 4 step 4 and Item 2b retain the original order and acceptance criteria.

Copy the block below into the new session.

---

继续执行 Frontier 的 Step-5-Preview 模拟支持与精度校准任务（D31 主线），沿着已有进度推进，不要重做已完成的工作。

**工作目录与文档**

- Repo / worktree：`/data/ycfeng/Frontier/.worktrees/step5-preview`，branch `feat/step5-preview`。最新代码和文档都已提交在这个 branch 上。
- 主文档目录：`task_memory/task_2026-10-15_step5_preview_h800/`。按以下顺序阅读：
  1. `requirements.md`：D31 一节（D31.1–D31.10）和最新的 2026-10-29 条目。D31.10 规定：禁止用"每步耗时表"做预测，这类表只能用于诊断。
  2. `plan.md`：顶部 "Current plan — D31 mainline reset"，重点看 item 4（第 4 步还未完成）、新增的 item 5 和 item 2b。
  3. `summary.md`："Status in plain words" 和 "Next"。
  4. `progress.md`：最新条目在顶部；正文看 "Item 4 rerun results and follow-up diagnostics (2026-10-28/29)"。
  5. `test_report_2026-10-29_item4_w01_reruns.md`。

**当前结果**

参照基准是 clean native references：G 用 `evidence/d31_h200_64_sweep02_native_metrics.json`，E 用 `evidence/d31_h200_32_sweep03_native_metrics.json`。最终 gate 为 10%。

| Case | TTFT mean | TPOT mean | E2E mean | Throughput | 10% gate |
| --- | --- | --- | --- | --- | --- |
| G（h200_64，TP8/DP4/EP32），`w01_q2`，当前最佳 | −8.0%（p95 −14.2%） | −10.2% | −10.1% | +3.7% | 失败 6/14 行 |
| E（h200_32，TP8/DP2/EP16），`w01_q2` | +3.1% | −2.5% | −2.4% | −0.1% | 14/14 通过 |

- E 的结果是 exploratory，因为 DP2 host profile 还没被接受。
- 已采纳 PREFILL batch queue of two（`d5b11f63`）。
- 没有采纳 dummy-step cadence（`dp_dummy_step_host_profile`，opt-in，默认关闭）。它导致 TTFT 严重偏高：G +44.9%，E +65.1%。

**下一步（按顺序）**

1. **Item 5：DP4 decode 的 device body 缺口，是 G TPOT 误差的主因。**
   - 现象：在每个 engine 9–16 个 requests 时，native DP4 span 为 56.8–59.4 ms，而 Frontier DP4 body 约 50 ms，差 7–9 ms。DP2 下两者相差约 1 ms。
   - 做法：参照 `h200_32_devtl01`（见 `progress.md` 约 838 行），用 `tests/integration/step5_pd/canonical_stage.py` 构建一个 native h200_64 decode device-timeline stage（64 张 H200，不可抢占，`step_main`）。
   - 要注意的点：
     - profile windows 选在 DP4 每个 engine 约 9–16 个 requests 的时段；
     - 加入 780 s 的 length sweep，避免 DSA kernel 在测量中途 JIT compile 导致的 stall；
     - 设置 `STEP5_POSITION_CYCLIC_IMAGE=sha256:f037d958…`；
     - source listing 使用 `task_memory/task_2026-10-22_step5_position_routing/image_publication/installed_source_sha256.txt`；
     - `build_stage` 不接受已存在的目录，每次重建都要换新名字；
     - 检查 h200_64 是否需要 `--formal-inputs`。
   - 提交前先跑 `canonical_stage.py verify` 和 StepMind dry run，再通过 Pi 提交。只有在没有其他本 session 的 GPU 作业时才提交。
   - 结果与 Frontier DP4 step curve（`evidence/d31_h200_64_frontier_step_curve_20261029.txt`）按 phase 逐项对比。原因要用 op profiling 或实测的 collective 行来修正（D31.10），然后重跑 G。
2. **Item 4 第 4 步：修正 cadence 模型。**
   1. 先修好 `evidence/d31_diag_scripts_20261029/summarize.py` 里 real batch 与 stage-end 的匹配问题：目前 16 个 real batch 全部报 "missing stage end"。
   2. 用 native `h200_64_hostprobe01` 的 stamps 测量两件事：native host 最多领先 device 多少个 dummy 步，以及是什么在阻塞它。
   3. 把 Frontier dummy 设备耗时的中位数 112 ms 拆开，看其中多少是定价、多少是 EP 等待；native 的 dummy 步约 32 ms（DP4）。
   4. 写一份短的 design note，并调用 codex review。
   5. 重跑 G 和 E。只有当 G 的 TTFT 优于 `w01_q2`，且 E 仍在原来的误差范围内时，才采纳。
3. **Item 2b：decode 算子修正。** 内容包括 A3 routed experts、B collective statistic、E shuffling、D routing kernels、C kernel count 和 L2 flush，见 `plan.md` item 2 第 1 步。按"design note → codex review → 实现"的顺序进行，与 item 5 共用的修正合并处理。
4. **Deferred：**
   - DP2 probe 的 on/off 对照（之后才能接受 DP2 host profile）；
   - `moe_dp4_late_join` 测试 fixture 的时间前提过时（由 `b0bf0c78` 引入，不是 item 4 的问题）；
   - 7 个过时的 `test_measurement_family_selector.py` 失败；
   - 误导性的 FP8 approximation warning：factor 并未作用于 Step-5；
   - PREFILL output host time；
   - simulator wall time：G 约 5 小时，E 约 3.7 小时。

**运行方式（复用现有脚本）**

- Frontier E2E 运行在 clean worktree 中执行：
  - 当前的 `/data/ycfeng/Frontier/.worktrees/step5-d31-wave-d5b11f6` 是 detached HEAD，停在 `d5b11f63`；代码有改动时新建一个对应 commit 的 clean worktree。
  - 运行脚本参考 `/data/ycfeng/tmp/d31_e05_run/run_w01.sh <case> <q2|wave>`。
  - predictor options 在 `/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_<case>_host.json`。
  - 对比命令：`frontier_workload.py compare --frontier <dir>/frontier_summary.json --native <native json> --gate 0.3 --output <dir>/compare_gate30.json`。子命令是 `compare`，不是 `check`。
- Python 环境：
  - 运行：`/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`，`PYTHONPATH=$PWD:$PWD/tests/unit`；
  - fidelity matrix：`/data/ycfeng/envs/frontier-py310/bin/python`；
  - 默认路径改动后必须保持 77/77 fidelity 不变。
- pytest 一律带 `--basetemp /data/ycfeng/tmp/d31_pytest/<x> -p no:cacheprovider -p no:logging`，不要用 `-n`。
- 诊断脚本：`/data/ycfeng/tmp/d31_diag/`，副本在 `evidence/d31_diag_scripts_20261029/`。

**约束（必须遵守）**

- GPU：
  - 只能用 StepMind Python `RJobBackend`，`i-fengyicheng` auth，`STEPMIND_BACKEND=rjob`；StepMind、RJob、OSS 操作一律通过 Pi（`/ds4-exec`）。
  - H200 最多 64 卡，且必须是不可抢占的 `step_main` 作业。32 卡及以上只能用 soft gates。
  - 停止作业只能用 `/data/ycfeng/steptron/playground/users/ycfeng/tools/rjob_stop.sh`。
  - 不要碰其他 session 的作业（glm53/dsv4、stepcast 等）。
  - 截至 2026-10-29，本 session 没有运行中的 GPU 作业。
- Cloud volume：只能读写 `/mnt/codesign-exp/ycfeng`。
- 凭证：不得打印，也不得写入 docs 或 Git。
- Host：
  - 临时文件放在 `/data/ycfeng/tmp`，不要用 `/tmp`；
  - 内存较大的命令要用 `ulimit -v` 加 `timeout` 包住；
  - shell 是 zsh，含 glob 或 `[ = ]` 的命令用 `bash -c` 执行。
- Git：
  - 不要用裸 `git stash`；
  - 不要 stage `.cortexkit/`、`.pi/`、`task_memory/task_2026-10-22_step5_position_routing/*` 或 `tests/integration/step5_pd/attention_census.py`；
  - task_memory 文件用 `git add -f`；
  - 每个验证过的步骤单独 commit。
- 需要用户批准的操作：`rm`、`mv`、删除 worktree、改写 history、`--clean-cache`、批量编辑、临时补丁或任意 scaling factor。
- 文档：
  - task_memory 下每份文档顶部都有 Modification History 表，最新的在最上面；
  - 进度写入 `progress.md`，测试报告命名为 `test_report_<date>_<topic>.md`。
- 用户已授权：
  - 可参考 `feat/glm53-dsv4-vllm028` worktree 的结论；
  - 关键决策可以用 `codex-review`；
  - 实现可以用 `/codex-implement`：Claude 负责设计、review、验收、commit 和 task records，Codex 执行，使用默认 model 和 effort。
- 回复：以 "boss YC" 开头，用中文加英文技术术语。
