# D31.11 current-cache normal initializer acceptance

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Accept H200_64 normal initialization and start its observer once; H200_32 still running. |
| 2026-11-01 | Accept H200_32 normal initialization and start its observer once. |
| 2026-11-01 | Accept the coverage audit tool after source review, the regression test rerun and a control against real retained queries. |
| 2026-11-01 | Record the H200_64 observer exit 124, its retained prefix, terminal audit FAIL and measured rate. |
| 2026-11-01 | Record the H200_32 observer exit 124 before Simulator construction finished and its terminal audit FAIL. |
| 2026-11-01 | Prepare attempt 06: stoppable observer entry, 48 h start script, host launcher and audit attempt parameter, with their checks. |
| 2026-11-01 | YC launched attempt 06 from a host terminal; both observers running. |
| 2026-11-01 | Record the H200_64 attempt-06 failure at the first PIECEWISE decode group, its cause, terminal audit FAIL, and the profiling result. |
| 2026-11-02 | Record the H200_32 attempt-06 failure at the same check and its terminal audit FAIL. |

Root: `/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04`. Source: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`, clean `604385e0`, collective-sim `3dac53c5`. Checks adapt `runtime_execution03/acceptance_readiness04.md` to the 143 seeds of this generation.

## Commands

```bash
timeout 60s /usr/bin/python3 -B accept_normal05.py h200_64
# From the source worktree, with PYTHONPATH set to it, ulimit -Sv 31457280 and single-thread BLAS/OMP:
timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B compare_seed_rewrites05.py h200_64
timeout 120s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B comparator_control05.py
```

Runtime Python 3.10.6. Results: `h200_64_acceptance05.json`, `h200_64_seed_rewrites05.json`, `comparator_control05.txt`.

## H200_64 result: PASS

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| External exit, native state | exit 0, COMPLETE | 0, COMPLETE | PASS |
| Registered roles | prefill, decode | prefill, decode | PASS |
| Source, entry, options, command identity | frozen SHA values; argv equal | all equal; 181 elements | PASS |
| Terminal and launch log | same supervisor and timeout PID; identical JSON | 963475 / 963501; identical | PASS |
| Seeded refits | 0 | 0 | PASS |
| Call accounting | calls = new + seed + reuse | 318 = 20 + 298 + 0 | PASS |
| Structural expectation from decision04 | 318 calls, 163 keys, 20 missing slots (estimate) | 318, 163, 20 | PASS |
| Cache against calls | same names in both directions | 163 / 163, no difference | PASS |
| Duration/count pairs | every count row adjacent to its duration row | KERNEL_ONLY 143/143, CUDA_EVENT 8, 0 orphans | PASS |
| Rewritten seeds | only MoE duration files, content unchanged | 53 rewritten, 90 byte-identical, 0 content differences | PASS |
| Stored MoE markers | hash, target, features, identity, exact keys, attached count model | 63 duration models, 0 problems | PASS |

Wall 4631.2 s of the 7200 s cap. Completed calls account for 792.7 s; decode KERNEL_ONLY accounts for 789.5 s of that.

## H200_32 result: PASS

20 of 20 checks pass in `h200_32_acceptance05.json`; the same commands as H200_64 apply. Exit 0 at 15:06:31Z, state COMPLETE, wall 6856.4 s against the 7200 s cap (344 s margin). 386 calls = 48 new fits + 338 seed loads + 0 reuse; 191 cache files equal the 191 unique call keys; 0 seeded refits. Pairs: KERNEL_ONLY 177, CUDA_EVENT 8, 0 orphans.

As in H200_64, 53 of 143 seed files changed bytes, growing 6608-33298 bytes. The deep comparison in `h200_32_seed_rewrites05.json` finds 0 content differences and 0 marker problems across 77 MoE duration models.

Observer: started once at 15:07:06Z with observer SHA `e57b34fd`, 191 cached models, frozen source clean. RUNNING with 80 cache loads and no rejection at 15:07:50Z.

## Observation: 53 seed files changed bytes

The first run of the script failed three checks. Two were script errors: `created_model_files` lists the whole final cache rather than new files, and the log's closing JSON is multi-line.

The third was a real observation. 53 of 143 seed files no longer match their manifest SHA and grew by 6.6 to 27.5 KB. They are exactly the persisted MoE duration models, which `prediction_family_trainers.py:1708` saves again after attaching the count model on a warm load. A recursive comparison of each file with its source, including tree arrays, exact lookups and the attached count model, found 0 differences.

The comparator is shown to detect differences: a different-key model, a perturbed tree value, a perturbed marker, a perturbed lookup value and a perturbed count-model marker were all reported.

Inference, sampled on one file: the growth comes from lost object sharing inside the pickle. Objects shared with the count model fell from 173 to 144, and a fresh re-serialization differs by 24072 bytes against a 24082-byte file difference. This was not checked on the other 52 files. It does not affect acceptance, which rests on content equality.

## Limits

- This session runs in an isolated process namespace, so `/proc` shows no host processes. The PID and start-tick exit check from readiness section 4, including workers, was **not run**. The external terminal receipt proves that the supervised timeout child ended; it does not prove that worker processes exited.
- Stored-marker checks read pickles and did not fit or predict. They do not establish numerical accuracy.
- Acceptance covers normal initialization only: no Simulator construction, position coverage, routing admission or G/E result.

## Observer

H200_64 observer started once at 2026-11-01T14:35:33Z through `start_observer05.py`, with unchanged SHA `e57b34fd...64f5`, 7200 s, 30 GiB and single-thread BLAS/OMP. Receipts: `h200_64/observer_start05.json`, `cache_sha_before_observer05.json`, `observer_terminal05.json`.

### H200_64 observer result: exit 124, no coverage claim

The observer hit the 7200 s cap: `actual_exit_code=124` at 16:35:33Z. `state01.json` stays `RUNNING` because SIGTERM from `timeout` skips the observer's `finally`, so `prefill_inputs.json.gz` and `decode_inputs.json.gz` were never written and both query streams end without a gzip end marker.

Timeline (UTC), from file times, metadata log lines and `$O/observer_rate.jsonl`:

| Time | Event |
| --- | --- |
| 14:35:33 | Start |
| 15:43:48 | 318th and last cache load (equal to normal initialization) |
| 15:46-16:11 | Decode `moe_kernel_only.csv.gz` metadata scans; last one for `moe_grouped_gemm` at 16:11:07 |
| about 16:33:01 | Simulator construction complete, first forward group (about 6446 s after start) |
| 16:33:21 | 3 groups, 2848 position calls |
| 16:34:36 | 5 groups, 8480 position calls, 77616 operator calls |
| 16:35:33 | Exit 124 |

Retained prefix, read with a zlib reader that tolerates the missing end marker: 5 forward groups (PREFILL 0 with 6131 gathered rows and graph mode NONE; PREFILL 1, PREFILL 2, DECODE 0 and DECODE 1 with 4 rows and graph mode FULL), 2284 unique query rows (PREFILL 2214, DECODE 70), all supported, 0 rejections, `observation_verified=true`, no recording failures.

Coverage audit, same command as the tool review with `--case h200_64`, output `coverage_audit/h200_64_terminal/`: **FAIL, no coverage claim**, as designed for an incomplete run. Failed strict checks: `external_exit_zero`, `status_complete`, `runtime_complete`, `request_identity_verified`. The 9 input errors are the two missing exports, the two truncated streams and the five retained groups that cannot be joined to inputs. All 29 historical keys read `not-reached`; this only reflects the missing exports and is **not** evidence that those keys are unused.

Cache: 318 observer loads reconcile with the 318 normal calls. 10 MoE duration files changed bytes, the known warm-pair rewrite. 20 files were added, all ordinary-operator prediction tables (`*_predictions.pkl` for layer norms and shared-expert operators) written during Simulator construction; no model file was added or removed.

Rate: about 90 position calls per second, about 30 s per forward group, measured over only 95 s. Inference, not measured: the old balanced G run reached about 177 s of simulated time, roughly 3,200 decode steps, so a full H64 position-priced run would need on the order of 27 hours after construction. The 7200 s cap could not cover this; the earlier risk note under-estimated it.

Corrections to earlier statements: the H64 construction estimate of 15:52 was wrong (actual about 16:33), because normal initialization ends at model loading and excludes Simulator construction; a timeout gives FAIL, not UNVERIFIED.

### H200_32 observer result: exit 124 before Simulator construction finished

`observer_terminal05.json`: `actual_exit_code=124` at 17:07:06Z, started 15:07:06Z. All 386 cache loads finished at 16:38:35, which equals the normal initialization's 386 calls and took 91.5 minutes against 68 minutes for H200_64. The decode MoE metadata scans began at 16:40:56 and the cap ended the run inside them. `simulator_initialization_complete=false`, 0 forward groups, 0 position calls, no rejection, no recording failure. The observer process and the rate sampler both ended. The frozen source is still clean.

Coverage audit, output `coverage_audit/h200_32_terminal/`: **FAIL, no coverage claim**. Failed strict checks: `external_exit_zero`, `status_complete`, `constructor_complete`, `runtime_complete`, `request_identity_verified`, `position_prices_executed`, `successful_position_calls`. Input errors: the two missing exports. Identity checks pass (start receipt, observer, command, source command, normal state, `position_cyclic`). All 29 historical keys read `not-reached` because nothing ran. Cache: 386/386 loads reconcile; 24 changed files are MoE duration models (8 each of `moe_gating_linear`, `moe_gating_routing_topk`, `moe_grouped_gemm`), the known warm-pair rewrite; 20 added files are `*_predictions.pkl` tables; none removed.

Inference: at H200_64's pace (49 minutes from the last load to the first group), H200_32 construction needs at least about 8,500 s, so no 7200 s run of this case can reach `Simulator.run`.

### Next step needs a decision

Neither observer produced a complete position-priced run, so the coverage result, the routing review and clean G/E stay blocked. The options, costs and recommendation are in `position_run_options06.md`. No run was started, no cap was changed and no observer was restarted.

## Attempt 06: preparation and checks

Decision: YC adopted option A and step 1 of option B from `position_run_options06.md`.

Files:

- Entry `/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04/observe_runtime02.py`, SHA `894b5cee...5555`, copy in `attempt06/observe_runtime02.py`. Compared with `observe_runtime01.py` it changes only the output directory (`runtime02`) and stopping. SIGTERM or SIGINT raises `ObserverStopped`, a `BaseException`, so no `except Exception` absorbs it. A signal that arrives while a recording write runs is held until that write ends. The `finally` block then writes both input exports, closes all streams and saves state `STOPPED`. A signal during finalization is ignored, with `timeout -k 900s` as the backstop. The frozen source has no `except BaseException` that swallows it (only `cache_io.py:38`, which re-raises, and a profiling wrapper).
- `start_observer06.py`: same as `start_observer05.py` except for the entry and its SHA, `runtime02`, the `06` receipt names, the check that the attempt-05 terminal is 124, and `timeout -k 900s 48h`.
- `launch_observer06.sh`: starts both supervisors with `setsid nohup`, so they have no controlling terminal and survive a closed terminal or tmux window. It refuses to run inside this sandbox (PID 1 is `bwrap`) and refuses a second start.
- `position_coverage_audit.py`: new `--attempt` option (`05` gives `runtime01` and the `05` receipts, the default; `06` gives `runtime02` and the `06` receipts). A `STOPPED` state counts as closed, so its streams are read.

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Stop mechanism, `attempt06/check_observer_stop06.py`, fake Simulator and prices, real frontier imports | 12 scenarios: STOPPED, both exports, complete gzip streams, no recording failure, forward rows = groups | 12/12; SIGTERM in construction, pricing and a recording write, SIGINT in pricing, 8 external `timeout` stops at 6-9.5 s; all copies had SHA `894b5cee` | PASS |
| SIGINT ignored at start, as in a non-interactive background start | entry still stops on SIGINT | `pricing_int` STOPPED with `SIGINT` | PASS |
| Audit tests from the frozen source | all pass, source stays clean | 19 passed in 91.87 s (18 earlier plus one attempt-06 test), `git status` empty; `attempt06/audit_tests06.txt` | PASS |
| Attempt-05 audits rerun with the new tool | identical reports | both terminal reports equal except the new `attempt` key | PASS |
| Launcher guard inside this sandbox | refuses, starts nothing | exit 1, no attempt-06 file created | PASS |

Limit: the stop check uses fakes for the Simulator and the prices, so it tests the stop path, not real pricing. The real run is the first test of a stop at 48 h.

### Attempt 06 launch

YC ran `launch_observer06.sh` from a host terminal (`kun-workspace-vgen2`). Start receipts `<case>/observer_start06.json`, both at 17:38:10Z:

| Case | Supervisor PID | Timeout PID | Observer PID | Cached models | Observer SHA |
| --- | --- | --- | --- | --- | --- |
| h200_64 | 1200891 | 1200931 | 1200932 | 183 (163 models + 20 prediction tables from attempt 05) | `894b5cee` |
| h200_32 | 1200892 | 1200933 | 1200934 | 211 (191 + 20) | `894b5cee` |

At 17:39:08Z both `runtime02/state01.json` read RUNNING, configuration parsed, 80 cache loads, no rejection, no recording failure. The 48 h cap ends at about 2026-11-03T17:38Z. Progress is sampled every 5 s into `/data/ycfeng/tmp/d31_accept05/observer_rate06.jsonl` (sampler runs in this sandbox). Host PIDs cannot be checked from this sandbox.

### Attempt 06 result: H200_64 FAILED at the first PIECEWISE decode group

`observer_terminal06.json`: `actual_exit_code=1` at 19:35:38.8Z. Construction took about 6,770 s (17:38:12 to about 19:31:00). The run then priced 11 forward groups before the rejection: 26,016 position calls and 237,776 operator calls, asking only 3,962 different questions. Copies: `attempt06/h200_64_exception06.txt`, `attempt06/h200_64_observer_terminal06.json`, `attempt06/h200_64_source_forwards.jsonl.gz`, `attempt06/h200_64_decode_inputs.json.gz`.

Rejected call: DECODE forward group 4, layer 3, EP rank 0, `ValueError: Step curve DP graph mode differs from the immutable source` raised at `step5_moe_curves.py:144`. The source forward has 4 lanes x 16 physical rows, graph mode `PIECEWISE` on every lane, 64 gathered rows. Lane 0 holds one request with query length 16 and context 6128; lanes 1-3 are padding.

Cause (observed in code, frozen source `604385e0`):

1. With measured NIXL, D receives the 6128-token complete-page prefix and recomputes the 16-token prompt tail. The native accounting in `progress.md` gives the same split: P 24 x 6128 and D 24 x (16 + 1023).
2. A 16-token query is not a uniform decode step, so `forward_start_agreement.py:31-43` resolves it to `PIECEWISE`, and the DP group takes the lowest mode of its lanes.
3. `ep_wave_inputs.py:109-115` sets `DPForwardShape.cuda_graph=True` for any mode other than `NONE`, because vLLM pads every DP rank whenever the step runs a CUDA graph. `step5.py:40-44` likewise maps both `piecewise` and `full` to one graph measurement family.
4. `step5_moe_curves.py:143` instead requires `cuda_graph == (graph_mode == "FULL")`. For `PIECEWISE` this is `True != False`, so every PIECEWISE group is rejected. `_validate_step5_curve_dispatch` (lines 128-135) uses the same FULL-only rule for its mode set.
5. The only unit test of this check (`tests/unit/test_step5_moe_curves_runtime.py:325-328`) builds FULL sources only. Earlier position runs never got past their first PREFILL group, so attempt 06 is the first run that reached a PIECEWISE group.

Inference: every request's first D step creates such a group, so the frozen source cannot finish a position-priced run of either case. H200_32 attempt 06 is expected to fail the same way at its first real D step. The balanced runner is not affected: the routing source, and with it this check, exists only for source-based policies (`layer_workload.py:59-68`).

Coverage audit, output `coverage_audit/h200_64_terminal06/` (command in `progress.md`): **FAIL, no coverage claim**, as expected for a rejected run. Input errors: none. Failed strict checks: `external_exit_zero`, `status_complete`, `runtime_complete`, `request_identity_verified`, `no_first_rejection`. Construction, identity, no cache miss, no fit and no recording failure all pass. Retained prefix: 11 groups, 3,962 unique successful queries, 0 unmatched demands, 0 identity failures. Cache: 318/318 loads reconcile; 183/183 files unchanged. Historical keys: 5 reached-success, 24 not-reached.

### Profiling run (option B step 1): same failure, hot spots measured

`/data/ycfeng/tmp/d31_profile06/profile_position06.py 40` on the frozen source with a SHA-checked copy of the H200_64 cache. It refused any fit. It ended `FAILED` in the run phase at the same call (DECODE group 4) after 11 groups, so it independently reproduces the rejection. Both `.pstats` files were written. Retained: `attempt06/profile06/` (scripts, `profile_state.json`, `analysis06.txt`). The `.pstats` files stay in `/data/ycfeng/tmp/d31_profile06/`.

| Phase | Wall time (with cProfile) | Largest costs |
| --- | --- | --- |
| Construction | 7,678 s (6,770 s without the profiler) | `pandas.read_csv`, 207 calls, 6,427 s (84%): gzip decompression 1,922 s, CRC 768 s, parsing 3,235 s. The calls come from `profiling_dataframe_loaders` (63 calls, 2,754 s), `moe_dataset_training` (58, 2,820 s) and `layer_contract_resolution` (18, 794 s), so the same MoE tables are read and decompressed many times. |
| Run, 11 groups | 462 s | `_step5_curve_operator_times` 348 s. JSON work: `json.loads` 4.73 M calls, 141 s, and `json` encoding 47 s, about 41% of the run. Most of it is `_get_family_model` (`prediction_model_registry.py:407-409`), which parses every candidate key again on each call (114 s), and `_native_measurement_binding`. `_step5_native_expert_models` takes 82 s over 26,016 calls. `_predict_step5_ffn_operator` takes 225 s over 237,776 calls, although only 3,962 questions are distinct. |

Observed rate without the profiler: 88 position calls per second (11.3 ms each). A group has 2,816 calls (88 MoE layers x 32 EP ranks), so about 32 s per group. While P still holds requests, each decode step also brings one PREFILL dummy group, so about 65 s per decode step.

Inference: about 3,120 decode steps gives roughly 30-56 h for H200_64 on the current code, near or above the 48 h cap, even with the PIECEWISE check corrected.

### Attempt 06 result: H200_32 FAILED at the same check

Observer exit 1 at 2026-11-01T20:12:18Z (`attempt06/h200_32_observer_terminal06.json`). State `FAILED`
(`attempt06/h200_32_state06.json`): Simulator initialization complete, 386 cache loads, 0 fits,
11 forward groups, 13,024 position calls, 119,034 operator calls, 4,223 unique successful queries,
`observation_verified=true`. Rejection, as predicted: DECODE group 4, layer 3, EP rank 0,
`Step curve DP graph mode differs from the immutable source` (`step5_moe_curves.py:144`); source
lanes `PIECEWISE`/`PIECEWISE`, 16 physical rows each, 16 live rows, all 22 local counts 0.
Retained: `attempt06/h200_32_exception06.txt`, `h200_32_state06.json`, `h200_32_source_forwards.jsonl.gz`
and `h200_32_decode_inputs.json.gz`.

Coverage audit, output `coverage_audit/h200_32_terminal06/` (command in `progress.md`): **FAIL, no
coverage claim**. Input errors: none. Failed strict checks: `external_exit_zero`, `status_complete`,
`runtime_complete`, `request_identity_verified`, `no_first_rejection`. Cache: 386/386 loads
reconcile; no file added, changed or removed. Historical keys: 7 reached-success, 22 not-reached.

## Coverage audit tool review: ACCEPTED

Inspected: all of `position_coverage_audit.py`, `position_coverage_support.py` and `test_position_coverage_audit.py`, plus Codex report `coverage_audit/codex-implement-982150b4-dd01-46a3-85ee-9d3d39383dd6/implementation.md`. Reviewer: lead agent.

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Regression tests rerun from the frozen source | All pass, source stays clean | 18 passed in 85.21 s, exit 0, `git status` empty | PASS |
| Real command parsing | H32 DP 2, TP 8, EP 16; H64 DP 4, TP 8, EP 32 | Same, for both PREFILL and DECODE predictors | PASS |
| Retained H64 prefix | FAIL with no claim | FAIL; 44 rows, 43 unique successes, 1 rejection, 1 reached-reject, 28 not-reached | PASS |
| Reconstructed demands against real retained MoE queries | Equal features, ordered counts, width, method, operator and layer | 3 of 4 equal, including the full `moe_grouped_gemm` feature vector; 0 reconstruction errors | PASS with 1 explained difference |

The explained difference is `moe_gating_linear`. The retained row has only `num_tokens` because it came from candidate `77b1cbac`. Commit `b0698bbd` then added `live_routing_token_count` to every source-local query, which is what frozen source `604385e0` and the audit both build. This is a source generation difference, not an audit defect. Script: `coverage_audit/reconstruction_control05.py`; output: `coverage_audit/reconstruction_control05.txt` (exit 1 because of that row).

Limit: the control covers 4 real PREFILL rows of layer 3 only. Layers 88-90, DECODE and later source shapes have no real retained rows, so the terminal audits are their first real test. An unmatched demand there must be diagnosed before it is read as a coverage failure.
