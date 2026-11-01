# Options for a complete position-priced run

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | First version, after both observers ended with exit 124. |
| 2026-11-01 | YC adopted option A and step 1 of option B. |
| 2026-11-01 | Attempt 06 on H200_64 and the profile both failed at the first PIECEWISE decode group; added the new decision. |

Status: **YC adopted option A and step 1 of option B on 2026-11-01. Option A cannot finish on the frozen source; see "Decision after attempt 06" below.** Steps 2-3 of B and any early stop of A still need their own decision. Implementation and launch are recorded in `test_report_2026-11-01_normal_acceptance05.md`, section "Attempt 06".

## Observed facts

- Both observers hit the 7200 s cap. H200_64 needed about 6446 s to build the Simulator, then ran 5 forward groups. H200_32 had not finished building it after 7200 s. Details are in `test_report_2026-11-01_normal_acceptance05.md`.
- H200_64 pricing rate: 75-140 position calls per second, about 30 s per forward group, measured over only 95 s. One H200_64 group makes 91 layers x 32 EP ranks = 2912 position calls, each with about 9 MoE operator calls. The 77,616 operator calls asked only 2284 different questions, so each answer was computed about 34 times on average.
- Leaf predictions already reuse answers through a per-feature runtime cache (`sklearn_execution_time_predictor.py:4958`). The exact-lookup tables are small, at most 129 keys, and each comparison takes at most 42 µs (`/data/ycfeng/tmp/d31_accept05/exact_cost.py`). So most of the roughly 11 ms per position call goes to Python work around the leaf predictions: model and binding lookup, validation, communication and attention pricing, and building result objects. **This has not been profiled.**
- Run length: in the old balanced `w01_q2` runs, decode was active for about 177 s of simulated time, with median TPOT 56.6 ms (H200_64) and 52.9 ms (H200_32). That gives about 3,120 and 3,310 decode steps. PREFILL forward groups come on top: the H200_64 prefix had 3 PREFILL and 2 DECODE groups.
- The frozen observer cannot be run again in place. Its output directory `runtime01` already exists and is opened in exclusive mode. `command.json` contains the absolute cache path, so moving to a new root would change a hashed input. Any new run needs a new entry file that writes to a new output directory. The audit tool is fixed to `runtime01` and the `05` receipt names, so it needs a small parameter.
- This Claude Code session runs inside `bwrap --die-with-parent`, which was started at about 14:30Z. Processes started from here end when the session ends, so a run of one to two days started here could be lost.

## Estimate (inference)

- H200_64: at least 3,120 groups x about 30 s, so at least 26 hours, plus about 1.8 hours of construction.
- H200_32: 1456 position calls per group (91 x 16), so perhaps about half the cost per group. That gives at least about 13 hours, plus at least about 2.4 hours of construction.
- The per-group rate comes from 95 s of data, and the PREFILL group count is unknown, so either run could take much longer.

## Options

### A. Long run on the frozen source

- New entry `observe_runtime02.py`: a copy of `observe_runtime01.py` whose only change is the output directory `runtime02`.
- New start script with `timeout -s INT -k 900s 48h`. The interrupt lets the observer's `finally` block run, so the input exports are written even if the cap is reached.
- The audit tool gets a parameter that chooses the attempt's output directory and receipt names. Run the existing tests again after that change.
- Start both cases in parallel. Each observer used 4.6 GB of resident memory, and the host has 64 cores and 104 GB available.
- Start from a host terminal in `tmux`, outside this sandbox, using a command I prepare. I then monitor the output files from here.
- Result: coverage evidence for the frozen source `604385e0` itself, with no further source verification needed. Wall time is about 28-30 hours for H200_64 if the measured rate holds; there is no reliable upper bound. Clean G/E does not get faster.

### B. Speed up position pricing first

1. One profiling run on the frozen source, with no coverage claim: `cProfile`, stopped after about 50 forward groups, using about 2-2.5 hours of CPU, mostly construction. It shows where the 11 ms per position call goes.
2. If the profile shows a large repeated cost, Codex reuses repeated position prices. This is the deferred item "cache lane predictions with identical workloads", recorded on 2026-10-26. If construction also dominates, Codex reuses the raw CSV tables during construction. The acceptance condition is identical prices: clean 77/77 fidelity, 519/519 cache-name equality and the full test suite.
3. Freeze a new source, check normal initialization again (the seeds stay valid if cache names do not change), then run the observer with a cap derived from the new rate.

- Cost: about one day before the observer run, and the size of the gain is unknown until step 1.
- Benefit: it also shortens clean G/E. The balanced runs already take 13,000-18,000 s, and if G/E switches to `position_cyclic` after the routing review, each G/E run would cost as much as this observer.

## Recommendation

**Start A for both cases and step 1 of B now, in parallel.**

- A secures the frozen-source evidence with almost no new code.
- The profile shows whether B is worth doing before clean G/E.
- Decide B steps 2-3 after the profile.
- If a verified faster source finishes first, stopping A is a separate decision.

## Approvals needed

1. A: the new entry, the start script, the 48-hour cap with an interrupt, both cases, launched from a host terminal.
2. B step 1: one profiling run with no coverage claim.
3. B steps 2-3: these come later and need their own approval, because they change the frozen source.

## Decision after attempt 06

### Observed facts

- H200_64 attempt 06 and the profiling run both stopped at the same call: the first DECODE group whose lanes run `PIECEWISE`, after 11 groups. Cause and evidence: `test_report_2026-11-01_normal_acceptance05.md`, section "Attempt 06 result".
- The rejection is a consistency defect in the frozen source. `step5_moe_curves.py:143` counts only `FULL` as a CUDA graph step, while the DP shape (`ep_wave_inputs.py:109-115`) and the measurement family table (`step5.py:40-44`) count `PIECEWISE` as one too. Every request's first D step (the 16-token prompt tail after NIXL) creates such a group, so no position-priced run of either case can finish on `604385e0`.
- The balanced runner does not reach this check.
- Profile: construction is 84% repeated reads of the same gzip CSV tables (6,427 s of 7,678 s). The run phase is about 41% repeated JSON parsing of constant registry keys. 237,776 operator calls asked only 3,962 different questions.
- Rate without the profiler: about 32 s per group, about 65 s per decode step while P still holds requests. Estimate (inference): 30-56 h for H200_64 even with the check corrected.
- H200_32 attempt 06 is still building its Simulator. It is expected to fail the same way at its first real D step.

### Options

**C1 (recommended). One new source with the check fix and the speed-ups, then one observer run per case.**

1. Fix the check. `step5_moe_curves.py:143` compares the DP flag with `graph_mode != "NONE"`, and the mode set at lines 128-135 includes the graph mode whenever the policy has any graph mode. Add a PIECEWISE case to `tests/unit/test_step5_moe_curves_runtime.py`.
2. Speed-ups that must not change any price:
   - parse registry keys once, not on every call;
   - reuse the per-group native expert model selection;
   - reuse repeated position prices (the deferred item "cache lane predictions with identical workloads");
   - read each profiling CSV once during construction.
3. Acceptance: identical prices, meaning clean 77/77 fidelity, 519/519 cache-name equality and the full test suite; new unit test PASS; review through `codex-review`.
4. Freeze the new source, check normal initialization again (the seeds stay valid if the cache names do not change), then start one observer per case from a host terminal, with a cap based on the new measured rate.

Implementation is delegated to Codex. Cost: about one day before the observer run. It also shortens clean G/E.

**C2. Check fix only, new frozen source, observer with the 48 h cap.**

Smallest source change. H200_64 likely needs 30-56 h, so the run may reach the cap without a complete schedule. Clean G/E is not faster.

**C3. Stop the position work and keep only balanced G/E.**

Balanced runs are not affected. But the routing review has no position-priced evidence, so the routing question stays open.

### About the running H200_32 attempt 06

It is CPU-only on the host and costs no GPU. Recommendation: let it run. It gives the first complete H200_32 construction time (attempt 05 hit 7200 s first) and checks independently whether the E case fails the same way. Stopping it early is YC's decision.

### Approvals needed

1. Choose C1, C2 or C3. C1 and C2 change the frozen source and need a new frozen source.
2. Keep or stop H200_32 attempt 06.
