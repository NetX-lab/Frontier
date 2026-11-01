# D31.11 current-cache normal initializer acceptance

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Accept H200_64 normal initialization and start its observer once; H200_32 still running. |
| 2026-11-01 | Accept H200_32 normal initialization and start its observer once. |
| 2026-11-01 | Accept the coverage audit tool after source review, the regression test rerun and a control against real retained queries. |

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

H200_64 observer started once at 2026-11-01T14:35:33Z through `start_observer05.py`, with unchanged SHA `e57b34fd...64f5`, 7200 s, 30 GiB and single-thread BLAS/OMP. Receipts: `h200_64/observer_start05.json`, `cache_sha_before_observer05.json`; the terminal result will be `observer_terminal05.json`. Not yet terminal. H200_32 normal initialization is still running and not accepted.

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
