# D31 Item 2b: scheduler source geometry correction

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Record the corrected H20064 runtime result: the scheduler correction holds; the run stops at the known idle-lane source key. |
| 2026-11-01 | Fresh fidelity passes 77/77 with matching 519-file inventories; consume reviews and exact H20032 diagnosis. |
| 2026-11-01 | Record actual DP4 failure, accepted design, source regression, ordinary review and pending clean fidelity. |

## Result and scope

The original H20064 Simulator initialized successfully on `cabcff41`, then rejected its first PREFILL MoE source wave because the scheduler called the prediction-scope validator without a selected coverage declaration. That defaulted to physical_point and incorrectly rejected the admitted DP4/EP32 geometry. The correction changes only the import and call in `frontier/scheduler/utils/layer_workload.py` to the existing geometry validator. Actual role/family prediction coverage, physical_point/dummy DP2 restrictions and per-query source/count/domain checks retain their existing owners. No pricing formula, model feature/cache key, input schema, E2E runner default or gate rule changes.

The regression now builds actual request-owner Batch and DummyForwardBatch sources, binds the forward shape and calls the scheduler materializer before both real P/D predictor interfaces. DP2/DP4 and active, empty-local and all-dummy source cases are exercised. The existing dummy predictor constructor regression now also verifies the DP4 physical_point rejection.

Source baseline: `40c7d6a5e454066cccc2e9d42a6b146276529241` (Frontier/test/data/example content equals `cabcff41`). Clean candidate: `/data/ycfeng/Frontier/.worktrees/step5-d31-scheduler-geometry-20261101`, `77b1cbac0cfe79094c872e7f8d95d3598f381305`. Required fresh fidelity is complete; main integration is commit89eb7307. Diff and exact source SHAs: `evidence/d31_scheduler_geometry_20261101_01/review_diff01.patch` and `commands01.json`.

## Validation

| Check | Passing condition | Observed result | Status |
| --- | --- | --- | --- |
| Old-core actual scheduler regression | DP4 must reproduce the observed scope ValueError; DP2 stays executable | DP4 exact failure; DP2 PASS;1 failed,1 passed in69.84s | PASS for reproduction |
| Corrected affected regressions | All selected regressions pass; existing skip retained |79 passed,1 skipped in115.48s;0 failures | PASS |
| Ordinary design review | Minimal scope and retained coverage ownership | Feynman ACCEPTED;0 blocking findings;P3 timestamp precision corrected | PASS |
| Ordinary Standards review | Documented standards and actionable smells | Beauvoir PASS;0 violations/0 actionable smells | PASS |
| Ordinary Spec review | Approved behavior, scope and coverage guards | Feynman PASS;0 actionable findings | PASS |
| Fresh clean default fidelity |77/77 identical, matching cache names, no missing/evidence/provenance failures | 77/77 identical;519/519 cache names;complete comparison and clean cache true;all missing/provenance/failure lists empty;actual tool56031 exit0 consumed | PASS |

### Exact commands and environment

Runtime interpreter: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python3.10.6. Workdir: `/data/ycfeng/Frontier/.worktrees/step5-preview`. Both runs use `ulimit -Sv31457280`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH` equal to workdir, one OPENBLAS/OMP/MKL/NUMEXPR thread, disabled W&B and `/data/ycfeng/tmp` scratch.

```bash
timeout 600s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest tests/unit/test_step5_moe_curves_runtime.py -q --basetemp /data/ycfeng/tmp/d31_pytest/scheduler_geometry_red01 -p no:cacheprovider -p no:logging

timeout 900s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m pytest tests/unit/test_step5_moe_curves_runtime.py tests/unit/test_moe_position_routing.py tests/unit/test_moe_prediction_coverage.py tests/unit/test_moe_operator_curves.py tests/unit/test_moe_ep_workload_materializer.py -q --basetemp /data/ycfeng/tmp/d31_pytest/scheduler_geometry_green01 -p no:cacheprovider -p no:logging

bash /data/ycfeng/tmp/d31_scheduler_geometry_20261101_01/run_fidelity01.sh
```

The exact fidelity run/compare commands and environment are retained in `evidence/d31_scheduler_geometry_20261101_01/run_fidelity01.sh`. Fidelity interpreter: `/data/ycfeng/envs/frontier-py310/bin/python`, Python3.10.6, sklearn1.7.2, numpy2.2.6, pandas2.3.3, scipy1.15.3. Both candidate and saved baseline use this environment. The candidate is clean before the fresh77-case run and uses `--clean-cache`; the comparator reads the saved `/data/ycfeng/tmp/d31_gate_physical_fidelity_20261031_01/candidate01` baseline. Existing collective-sim Python dependency is linked to the same retained main dependency; backend source is unchanged.

## Original terminal evidence and limits

H20064 observer finished marker: November1,05:16:43.652620HKT; launcher records actual exit1 at05:16:45.283945HKT. No separate constructor-return timestamp exists.318 matching cache-load calls,84 successful CUDA_EVENT calls/34 unique PREFILL ordinary queries, no fitting,source forward or position call. `first_rejection=null` is a position-wrapper boundary and does not erase the scheduler exception. Packet: `evidence/d31_init_recovery_20261101_01/runtime_complete01/h200_64/` (12 copied files/110395 bytes). The independent result review accepts only terminal interpretation.

H20032 observer finished marker: November1,05:31:36.395074HKT; launcher records exit1 at05:31:36.826238HKT.382 cache-load calls,0operator/source/position calls, no fitting and no completed Simulator constructor. Actual error: `Step curve binding lacks paired source operator moe_gating_linear`, from `_validate_step5_curve_source_models()`. Packet: `evidence/d31_init_recovery_20261101_01/runtime_complete01/h200_32/` (12 copied files/114301 bytes). Tool58151 exit1 is consumed and its three original PIDs are absent. This separate reached source-binding failure is being diagnosed using retained metadata; this correction does not relax its guard.

Both accepted normal manager results and full exact caches remain protected; neither normal initializer, finite evaluation, support query/review, old observer or prior diagnostic is restarted. Source/full-position coverage, routing admission and new clean G/E are still absent. All19/10 missing profiling keys, whole-frame/CV exclusions,PREFILL/source96/L2 and BF16live11 limits remain. D31.10 still prohibits whole-step prediction tables. The best admitted-config G/E readings remainw01_q2: G8/14 at10%, E14/14,max5.36% exploratory.

## Storage and next action

Parallel exact-root red-fixture cleanup is complete after log and active-reader checks:156348416 allocated bytes removed, no cloud upload. Receipt: `evidence/d31_scheduler_geometry_20261101_01/cleanup_red01.json`. The retained failure log and source diff reproduce the disposable fixtures. Active production inputs/caches, both terminal packets and fresh fidelity are preserved.

Clean fidelity and ordinary reviews are complete. Integrate the verified source commit, then use the original complete H20064 cache with the unchanged observer in a new output generation. In parallel identify the exact H20032 paired-source binding. Consume only reached query gaps; complete compatible inputs and actual position coverage precede routing review and cleanG/E. Conditional masked-source diagnostics remain unreleased without actual need.

The green fixtures also released303767552 allocated bytes, for460115968 bytes total. Receipt: `evidence/d31_scheduler_geometry_20261101_01/cleanup_green01.json`. Fresh fidelity comparison, both manifests, candidate results and log are retained in `fidelity_complete01/`. H20032 precise source-input diagnosis is retained alongside them; both gating lanes exceed5% CV and remain excluded. No new runtime or cleanG/E result is claimed by this report.

Staged source and maintained documents pass `git diff --cached --check`. The unmodified raw pytest log and raw review patch contain original trailing whitespace, so the all-artifact whitespace check reports those evidence lines; raw `.log`/`.patch` bytes are preserved and excluded from the source/document formatting check. No runtime or test failure is hidden.

The corrected H20064 actual runtime started once at2026-10-31T22:16:15Z /November1 06:16:15HKT, tool20575/PID2082454, clean candidate77b1cbac and the original completed exact cache. Startup receipt: `evidence/d31_scheduler_geometry_20261101_01/runtime_started01/launch_receipt01.json`. The process has one thread and an actual32212254720-byte address-space cap. Its terminal outcome is pending; startup does not establish position coverage or clean calibration.

## Corrected H20064 runtime result

The corrected run on clean `77b1cbac` ended with exit 1 at 2026-11-01T00:07:16Z (08:07:16 HKT). The constructor finished with the same 318 cache loads as the accepted normal run and no fitting. The scheduler correction holds in the real DP4/EP32 run: the first PREFILL forward group passed source materialization and ran 8 lane-0 position calls and 156 CUDA_EVENT operator calls (43 unique queries). The run stopped at a different, expected blocker: EP rank 8 (source lane 1, physical/live rows 1/0, gathered width 6131, group 3-87) has no exact measured key for `moe_gating_linear` under CUDA_EVENT. That key was already listed among the 10 H20064 missing keys. Terminal packet and receipt: `evidence/d31_scheduler_geometry_20261101_01/runtime_complete01/`. No coverage, routing admission, price or G/E result is claimed.
