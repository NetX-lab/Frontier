# D31.11a native package preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Both jobs and replicas succeed;324 CSV cells/6480 paired samples/retained traces pass checks; numerical qualification remains open. |
| 2026-11-01 | Both unchanged-stager recoveries PASS: 324 cells, four dry runs; two authorized personal 1-H200 jobs created with verified local mounts. |
| 2026-11-01 | Both first builds fail on initialized gitlink verification; retry unchanged stager in same604 stock packaging layout/fresh02 roots. Preserve first failures. |
| 2026-11-01 | Source gate completes on clean604385e0/exact main083f1ac1; bind preparation to the verified worktree. Stages/jobs are not yet executed. |
| 2026-11-01 | Prepare existing stager commands; do not execute until P2 and qualification source acceptance completes. |

## State and scope

**BOTH GPU JOBS SUCCEEDED; NATIVE RECEIPTS PASS.** Source gate: P1/P2 repaired and analyzer-confirmed, corrected qualification Spec PASS, fresh345 PASS/36 SKIP, clean77/77 numerical cases and519/519 cache names, comparator0. Clean source604385e0 and main083f1ac1 have the same21 owned blobs. Both unchanged-stager packages pass build/verify/four producer dry runs, then run on two personal,nonpreemptible H200 jobs with exact local NFS and frozen image. Jobs and replicas Succeeded, launchers0;324 CSV cells/6480 paired samples/allapplicable sixstats and kernel counts pass. All324 rawtraces remainpersonal cloud and are SHA-indexed. CPUcandidate numerical qualification, actualpositioncoverage,routing/G-E remainopen. See `test_report_2026-11-01_d31_11a_native_packages.md` and `gpu_ops02/`.

After source acceptance, bind `REPO` to a clean worktree at the accepted committed revision. Use a fresh `ROOT`, with no pre-existing stage or cloud destination. Record command/commit/environment/start/end/exit receipts and each resulting manifest SHA256 before submission.

```bash
REPO=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package
ROOT=/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02
PY=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
PUB=/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication
DEP=/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site
INPUT32=/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/prefill_cuda_event/stage/profile_artifacts
INPUT64=/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01/stages/h20064_prefill_cuda_event_source_followup_20261031_01/stage/profile_artifacts
cd "$REPO"
ulimit -Sv 31457280
export PYTHONPATH="$REPO" TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export STEP5_POSITION_CYCLIC_IMAGE=hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee
timeout 240s "$PY" -u -B tests/integration/step5_pd/moe_curve_stage.py build --case h200_32 --role PREFILL --methods cuda_event --train-inputs "$INPUT32/moe_inputs_train.json" --heldout-inputs "$INPUT32/moe_inputs_heldout.json" --profile-plan "$REPO/frontier/profiling/step5/h200_profile_plan.json" --image-publication "$PUB" --dependency-site "$DEP" --run-id item2b_h20032_prefill_device_activity_20261101_02 --output-dir "$ROOT/h200_32"
timeout 300s "$PY" -u -B tests/integration/step5_pd/moe_curve_stage.py verify --stage "$ROOT/h200_32/stage" --output-dir "$ROOT/h200_32_verification"
timeout 240s "$PY" -u -B tests/integration/step5_pd/moe_curve_stage.py build --case h200_64 --role PREFILL --methods cuda_event --train-inputs "$INPUT64/moe_inputs_train.json" --heldout-inputs "$INPUT64/moe_inputs_heldout.json" --profile-plan "$REPO/frontier/profiling/step5/h200_profile_plan.json" --image-publication "$PUB" --dependency-site "$DEP" --run-id item2b_h20064_prefill_device_activity_20261101_02 --output-dir "$ROOT/h200_64"
timeout 300s "$PY" -u -B tests/integration/step5_pd/moe_curve_stage.py verify --stage "$ROOT/h200_64/stage" --output-dir "$ROOT/h200_64_verification"
```

Expected CPU evidence: 36/72 train/heldout cells for H20032, 72/144 for H20064; two actual producer dry runs per package; one H200, step_main, non-preemptible; cloud destinations confined to `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/`; exact original input SHA256 and 53 native-source pins retained. Timeout comes from the existing profile plan, not a new value inferred from historical wall time.

Before submitting, re-read the StepMind handbook, verify personal creator/quota and no duplicate task-owned jobs, and ensure local stage mount plus personal cloud mount. Maintain each existing `submit_with_env.sh` launcher until terminal status. Historical 430.63/270.30 s are cost estimates, not submission success or a new timeout guarantee. Do not substitute the old diagnostic or width-2/4 KERNEL_ONLY values.

Original01 trials used the verification worktree and failed on a copied submodule leaf before manifest publication; their roots/logs stay preserved and were never submitted. Both02 recoveries are GREEN in separate same604 stock packaging layout: 21/21 accepted source SHA256, optional gitlink empty, 7732 payload hashes each, train/heldout36/72 and72/144, four actual producer dry runs. No source/stager/hash/backend changes. The fully materialized verification checkout remains unchanged. Exact manifests and CPU evidence: gpu_preparation_h20032_02.md and gpu_preparation_h20064_02.md; diagnosis: gpu_layout_diagnosis01.md.

Primary direct submission: H20032 exp-1101-171833-007409; H20064 exp-1101-171832-859428. Personal creator i-fengyicheng, preemptible=no, step-main-default, one GPU each and local NFS100.96.128.195 with each exact stage path are verified; both platform snapshots are Starting. Detached supervisor1490537 holds launcher1490570/1490572; stdout is a regular file. Preflight has no duplicate/local submission and personal cloud destinations were absent. The existing D31 receipt-loop recipe supervises unchanged submit_with_env.sh wrappers. Details: gpu_ops02/submission_receipt02.json and the package test report. Keep launchers alive until real terminal notification; do not resubmit queued jobs.

Native acceptance requires all 324 CSV cells, retained cell/trace/sample receipts, 20 paired samples, complete kernel-plus-copy association, exact kernel counts, selected quality under R2 and held-out results. A successful CPU dry run or launcher exit is not numerical admission or actual position coverage. Routing and clean G/E remain later gates.
