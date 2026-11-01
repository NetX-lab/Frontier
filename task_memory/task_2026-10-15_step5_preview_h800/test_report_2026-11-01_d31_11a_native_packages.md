# Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Both terminalstates pass;324 CSV cells,12 local SHA matches,324 retainedtraces and6480 pairedsamples verified. |
| 2026-11-01 | Both workers reach Running, actual NVIDIA H200 is observed, and exact platform image identity matches the frozen digest. |
| 2026-11-01 | Record complete CPU recovery, exact frozen packages, direct personal submissions and initial platform identity/mount checks. |

# D31.11a complete native package preparation and submission

## Outcome and limits

CPU preparation PASS: the unchanged stager verifies 552 copied committed source/config/test files and 7732 complete payload hashes for each package. Four actual producer dry runs cover H20032 train36/heldout72 and H20064 train72/heldout144: 324 planned physical cells. All original input SHA256, exact width6129/6131, EP16/32, split IDs and53 native source pins remain unchanged. Both source and verification are clean604385e0, equivalent to the21 accepted main083f1ac1 blobs. Source acceptance is fresh345 PASS /36 SKIP and clean77/77,519/519,comparator0.

Both authorized jobs and replicas Succeeded, launchers exit0 without retry. Actual NVIDIA H200,exact local NFS,personal creator and frozen image are verified. Complete output retains324 CSV cells and324 rawtraces;12 retrieved files match remoteSHA/bytes;6480 native pairedsamples and allapplicable sixduration statistics/kernel counts pass recomputation. Curve numerical qualification,complete actualpositioncoverage,routing/G-E remainpending.

## CPU commands, environment and evidence

Use the exact existing build/verify commands and complete execution logs in `evidence/d31_idle_source_device_activity_20261101_01/gpu_preparation_h20032_02.md` and `gpu_preparation_h20064_02.md`. Source: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package`; Python `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, 3.10.6, GCC11.3.0; 30GiB virtual-memory limit, one BLAS/OMP thread, no dependency or source change. Actual CPU producer dry runs use Python3.10; staged offline dependencies target the existing Python3.12 image, which still needs live verification.

First01 builds fail before manifest/dryrun on a copied initialized gitlink leaf, exit1/git128. Minimal exact line95 Git call is RED. Separate same604 stock packaging worktree removes no verification dependency and changes no source bytes; both complete02 build/verify paths become GREEN. Failed01 records remain intact and were never submitted. Diagnosis: `gpu_layout_diagnosis01.md`.

| Case | Manifest SHA256 | Cells train/heldout | Dry runs | CPU verdict |
| --- | --- | --- | --- | --- |
| H20032 | f6b68ef6b9ef73d24a90994606d3c8e93508634dd55ec9f12ea2cad098d59cf1 | 36/72 | 2 PASS | PASS |
| H20064 | bd1720ec5e634a263e0f94a2d525237bf15cab6b33879bd903e4eef7eeb1cc65 | 72/144 | 2 PASS | PASS |

Local root: `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02`; each stage is `<root>/h200_32/stage` or `<root>/h200_64/stage`. Canonical image unchanged: `hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`.

## Direct submission and initial platform checks

Primary provider custom performs all platform/auth/SSH operations directly. Read the StepMind runbook and initialize the existing personal environment; keys remain in environment/restricted files, never in these records. Python3.10.6 / brainpp2.8.6 / namespace shai-core. Exact operation sources/commands and filtered receipts: `evidence/d31_idle_source_device_activity_20261101_01/gpu_ops02/`.

1. Primary validates manifest SHA, CPU verification, source, resources and local/cloud descriptors, writes `ready_packages02.json`.
2. Personal read-only SSH confirms expected username, personal mounted directory and absence of both exact output destinations. No cloud writes through SSH.
3. Existing D31 preflight receipt recipe queries personal jobs: no duplicate package or local submission; requested2 within authorized64. A quota snapshot is not reserved capacity or an execution-success proof.
4. Existing direct receipt-loop recipe invokes each unchanged `bash <stage>/submit_with_env.sh` once through local Python RJobBackend. Detached local supervisor1490537 holds launchers1490570/1490572. stdin `/dev/null`; regular-file stdout/stderr; no broken launcher pipe. Actual command is in `launch_supervisor02.json`, no secret values.
5. Existing `job_status04.py` with exact STEPMIND_JOB performs bounded personal API reads. All checks below PASS.

| Case | Actual RJob | Creator | Preemptible | Queue | GPUs | Snapshot |
| --- | --- | --- | --- | --- | --- | --- |
| H20032 | exp-1101-171833-007409 | i-fengyicheng | no | step-main-default | 1 | Starting |
| H20064 | exp-1101-171832-859428 | i-fengyicheng | no | step-main-default | 1 | Starting |

Both actual NFS annotations are `100.96.128.195:<exact local stage>:<same stage>`, verified against current local hostname resolution. Total allocation requested: two H200 GPUs; each existing profile-plan timeout14400 seconds,8 CPU,32GiB; no timeout was inferred from historical duration. Cloud-volume descriptor: `juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp`. Outputs are confined to `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20032_prefill_device_activity_20261101_02` and the corresponding h20064 path. No other cloud directory is accessed.

## Live health observation

The existing `/data/ycfeng/steptron/tests/integration/inspect_stepmind_personal_job.py <exact-job-name>` runs directly in the primary personal environment with timeout60s. It saves bounded replica logs with known credentials and URL credentials redacted. Both jobs and replicas report Running, the exact local NFS mount is unchanged, and `nvidia-smi -L` reports NVIDIA H200 (distinct UUIDs). Logs show native position_cyclic profiling and paired profiler start/stop activity; they do not yet establish all324 retained cells or quality. Missing default fused-MoE tuning JSON warnings are preserved as observed native image behavior, not treated as a new backend/configuration change.

Separate bounded personal `get_namespaced_custom_object` checks compare actual container image lists to the exact frozenf037 digest: 2/2 PASS. Filtered receipt: `gpu_ops02/actual_image_identity02.json`. Selected health logs/GPU lines are retained in that directory; full redacted raw snapshots remain under `/data/ycfeng/tmp`. No full API objects or credentials are archived.

## Terminal and retained native output

The actual exit notification reports both launchers0 (H20032 finished09:25:34Z; H20064 finished09:28:44Z). The same bounded personal inspector confirms both platform phases Succeeded and both replicas SUCCEED. Complete native train/heldout logs show all36/72 and72/144 configurations saved. NCCL destroy_process_group warnings are retained as observations, not a substitute for terminal verification.

Primary-only SSH inventory/hash reads are confined to the two personal `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_h200{32,64}_prefill_device_activity_20261101_02` directories (worker aliases `/mnt/codesign-exp/ycfeng/...`). Rawtraces are not duplicated:108+216=324 retainedtraces are SHA-indexed in `gpu_ops02/cloud_sha25602.json`. FourCSV,fourconfigs andfourworkerlogs are retrieved to local `/data/ycfeng/tmp/.../collected02`; all12 local sizes/SHA256 equal cloud values. CSVrows36+72+72+144=324 PASS.

Exact CPU command: `ulimit -Sv 31457280; PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_prefill_device_activity_20261101_02/verify_native_receipts02.py`. Python3.10.6. Expected324cells/20samples percell/unique retainedtrace percell/no unassociated activity/allapplicable sixduration stats and paired kernelcounts exact. Actual324cells/6480samples PASS; min/max/mean/median/populationstd/count recompute from stored native sampletimes and match at reltol1e-10/abstol1e-12ms. Originalevent samplecount and eachnative kernelcount also match. Script/result retained in `gpu_ops02/`.

Limits: this checks trace references/hashes and native producer receipts, not an independent reparse of every rawtrace or curve numerical qualification. Existing audited producer code supplies kernel-plus-copy association and rejects unassociated work. Two CPUanalysis/export/consumer/candidatefit lines are nowinprogress. No admitted-price/runtime promotion.

## Remaining acceptance

Recompute qualified inputs and heldouts on the selectedpricing basis, then review numericaladmission with analyzer. Complete actualpositioncoverage, routing review and cleanG/E remaindependent on acceptance. Receipt/controlPASS is not numericaladmission; native pricing/runtime flags remainfalse until their own criteria are verified.
