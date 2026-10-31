# D31 Item 2b direct RJob submission — 2026-10-31

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Verify once-only local submission and exact platform identities for eight existing packages. |

Eight existing packages were submitted from kun-workspace-vgen2 in the current Codex session. All job/task identities pass creator=i-fengyicheng, H200 positiveTags, step_main quota, preemptible=no, one replica/one GPU and pinned f037d958 image checks. Every NFS source and target is its existing frozen stage. Current workspace service resolves100.96.128.195, matching actual filestore annotations. All eight launchers remain alive; platform/replicas are Starting at the retained 2026-10-31T04:04:01Z snapshot. Worker devices, native CSVs and terminal outcomes remain unverified.

| Package | Exact job | Last phase | Launcher PID |
| --- | --- | --- | ---: |
| l2_linear_prefill | `exp-1031-120144-097581` | Starting | 1352259 |
| l2_linear_decode | `exp-1031-120143-934159` | Starting | 1352261 |
| h20032_moe_prefill_cuda_event | `exp-1031-120144-133888` | Starting | 1352263 |
| h20032_moe_prefill_kernel_only | `exp-1031-120143-860024` | Starting | 1352265 |
| h20032_moe_decode_kernel_only | `exp-1031-120144-070196` | Starting | 1352269 |
| h20064_moe_prefill_cuda_event | `exp-1031-120144-100346` | Starting | 1352274 |
| h20064_moe_prefill_kernel_only | `exp-1031-120144-000904` | Starting | 1352282 |
| h20064_moe_decode_kernel_only | `exp-1031-120144-176857` | Starting | 1352292 |

Resources: eight total non-preemptible H200 GPUs, each8 CPUs/32GB, within the explicit64 cap. Worker timeout14400s. No Pi tool or login, remote submission, stop or retry was used.

Exact launch command from step5-preview:

```bash
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -v 25165824
python3 -u -B /data/ycfeng/tmp/d31_direct_profiling_20261031_01/launch_packages01.py
```

The supervisor starts each package's existing `bash <stage>/submit_with_env.sh` with cwd=<stage>; each wrapper uses local StepMind Python3.10.6 and brainpp2.8.6, personal credentials and RJobBackend. It records initial submission immediately, then exact Job Create names, preserving local launcher lifetime. Tool session58068 owns the supervisor. Per-package ops/submission.json and live submission_state01.json are the resume authority; no new submission when either exists.

Exact inspection, after loading the existing private stepmind_env.sh without printing it:

```bash
export STEPMIND_BACKEND=rjob PYTHONPATH=/data/ycfeng/steptron PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -v 25165824
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python -B /data/ycfeng/tmp/d31_direct_profiling_20261031_01/inspect_snapshot01.py
```

Expected8 distinct package jobs, exact creator/image/resource/mount identities and live launchers. Actual8/8 pass. The initial preflight reader compared exact EXP_ID values; actual StepMind appends a five-character suffix. A focused postsubmission read matches the complete run ID prefix across292 personal records: each of8 packages has exactly1 job. This corrects the original reader's limitation; it causes no additional submission. No duplicate jobs are present.

A single dependent collector runs in tool session10029 with ulimit-v31457280. It waits for successful launcher and Succeeded platform status, copies only native CSVs from exact personal OSS paths via SSH/SCP, verifies cloud/local SHA256 and expected row counts, and invokes the existing MoE analysis once per new package with expected20 samples, max-CV0.05 and four training jobs. Each analysis has timeout7200s and uses clean16d83e79 with the original H200 predictor options. Analysis is sequential to avoid concurrent large fitting memory. Raw traces remain in cloud. Auxiliary collection/analysis errors mark results unverified and never stop any GPU job. It neither publishes prices nor changes routing. Entry scripts and frozen commands are retained in this evidence directory.

This milestone verifies submission and platform identity only. Actual measurement/sample/count/CV/held-out admission, position schedule, routing and G/E remain pending. Keep cadence off, B unchanged, queue2, D31.10 and finite BF16 active error12.6176%; 77/77 and519/519 are reused because no core change occurred.
