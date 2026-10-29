# D31 item5 queue diagnostic — execution record (scratch)

Scratch root: /data/ycfeng/tmp/d31_item5_queue_20261029/scratch
Cloud run dir: /mnt/ws-jfs/ycfeng/frontier/step5_comm/d31_h200_dp4_queue_b16_20261029a
(worker path /mnt/codesign-exp/ycfeng/frontier/step5_comm/d31_h200_dp4_queue_b16_20261029a)

## Preflight (supplied script, CPU receipts accepted)

- `timeout 60s $STEPMIND_PYTHON .../platform_preflight.py` -> scratch/preflight.json
  status PASS, duplicate_task_jobs [], personal_nonterminal_count 3, new_task_gpus 32,
  session_gpu_cap 64, observed 2026-10-29T13:11:06Z.
- Fresh cloud output dir read-only ssh test: ABSENT (scratch/cloud_dir_check.txt).

## Submission

- Launcher: task_memory/step5_comm/d31_item5_queue01/submit_with_env.sh (one-shot, owns marker).
- Deviation: direct exec failed `Permission denied` (file mode 0644, no marker created, no
  platform call). Launched once via `bash <script>` under setsid/nohup; launcher PID 4100306,
  python child 4100322 (scratch/launcher.pid, scratch/launcher.log).
- Job: exp-1029-211126-168000, creator i-fengyicheng, quotagroup step_main, preemptible no,
  queue step-main-default. 4 replicas x 8 GPU = 32 GPU, cpu 32, memory 125Gi,
  custom_resources mellanox.com/mlnx_rdma:1 + rdma/mlnx_shared:8.
- Image: hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee
  (pinned, matches sequence.json).
- Mount: 100.96.128.195:/data/ycfeng/Frontier/.worktrees/step5-d31-queue-8134b79 -> same path.
- Submission marker: task_memory/step5_comm/d31_item5_queue01/submission_attempt.json (single).
- Launcher log ends: `JOB_ID exp-1029-211126-168000 FINAL_STATUS succeeded`; launcher process gone.

## Terminal

Succeeded, finishTime 2026-10-29T13:14:04Z, taskStatuses.default.succeeded 4.
All four replicas Succeeded (ips 10.204.13.90, 10.204.8.50, 10.204.10.11, 10.204.18.10).

## Artifacts (retrieved to scratch/artifacts)

collectives/measurements.jsonl, collectives/queued_diagnostics.jsonl, collectives/plan.json,
job.json, result.json, transport.json, node_{0..3}/{collective_exit,image_source,manifest,
source_integrity,transport_snapshot}.json. Large rank*.trace.json (288 files) and worker.log
stay in cloud. Hashes: scratch/artifacts_sha256.txt.

## Counts

- measurements.jsonl: 9 rows = before5 x3 (passes 0-2), single1 x3, after5 x3; each row 32
  ranks x 30 numeric call_us values (960/row), no nulls. Median call_us per row:
  before5 136.73/136.59/137.13, single1 180.75/179.79/177.82, after5 136.41/137.45/136.68 us.
- queued_diagnostics.jsonl: 9 records, 32 ranks each, 3 samples per rank = 864 samples,
  skipped 0, errors 0.
- plan.json: runtime present (torch 2.13.0+cu130, vllm 0.1.dev22912+g8224bb82f,
  nccl 2.29.7, sleep_cycles_per_us 1976.56, 32 per_rank_runtime entries, 0 rank errors).
- result.json: execution_completed true, 4 node exits all returncode 0; advisories
  source_integrity/manifest/transport_snapshot/image_source PASS, transport_logs UNVERIFIED.
- No kernels.jsonl, no price CSV (absent).

## Hardware / source

node hosts gpu-h200-0079/0504/0700/0882.lgcm.sh.istep.fun, 8x NVIDIA H200 each,
driver 570.124.06, python 3.12.3, hardware_matches true, manifest status PASS on all 4.
source_commit 8134b796d865da068206c961953d1e4b1cb9926e, 210 source hashes,
source_integrity PASS on all 4. Platform link type RoCE; 8 NET/Stepfun-IB rails 0..7.

## Transport facts (raw logs, bounded grep)

- Data channels use `NET/Stepfun-IB/<rail>/GDRDMA`; 24 distinct NCCL channels per rank.
- `NET/Socket` and case-sensitive `Socket` data-channel lines: 0. Lowercase `socket` hits
  are only `NCCL_SOCKET_IFNAME set to bond0` and `/dev/shm` fallback notices.
- Worker-side parser (transport.json) reports rdma/gdrdma/socket channels 0 because it
  matches only `NET/IB`; unchanged, so transport_logs stays UNVERIFIED.
- Tracebacks 0, profiler_error 0, skipped 0 in all four worker.log tails.
