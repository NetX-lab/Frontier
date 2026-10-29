#!/usr/bin/env bash
set -euo pipefail
set +x
export VLLM_MOE_ROUTING_SIMULATION_STRATEGY=position_cyclic
python3 /data/ycfeng/Frontier/.worktrees/step5-d31-queue-8134b79/task_memory/step5_comm/d31_item5_queue01/inspect_image.py
bash /data/ycfeng/Frontier/.worktrees/step5-d31-queue-8134b79/task_memory/step5_comm/d31_item5_queue01/run_collective_on_worker.sh /data/ycfeng/Frontier/.worktrees/step5-d31-queue-8134b79/task_memory/step5_comm/d31_item5_queue01/diagnostic/job.json
