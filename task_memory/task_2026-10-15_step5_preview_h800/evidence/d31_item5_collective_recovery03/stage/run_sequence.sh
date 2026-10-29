#!/usr/bin/env bash
set -euo pipefail
set +x
STAGE_DIR=/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective03
export VLLM_MOE_ROUTING_SIMULATION_STRATEGY=position_cyclic
# Installed-source receipts are auxiliary evidence and never block a measurement.
if ! python3 "$STAGE_DIR/inspect_image.py"; then
  echo "D31_IMAGE_SOURCE_SEQUENCE_ERROR advisory_only=1" >&2
fi
bash /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective03/run_collective_on_worker.sh /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective03/control5/job.json
bash /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective03/run_collective_on_worker.sh /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective03/before5/job.json
bash /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective03/run_collective_on_worker.sh /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective03/single1/job.json
bash /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective03/run_collective_on_worker.sh /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective03/after5/job.json
