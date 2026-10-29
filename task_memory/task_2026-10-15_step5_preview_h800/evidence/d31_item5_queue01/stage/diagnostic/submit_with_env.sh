#!/usr/bin/env bash
set -euo pipefail
set +x
source /data/ycfeng/tmp/step5_native_pd_r1/stepmind_env.sh
cd /data/ycfeng/Frontier/.worktrees/step5-d31-queue-8134b79
exec "$STEPMIND_PYTHON" -u /data/ycfeng/Frontier/.worktrees/step5-d31-queue-8134b79/tests/integration/step5_comm/submit.py --config /data/ycfeng/Frontier/.worktrees/step5-d31-queue-8134b79/task_memory/step5_comm/d31_item5_queue01/diagnostic/job.json
