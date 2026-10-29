#!/usr/bin/env bash
set -euo pipefail
set +x
source /data/ycfeng/tmp/step5_native_pd_r1/stepmind_env.sh
exec "$STEPMIND_PYTHON" -u /data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective03/submit_sequence.py "$@"
