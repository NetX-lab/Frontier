#!/bin/bash
cd /data/ycfeng/Frontier/.worktrees/step5-preview
export PYTHONPATH=$PWD WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1 TMPDIR=/data/ycfeng/tmp
ulimit -v 62914560
mapfile -t ARGS < <(python3 -c "import json;[print(x) for x in json.load(open('/data/ycfeng/tmp/d31_e_smoke/opdiag02/command.json'))]")
timeout 2400 "${ARGS[@]}" > /data/ycfeng/tmp/d31_e_smoke/opdiag02/run.log 2>&1
echo "rc=$?" >> /data/ycfeng/tmp/d31_e_smoke/opdiag02/run.log
