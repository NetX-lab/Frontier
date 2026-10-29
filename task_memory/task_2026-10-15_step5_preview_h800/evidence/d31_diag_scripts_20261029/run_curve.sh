#!/bin/bash
# Usage: run_curve.sh <label>  (runs <label>/command.json from the d5b11f63 checkout)
set -uo pipefail
label=$1
here=/data/ycfeng/tmp/d31_diag/dp4_tpot
cd /data/ycfeng/Frontier/.worktrees/step5-d31-wave-d5b11f6
export PYTHONPATH=$PWD WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
ulimit -v 62914560
start=$(date +%s)
python3 -c "import json,sys; print('\0'.join(json.load(open(sys.argv[1]))), end='')" "$here/$label/command.json" | timeout 14400 xargs -0 env > "$here/$label/run.log" 2>&1
echo "exit $? wall_s $(( $(date +%s) - start ))" >> "$here/$label/run.log"
