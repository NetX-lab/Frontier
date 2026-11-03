#!/bin/bash
# Diagnostic only (D31.13 follow-up 2): run the ge08-configuration decode curve on frozen source
# 604385e0, CPU only. Usage: run_curve_ge08.sh <output dir holding command.json>
set -eu
source_repo=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
source_commit=604385e0447c5d8bbe177ca941439f8b5b8b9a93
output=$1
cd "$source_repo"
if [ "$(git rev-parse HEAD)" != "$source_commit" ] || [ -n "$(git status --porcelain --untracked-files=normal)" ]; then
  echo "The source worktree must be clean at $source_commit." >&2
  exit 2
fi
trap 'printf "%s\n" "$?" > "$output/exit"' EXIT
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ulimit -v 31457280
start=$(date +%s)
python3 -c "import json,sys; print('\0'.join(json.load(open(sys.argv[1]))), end='')" "$output/command.json" \
  | timeout 14400s xargs -0 env > "$output/run.log" 2>&1
echo "wall_s $(( $(date +%s) - start ))" >> "$output/run.log"
