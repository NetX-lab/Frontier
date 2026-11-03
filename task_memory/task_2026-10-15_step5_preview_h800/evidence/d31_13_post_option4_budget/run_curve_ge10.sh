#!/bin/bash
# Diagnostic only (D31.13 post-option-4 budget, review 8e619d45): run the ge10-configuration
# decode curve on frozen source e7544abe, CPU only. The command is built by
# evidence/d31_13_nonmoe_device_time/build_curve_ge08.py from the ge10 G command, so the measured
# collectives come from the frozen ge10 summary. Usage: run_curve_ge10.sh <output dir holding command.json>
set -eu
source_repo=/data/ycfeng/Frontier/.worktrees/step5-d31-13-payload
source_commit=e7544abe1d099574620a6ad5ed74f76bb524f435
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
