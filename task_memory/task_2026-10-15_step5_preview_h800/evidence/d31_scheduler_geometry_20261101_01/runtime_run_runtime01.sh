#!/bin/bash
set -euo pipefail
ulimit -Sv 31457280
export TMPDIR=/data/ycfeng/tmp
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
cd /data/ycfeng/Frontier/.worktrees/step5-d31-scheduler-geometry-20261101
export PYTHONPATH="$PWD"
timeout 7200s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_scheduler_geometry_runtime_20261101_01/observe_scheduler01.py h200_64
