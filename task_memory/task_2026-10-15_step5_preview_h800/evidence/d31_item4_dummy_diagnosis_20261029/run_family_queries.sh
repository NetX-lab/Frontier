#!/bin/bash
set -eu
ulimit -v 31457280
cd /data/ycfeng/Frontier/.worktrees/step5-d31-wave-d5b11f6
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/tests/unit" WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 D31_QUERY_FAMILIES=1
exec timeout 240s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_item4_20261029/frontier/dummy_forward_components.py family_comparison
