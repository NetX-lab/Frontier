#!/usr/bin/env bash
set -e -o noclobber
ulimit -Sv 31457280
export PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/data/ycfeng/tmp/d31_11_timeout_20261101_04/cache_audit
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
SCRATCH=/data/ycfeng/tmp/d31_11_timeout_20261101_04/cache_audit
case "$1" in capture|h200_32|h200_64) ;; *) exit 2 ;; esac
if [ "$1" = capture ]; then
    timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B "$SCRATCH/audit_partial_cache04.py" capture > "$SCRATCH/capture04.log" 2>&1
else
    timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B "$SCRATCH/audit_partial_cache04.py" metadata "$1" > "$SCRATCH/${1}_metadata04.log" 2>&1
fi
