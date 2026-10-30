#!/usr/bin/env bash
set -euo pipefail
ulimit -v 31457280
cd /data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR=/data/ycfeng/tmp/d31_item2b_analysis_20261029/tmp_native01
export JOBLIB_TEMP_FOLDER="$TMPDIR"
timeout 3600s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u /data/ycfeng/tmp/d31_item2b_analysis_20261029/resume_kernel02.py
