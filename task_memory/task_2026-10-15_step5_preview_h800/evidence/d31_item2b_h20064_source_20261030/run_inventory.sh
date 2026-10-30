#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
source_root=/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7
case_name="$1"
generation="$2"
cache_source="$3"
export PYTHONPATH="$source_root"
cd "$source_root"
ulimit -v 31457280
exec timeout 36000s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B \
 /data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_source_inventory.py \
 --case "$case_name" --predictor-options "/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_${case_name}_host.json" \
 --cache-source "$cache_source" \
 --output-dir "/data/ycfeng/tmp/d31_inventory_20261030/${case_name}_${generation}"
