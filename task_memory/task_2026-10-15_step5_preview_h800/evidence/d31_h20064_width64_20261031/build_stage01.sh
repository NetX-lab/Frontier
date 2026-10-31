#!/bin/bash
set -euo pipefail
ulimit -Sv 31457280
export TMPDIR=/data/ycfeng/tmp
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031
export PYTHONPATH="$PWD"
export STEP5_POSITION_CYCLIC_IMAGE=hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee
timeout 120s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B tests/integration/step5_pd/moe_curve_stage.py build \
  --case h200_64 --role DECODE --methods record_function \
  --train-inputs /data/ycfeng/tmp/d31_h20064_width64_20261031_01/train_inputs.json \
  --heldout-inputs /data/ycfeng/tmp/d31_h20064_width64_20261031_01/heldout_inputs.json \
  --image-publication /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication \
  --dependency-site /data/ycfeng/tmp/d31_item2b_env_20261029/offline_site \
  --run-id item2b_h20064_decode_width64_20261031_01 \
  --output-dir /data/ycfeng/tmp/d31_h20064_width64_20261031_01/native01
