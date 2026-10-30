#!/usr/bin/env bash
set -euo pipefail
ulimit -v 31457280
cd /data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR=/data/ycfeng/tmp/d31_item2b_analysis_20261029/tmp_native01
export JOBLIB_TEMP_FOLDER="$TMPDIR"
mkdir -p "$TMPDIR"
timeout 3600s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u /data/ycfeng/tmp/d31_item2b_analysis_20261029/moe_curve_analysis_cb7373e3.py \
  --artifacts-root /data/ycfeng/tmp/step5_item2b_curves_20261029_04/ops/artifacts \
  --train-inputs /data/ycfeng/tmp/step5_item2b_curves_20261029_04/stage/profile_artifacts/moe_inputs.json \
  --heldout-inputs /data/ycfeng/tmp/step5_item2b_curves_20261029_04/stage/profile_artifacts/moe_inputs_heldout.json \
  --heldout-pair item2b_decode_dp4_h09_order item2b_decode_dp4_h09_lane \
  --heldout-pair item2b_decode_dp4_h16_order item2b_decode_dp4_h16_lane \
  --predictor-options /data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_h200_64_host.json \
  --output-dir /data/ycfeng/tmp/d31_item2b_analysis_20261029/native01 \
  --device h200 --attention-tp 8 --dp-size 4 --role DECODE \
  --expected-samples 20 --max-cv 0.05 --training-jobs 4
