#!/bin/bash
set -euo pipefail
ulimit -Sv 31457280
export TMPDIR=/data/ycfeng/tmp
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
cd /data/ycfeng/Frontier/.worktrees/step5-d31-scheduler-geometry-20261101
export PYTHONPATH="$PWD"
timeout 1800s /data/ycfeng/envs/frontier-py310/bin/python -u -B tests/e2e/refactor_fidelity/run_matrix.py run --repo-root "$PWD" --label candidate01 --output-root /data/ycfeng/tmp/d31_scheduler_geometry_fidelity_20261101_01 --python-bin /data/ycfeng/envs/frontier-py310/bin/python --clean-cache
timeout 300s /data/ycfeng/envs/frontier-py310/bin/python -u -B tests/e2e/refactor_fidelity/run_matrix.py compare --output-root /data/ycfeng/tmp/d31_scheduler_geometry_fidelity_20261101_01 --baseline-label /data/ycfeng/tmp/d31_gate_physical_fidelity_20261031_01/candidate01 --candidate-label candidate01
