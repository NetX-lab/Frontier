#!/bin/bash
set -euo pipefail
ulimit -Sv 31457280
export TMPDIR=/data/ycfeng/tmp
export PYTHONDONTWRITEBYTECODE=1
export WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
cd /data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031
export PYTHONPATH="$PWD"
timeout 1800s /data/ycfeng/envs/frontier-py310/bin/python -B tests/e2e/refactor_fidelity/run_matrix.py run --repo-root "$PWD" --label candidate01 --output-root /data/ycfeng/tmp/d31_role_inputs_fidelity_20261031_01 --python-bin /data/ycfeng/envs/frontier-py310/bin/python --clean-cache
