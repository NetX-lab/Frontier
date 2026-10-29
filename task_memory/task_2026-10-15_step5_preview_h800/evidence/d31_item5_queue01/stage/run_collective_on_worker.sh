#!/usr/bin/env bash
# Collective-only task-local worker. Keep the locked image's Python, torch,
# vLLM and NCCL unchanged, and select the qualified driver before native imports.
set -euo pipefail
STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$STAGE_DIR/../../.." && pwd)"
major=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p' | cut -d. -f1)
if [ "$major" = 570 ]; then
    driver_directory=/usr/local/cuda-13.0/compat
    export VLLM_ENABLE_CUDA_COMPATIBILITY=1
elif [ "$major" -ge 580 ]; then
    driver_directory=/usr/local/nvidia/lib64
    export VLLM_ENABLE_CUDA_COMPATIBILITY=0
else
    echo "Unsupported observed driver branch $major for the qualified launch recipe" >&2
    exit 1
fi
test -e "$driver_directory/libcuda.so.1"
export LD_LIBRARY_PATH="$driver_directory${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$REPO_ROOT"
exec python3 "$STAGE_DIR/collective_worker.py" --config "$1"
