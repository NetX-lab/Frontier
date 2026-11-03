#!/bin/bash
export OMP_NUM_THREADS=1 WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
side=$1
cd /data/ycfeng/tmp/d31_13_option4/fid/${side}_src
export PYTHONPATH=$PWD
/data/ycfeng/envs/frontier-py310/bin/python tests/e2e/refactor_fidelity/run_matrix.py run --repo-root /data/ycfeng/tmp/d31_13_option4/fid/${side}_src --label $side --output-root /data/ycfeng/tmp/d31_13_option4/fid/out --python-bin /data/ycfeng/envs/frontier-py310/bin/python --jobs 8 --clean-cache > /data/ycfeng/tmp/d31_13_option4/fid/$side.log 2>&1
echo "rc=$?" >> /data/ycfeng/tmp/d31_13_option4/fid/$side.log
