#!/bin/bash
# Usage: run_probe.sh <case> <variant: wave|q2>
set -u
ulimit -v 31457280
cd /data/ycfeng/Frontier/.worktrees/step5-d31-wave-d5b11f6
O=/data/ycfeng/tmp/step5_d31_profiles_20261026/options05
W=/data/ycfeng/tmp/d31_diag/wave_frontier2
if [ "$2" = wave ]; then OPT=$O/predictor_options_$1_host_wave.json; else OPT=$O/predictor_options_$1_host.json; fi
export PYTHONPATH=$PWD:$PWD/tests/unit WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
timeout 7200 /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python $W/wave_probe2.py $1 /data/ycfeng/tmp/d31_diag/wave_frontier/trace16.csv $OPT $W/$1_$2 $W/$1_$2.jsonl
echo "run_rc=$?"
