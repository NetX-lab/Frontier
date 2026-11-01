#!/usr/bin/env bash
# Recorded commands, executed once in this order; do not rerun on this evidence directory.
# Workdir for every command: /data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
bash /data/ycfeng/tmp/d31_11_timeout_20261101_04/cache_audit/run_audit04.sh capture
bash /data/ycfeng/tmp/d31_11_timeout_20261101_04/cache_audit/run_audit04.sh h200_32
bash /data/ycfeng/tmp/d31_11_timeout_20261101_04/cache_audit/run_audit04.sh h200_64
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11_timeout_20261101_04/cache_audit/summarize_audit04.py > /data/ycfeng/tmp/d31_11_timeout_20261101_04/cache_audit/summary04.log 2>&1
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11_timeout_20261101_04/cache_audit/retain_audit04.py
