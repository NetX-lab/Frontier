#!/usr/bin/env bash
set -uo pipefail
ROOT=/data/ycfeng/tmp/d31_11b_admission_cache_confirm_20261101_01
CLEAN=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
PY=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
test "$PWD" = "$CLEAN" || exit 2
export PYTHONPATH="$CLEAN" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ulimit -v 31457280
date -u +%Y-%m-%dT%H:%M:%SZ > "$ROOT/started02.txt"
timeout 60s systemd-run --scope -p MemoryMax=30G "$PY" -B "$ROOT/verify_admission_cache02.py" > "$ROOT/execution02.log" 2>&1
code=$?
printf '%s\n' "$code" > "$ROOT/exit02.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$ROOT/finished02.txt"
cat "$ROOT/execution02.log"
exit "$code"
