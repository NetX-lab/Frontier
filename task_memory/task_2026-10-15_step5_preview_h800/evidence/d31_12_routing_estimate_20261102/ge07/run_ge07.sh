#!/bin/bash
# Clean balanced G/E on the frozen D31.11 source: the w01_q2 configuration with the D31.11
# qualified MoE inputs (predictor_options02.json of the current-cache recovery root).
# Usage: run_ge07.sh <h200_32|h200_64>
set -eu
source_repo=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
source_commit=604385e0447c5d8bbe177ca941439f8b5b8b9a93
case "$1" in
  h200_32) native=d31_h200_32_sweep03_native_metrics.json ;;
  h200_64) native=d31_h200_64_sweep02_native_metrics.json ;;
  *) exit 2 ;;
esac
cd "$source_repo"
if [ "$(git rev-parse HEAD)" != "$source_commit" ] || [ -n "$(git status --porcelain --untracked-files=normal)" ]; then
  echo "The E2E source worktree must be clean at $source_commit." >&2
  exit 2
fi
root=/data/ycfeng/tmp/d31_ge07
profile=/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04/$1/predictor_options02.json
output="$root/$1"
exit_record="$root/$1.exit"
trap 'printf "%s\n" "$?" > "$exit_record"' EXIT
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ulimit -v 31457280
python_bin=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
reference="/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/$native"
timeout 36000s "$python_bin" tests/integration/step5_pd/frontier_workload.py run \
  --case "$1" --measured-collectives --predictor-options "$profile" --output-dir "$output"
for gate in 0.3 0.1; do
  set +e
  "$python_bin" tests/integration/step5_pd/frontier_workload.py compare \
    --frontier "$output/frontier_summary.json" --native "$reference" \
    --gate "$gate" --output "$output/compare_gate_$gate.json" > "$output/compare_gate_$gate.log" 2>&1
  compare_rc=$?
  set -e
  printf '%s\n' "$compare_rc" > "$output/compare_gate_$gate.rc"
  if [ "$compare_rc" -gt 1 ]; then
    exit "$compare_rc"
  fi
done
