#!/bin/bash
set -eu
# Usage: run_w02.sh <clean-repo> <h200_32|h200_64> <q2|wave>
cd "$1"
case "$2" in
  h200_32) native=d31_h200_32_sweep03_native_metrics.json ;;
  h200_64) native=d31_h200_64_sweep02_native_metrics.json ;;
  *) exit 2 ;;
esac
options=/data/ycfeng/tmp/step5_d31_profiles_20261026/options05
case "$3" in
  q2) profile="$options/predictor_options_$2_host.json" ;;
  wave) profile="$options/predictor_options_$2_host_wave.json" ;;
  *) exit 2 ;;
esac
if [ -n "$(git status --porcelain --untracked-files=normal)" ]; then
  echo 'The E2E source worktree must be clean.' >&2
  exit 2
fi
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -v 31457280
python_bin=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
output="/data/ycfeng/tmp/d31_e06_run/$2_w02_$3"
exit_record="/data/ycfeng/tmp/d31_e06_run/$2_w02_$3.exit"
trap 'printf "%s\n" "$?" > "$exit_record"' EXIT
reference="/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/$native"
timeout 36000s "$python_bin" tests/integration/step5_pd/frontier_workload.py run \
  --case "$2" --measured-collectives --predictor-options "$profile" --output-dir "$output"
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
