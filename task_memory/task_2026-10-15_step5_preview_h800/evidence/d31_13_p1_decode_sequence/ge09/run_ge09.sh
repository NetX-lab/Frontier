#!/bin/bash
# G/E CPU reruns of the ge08 setup (frozen D31.11 source, balanced routing, w01_q2
# profile) with the admitted P1 candidate collective table in place of the base table.
# Usage: run_ge09.sh <h200_32|h200_64> <admission output directory>
set -eu
source_repo=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
source_commit=604385e0447c5d8bbe177ca941439f8b5b8b9a93
case "$1" in
  h200_32) native=d31_h200_32_sweep03_native_metrics.json; dp=2 ;;
  h200_64) native=d31_h200_64_sweep02_native_metrics.json; dp=4 ;;
  *) exit 2 ;;
esac
candidate="$2/dp$dp/summary.csv"
wrapper="$(cd "$(dirname "$0")" && pwd)/run_candidate.py"
cd "$source_repo"
if [ "$(git rev-parse HEAD)" != "$source_commit" ] || [ -n "$(git status --porcelain --untracked-files=normal)" ]; then
  echo "The E2E source worktree must be clean at $source_commit." >&2
  exit 2
fi
root=/data/ycfeng/tmp/d31_ge09
profile=/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_$1_host.json
output="$root/$1"
exit_record="$root/$1.exit"
trap 'printf "%s\n" "$?" > "$exit_record"' EXIT
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ulimit -v 31457280
python_bin=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
reference="/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/$native"
timeout 36000s "$python_bin" "$wrapper" "$candidate" run \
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
