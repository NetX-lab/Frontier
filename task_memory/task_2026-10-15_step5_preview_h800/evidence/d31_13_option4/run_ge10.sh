#!/bin/bash
# Clean balanced G/E with the option-4 collective prices and per-group-payload summary rows. ge09
# stopped on the missing one-token eager TP all-reduce point; the summaries now price the one-row TP
# groups of uneven measurements. Same inputs as ge08 and ge09 (options05 host profiles, merged04 MoE
# inputs); only the source commit and the measured summaries differ.
# Usage: run_ge10.sh <h200_32|h200_64> <source_repo> <source_commit>
set -eu
source_repo=$2
source_commit=$3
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
root=/data/ycfeng/tmp/d31_ge10
profile=/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_$1_host.json
output="$root/$1"
exit_record="$root/$1.exit"
mkdir -p "$root"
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
