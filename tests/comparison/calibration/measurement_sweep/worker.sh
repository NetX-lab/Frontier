#!/usr/bin/env bash
# Invoked on one H200 by submit_profiling_job.py; the submitting user owns the evidence parent.
set -euo pipefail
run_tag=${1:?pass the unique run tag}
plans=${2:-plans}
cd "$(dirname "$0")/../../../.."
root=$PWD
suite=tests/comparison/calibration/measurement_sweep
cloud=/mnt/codesign-exp/ycfeng/frontier/profiling/h200/operator-cost-models
evidence=$root/task_memory/task_2026-11-25_operator_features_and_roofline/evidence/measurement_sweep/runs/$run_tag
test -d /mnt/codesign-exp/ycfeng
test -d "$evidence"
exec python3 tests/comparison/calibration/run_profiling_plan.py \
    --plan "$suite/$plans/job.json" --frontier-tree "$root" \
    --work-dir "/tmp/frontier_profiling/$run_tag" --archive-dir "$cloud/archive/$run_tag" \
    --evidence-dir "$evidence/result"
