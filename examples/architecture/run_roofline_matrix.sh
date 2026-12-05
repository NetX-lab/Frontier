#!/usr/bin/env bash
# Run the dense and MoE examples with device roofline timing and the smoke workload.
set -euo pipefail

architecture_dir=$(cd "$(dirname "$0")" && pwd)
export ENABLE_DUMMY_MODE=false
export NUM_REQUESTS=${NUM_REQUESTS:-1} PREFILL_TOKENS=${PREFILL_TOKENS:-8}
export DECODE_TOKENS=${DECODE_TOKENS:-2} QPS=${QPS:-1.0}
export METRICS_OUTPUT_DIR=${METRICS_OUTPUT_DIR:-$architecture_dir/../../outputs/examples/roofline-matrix}
if [[ ${1:-} == -- ]]; then shift; fi

count=0
for arch in co-location pdd pd-af-disagg; do
  for mode in offline online; do
    for model in dense moe; do
      script="${model}_model_basic"
      if [[ $mode == online ]]; then script+=_online; fi
      case_path="$arch/$mode/$script.sh"
      if [[ $case_path != *"${CASE_FILTER:-}"* ]]; then continue; fi
      echo "Running roofline case: $case_path"
      RUN_ID="${RUN_ID_PREFIX:-roofline}_${arch//-/_}_${mode}_${script}_sh" \
        bash "$architecture_dir/$case_path" -- "$@" --execution_time_predictor_config_type roofline
      count=$((count + 1))
    done
  done
done
if (( count == 0 )); then echo "CASE_FILTER matched no roofline cases" >&2; exit 2; fi
echo "Completed $count roofline cases."
