#!/bin/bash
# =============================================================================
# Profiling Example - MoE Operators
# =============================================================================
# Profiles Mixture-of-Experts compute and writes the canonical CSV to:
#   data/profiling/vllm/<version>/compute/<device>/<model>/moe.csv
#
# Use --dry-run to validate the command without requiring a GPU profiling stack.
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL="${MODEL:-Qwen3-30B-A3B-tiny}"
DEVICE="${DEVICE:-rtx_pro_6000}"
NUM_GPUS="${NUM_GPUS:-1}"
MAX_TOKENS="${MAX_TOKENS:-16}"
TP_SIZES="${TP_SIZES:-1}"
EP_SIZES="${EP_SIZES:-1}"
PROFILE_METHOD="${PROFILE_METHOD:-cuda_event}"
ROUTING_RUNTIME_PATH="${ROUTING_RUNTIME_PATH:-uniform_topk}"
GATING_RUNTIME_CONTEXT="${GATING_RUNTIME_CONTEXT:-prefill_hot}"
VLLM_VERSION="${VLLM_VERSION-v0.10.2}"
DATA_DIR_BASE="${DATA_DIR_BASE:-}"
DRY_RUN="${DRY_RUN:-false}"

require_cli_value() {
  local option="$1"
  local value="${2-}"
  if [ -z "$value" ] || [[ "$value" == --* ]]; then
    echo "ERROR: $option requires a value" >&2
    exit 2
  fi
}

require_bool() {
  local name="$1"
  local value="$2"
  if [ "$value" != "true" ] && [ "$value" != "false" ]; then
    echo "ERROR: $name must be true or false; got $value" >&2
    exit 2
  fi
}

parse_positive_integer_list() {
  local name="$1"
  local value="$2"
  local -n output_ref="$3"

  read -r -a output_ref <<< "$value"
  if [ "${#output_ref[@]}" -eq 0 ]; then
    echo "ERROR: $name must contain positive integer values; got empty value" >&2
    exit 2
  fi

  local item
  for item in "${output_ref[@]}"; do
    if [[ ! "$item" =~ ^[1-9][0-9]*$ ]]; then
      echo "ERROR: $name must contain positive integer values; got $value" >&2
      exit 2
    fi
  done
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --vllm-version|--vllm_version) require_cli_value "$1" "${2-}"; VLLM_VERSION="$2"; shift 2 ;;
    --model) require_cli_value "$1" "${2-}"; MODEL="$2"; shift 2 ;;
    --device) require_cli_value "$1" "${2-}"; DEVICE="$2"; shift 2 ;;
    --num-gpus) require_cli_value "$1" "${2-}"; NUM_GPUS="$2"; shift 2 ;;
    --max-tokens) require_cli_value "$1" "${2-}"; MAX_TOKENS="$2"; shift 2 ;;
    --tp-sizes) require_cli_value "$1" "${2-}"; TP_SIZES="$2"; shift 2 ;;
    --ep-sizes) require_cli_value "$1" "${2-}"; EP_SIZES="$2"; shift 2 ;;
    --profile-method) require_cli_value "$1" "${2-}"; PROFILE_METHOD="$2"; shift 2 ;;
    --routing-runtime-path) require_cli_value "$1" "${2-}"; ROUTING_RUNTIME_PATH="$2"; shift 2 ;;
    --gating-runtime-context) require_cli_value "$1" "${2-}"; GATING_RUNTIME_CONTEXT="$2"; shift 2 ;;
    --output-root) require_cli_value "$1" "${2-}"; DATA_DIR_BASE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=true; shift ;;
    --) shift; break ;;
    *) echo "ERROR: unknown option: $1" >&2; exit 2 ;;
  esac
done

require_bool "DRY_RUN" "$DRY_RUN"
declare -a TP_SIZE_ARGS
declare -a EP_SIZE_ARGS
parse_positive_integer_list "TP_SIZES" "$TP_SIZES" TP_SIZE_ARGS
parse_positive_integer_list "EP_SIZES" "$EP_SIZES" EP_SIZE_ARGS

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: PYTHON_BIN is not executable or not on PATH: $PYTHON_BIN" >&2
  exit 2
fi

readarray -t VERSION_PATHS < <("$PYTHON_BIN" -m frontier.profiling.common.version_args "$VLLM_VERSION" "$REPO_ROOT")
if [ "${#VERSION_PATHS[@]}" -ne 2 ]; then
  echo "ERROR: could not resolve vLLM version and profiling directory" >&2
  exit 2
fi
VLLM_VERSION="${VERSION_PATHS[0]}"
DATA_DIR_BASE="${DATA_DIR_BASE:-${VERSION_PATHS[1]}}"

CMD=(
  "$PYTHON_BIN" -m frontier.profiling.moe.main
  --vllm_version "$VLLM_VERSION"
  --disable_ray
  --models "$MODEL"
  --device "$DEVICE"
  --num_gpus "$NUM_GPUS"
  --max_tokens "$MAX_TOKENS"
  --num_tensor_parallel_workers "${TP_SIZE_ARGS[@]}"
  --expert_parallel_sizes "${EP_SIZE_ARGS[@]}"
  --profile_method "$PROFILE_METHOD"
  --routing_runtime_path "$ROUTING_RUNTIME_PATH"
  --gating_runtime_context "$GATING_RUNTIME_CONTEXT"
  --disable_load_imbalance
  --output_dir "$DATA_DIR_BASE"
)

if [ "$#" -gt 0 ]; then
  CMD+=("$@")
fi

OUTPUT_CSV="$("$PYTHON_BIN" -c '
import sys
from frontier.profiling.common.output_paths import build_profile_method_output_path
print(build_profile_method_output_path(
    output_root=sys.argv[1], profiling_type="compute", hardware=sys.argv[2],
    model_name=sys.argv[3], op_name=sys.argv[4], profile_method=sys.argv[5],
))' "$DATA_DIR_BASE" "$DEVICE" "$MODEL" "moe" "$PROFILE_METHOD")"

cat <<EOF
============================================
  Profiling Example - MoE Operators
============================================
Output taxonomy: data/profiling/vllm/<version>/compute/<device>/<model>/moe[<measurement suffix>].csv
Resolved output: $OUTPUT_CSV
Model: $MODEL
Device: $DEVICE
TP sizes: $TP_SIZES
EP sizes: $EP_SIZES
Profile method: $PROFILE_METHOD
Dry run: $DRY_RUN
============================================
EOF

printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [ "$DRY_RUN" = "true" ]; then
  echo "Dry run completed; no profiling command was executed."
  exit 0
fi

cd "$REPO_ROOT"
"${CMD[@]}"

if [ ! -f "$OUTPUT_CSV" ]; then
  echo "ERROR: expected profiling output was not generated: $OUTPUT_CSV" >&2
  exit 1
fi

echo "MoE profiling completed: $OUTPUT_CSV"
