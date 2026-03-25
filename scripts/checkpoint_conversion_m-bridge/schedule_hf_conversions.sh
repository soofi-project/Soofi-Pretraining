#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  schedule_hf_conversions.sh <checkpoint_root> <output_root> [hf_model_id] [iteration_divisor]

Arguments:
  checkpoint_root  Root containing iter_<iteration> directories and
                   latest_checkpointed_iteration.txt.
  output_root      Root where converted Hugging Face checkpoints are written.
  hf_model_id      Optional. Falls back to HF_MODEL_ID if omitted.
  iteration_divisor Optional. Only iterations divisible by this value are
                    handled. Default: `1`

Environment variables:
  SBATCH_SCRIPT       Path to the sbatch wrapper.
                      Default: <this_dir>/convert_iteration_to_hf.sh
  SBATCH_BIN          Path to the `sbatch` binary.
                      Default: `sbatch`
  LATEST_FILE         Override path to latest_checkpointed_iteration.txt
  STATE_FILE          File tracking the highest submitted iteration.
                      Default: <output_root>/.latest_hf_submission
  HF_MODEL_ID         Default HF model id if not passed as argument 3
  ITERATION_DIVISOR   Only handle iterations divisible by this value.
                      Overridden by the last positional argument. Default: `1`
  START_FROM_LATEST   When true and STATE_FILE is missing, initialize the
                      state to the latest finished iteration and exit.
                      Default: false
  DRY_RUN             When true, print sbatch commands without submitting.
                      Default: false

Examples:
  schedule_hf_conversions.sh /data/results/run/checkpoints /data/results/run/hf_exports my-org/my-model
  schedule_hf_conversions.sh /data/results/run/checkpoints /data/results/run/hf_exports my-org/my-model 4000
  HF_MODEL_ID=my-org/my-model schedule_hf_conversions.sh /data/results/run/checkpoints /data/results/run/hf_exports
  HF_MODEL_ID=my-org/my-model schedule_hf_conversions.sh /data/results/run/checkpoints /data/results/run/hf_exports 4000
  START_FROM_LATEST=true schedule_hf_conversions.sh /data/results/run/checkpoints /data/results/run/hf_exports
USAGE
}

if [[ $# -lt 2 || $# -gt 4 ]]; then
  usage >&2
  exit 1
fi

CHECKPOINT_ROOT="$1"
OUTPUT_ROOT="$2"
HF_MODEL_ID_ARG="${HF_MODEL_ID:-}"
ITERATION_DIVISOR="${ITERATION_DIVISOR:-1}"

if [[ $# -ge 3 ]]; then
  if [[ $# -eq 3 && -n "$HF_MODEL_ID_ARG" && "$3" =~ ^[1-9][0-9]*$ ]]; then
    ITERATION_DIVISOR="$3"
  else
    HF_MODEL_ID_ARG="$3"
  fi
fi

if [[ $# -eq 4 ]]; then
  ITERATION_DIVISOR="$4"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${SCRIPT_DIR}/convert_iteration_to_hf.sh}"
SBATCH_BIN="${SBATCH_BIN:-sbatch}"
LATEST_FILE="${LATEST_FILE:-${CHECKPOINT_ROOT}/latest_checkpointed_iteration.txt}"
STATE_FILE="${STATE_FILE:-${OUTPUT_ROOT}/.latest_hf_submission}"
START_FROM_LATEST="${START_FROM_LATEST:-false}"
DRY_RUN="${DRY_RUN:-false}"

if [[ ! "$ITERATION_DIVISOR" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: iteration divisor must be a positive integer: $ITERATION_DIVISOR" >&2
  exit 1
fi

iteration_is_selected() {
  local iteration="$1"
  (( iteration % ITERATION_DIVISOR == 0 ))
}

if [[ -z "$HF_MODEL_ID_ARG" ]]; then
  echo "Error: hf_model_id must be provided as argument 3 or via HF_MODEL_ID." >&2
  exit 1
fi

if [[ ! -d "$CHECKPOINT_ROOT" ]]; then
  echo "Error: checkpoint root not found: $CHECKPOINT_ROOT" >&2
  exit 1
fi

if [[ ! -f "$LATEST_FILE" ]]; then
  echo "Error: latest checkpoint file not found: $LATEST_FILE" >&2
  exit 1
fi

if [[ ! -f "$SBATCH_SCRIPT" ]]; then
  echo "Error: sbatch script not found: $SBATCH_SCRIPT" >&2
  exit 1
fi

if [[ "$DRY_RUN" != "true" ]] && ! command -v "$SBATCH_BIN" >/dev/null 2>&1; then
  echo "Error: sbatch binary not found: $SBATCH_BIN" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT"

latest_iteration_raw="$(head -n 1 "$LATEST_FILE" | awk '{print $1}')"
if [[ ! "$latest_iteration_raw" =~ ^[0-9]+$ ]]; then
  echo "Error: invalid iteration value in $LATEST_FILE: $latest_iteration_raw" >&2
  exit 1
fi
latest_iteration=$((10#$latest_iteration_raw))

if [[ -f "$STATE_FILE" ]]; then
  last_submitted_raw="$(head -n 1 "$STATE_FILE" | awk '{print $1}')"
  if [[ ! "$last_submitted_raw" =~ ^[0-9]+$ ]]; then
    echo "Error: invalid state value in $STATE_FILE: $last_submitted_raw" >&2
    exit 1
  fi
  last_submitted=$((10#$last_submitted_raw))
else
  last_submitted=0
  if [[ "$START_FROM_LATEST" == "true" ]]; then
    if [[ "$DRY_RUN" == "true" ]]; then
      echo "DRY_RUN: would initialize state file to latest finished iteration: $latest_iteration"
    else
      printf '%s\n' "$latest_iteration" > "$STATE_FILE"
      echo "Initialized state file to latest finished iteration: $latest_iteration"
    fi
    exit 0
  fi
fi

mapfile -t checkpoint_dirs < <(
  find "$CHECKPOINT_ROOT" -maxdepth 1 -mindepth 1 -type d -name 'iter_*' -printf '%f\n' | sort -V
)

submitted_any=false

for checkpoint_dir_name in "${checkpoint_dirs[@]}"; do
  iteration_text="${checkpoint_dir_name#iter_}"
  if [[ ! "$iteration_text" =~ ^[0-9]+$ ]]; then
    continue
  fi

  iteration=$((10#$iteration_text))

  if ! iteration_is_selected "$iteration"; then
    continue
  fi

  if (( iteration <= last_submitted )); then
    continue
  fi

  if (( iteration > latest_iteration )); then
    continue
  fi

  checkpoint_dir="${CHECKPOINT_ROOT}/${checkpoint_dir_name}"
  if [[ ! -d "$checkpoint_dir" ]]; then
    continue
  fi

  echo "Ready checkpoint found: $checkpoint_dir_name"

  submit_cmd=(
    "$SBATCH_BIN"
    "$SBATCH_SCRIPT"
    "$CHECKPOINT_ROOT"
    "$OUTPUT_ROOT"
    "$iteration"
    "$HF_MODEL_ID_ARG"
  )

  if [[ "$DRY_RUN" == "true" ]]; then
    printf 'DRY_RUN:'
    printf ' %q' "${submit_cmd[@]}"
    printf '\n'
  else
    submission_output="$("${submit_cmd[@]}")"
    echo "$submission_output"
    printf '%s\n' "$iteration" > "$STATE_FILE"
  fi

  last_submitted=$iteration
  submitted_any=true
done

if [[ "$submitted_any" != "true" ]]; then
  echo "No new finished checkpoints to submit for divisor $ITERATION_DIVISOR. Latest finished iteration: $latest_iteration"
fi
