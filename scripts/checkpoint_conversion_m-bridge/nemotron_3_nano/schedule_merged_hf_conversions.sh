#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  schedule_merged_hf_conversions.sh <merges_root> <output_root> [hf_model_id]

Arguments:
  merges_root   Root containing merged checkpoint directories.
  output_root   Root where converted Hugging Face exports are written.
  hf_model_id   Optional. Falls back to HF_MODEL_ID if omitted.

Environment variables:
  SBATCH_SCRIPT  Path to the sbatch wrapper.
                 Default: <this_dir>/convert_checkpoint_dir_to_hf.sh
  SBATCH_BIN     Path to the `sbatch` binary.
                 Default: `sbatch`
  STATE_DIR      Directory holding submitted checkpoint markers.
                 Default: <output_root>/.scheduled
  HF_MODEL_ID    Default HF model id if not passed as argument 3.
  START_FROM_LATEST
                 When true and STATE_DIR is empty, mark all currently found
                 merged checkpoints as already scheduled and exit.
                 Default: false
  DRY_RUN        When true, print sbatch commands without submitting.
                 Default: false

Examples:
  schedule_merged_hf_conversions.sh /data/results/nemotron-3-nano_annealing_on_5T/merges /data/results/hf_exports/nemotron-3-nano/merges my-org/my-model
  HF_MODEL_ID=my-org/my-model schedule_merged_hf_conversions.sh /data/results/nemotron-3-nano_annealing_on_5T/merges /data/results/hf_exports/nemotron-3-nano/merges
USAGE
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage >&2
  exit 1
fi

MERGES_ROOT="$1"
OUTPUT_ROOT="$2"
HF_MODEL_ID_ARG="${3:-${HF_MODEL_ID:-}}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${SCRIPT_DIR}/convert_checkpoint_dir_to_hf.sh}"
SBATCH_BIN="${SBATCH_BIN:-sbatch}"
STATE_DIR="${STATE_DIR:-${OUTPUT_ROOT}/.scheduled}"
START_FROM_LATEST="${START_FROM_LATEST:-false}"
DRY_RUN="${DRY_RUN:-false}"

if [[ -z "$HF_MODEL_ID_ARG" ]]; then
  echo "Error: hf_model_id must be provided as argument 3 or via HF_MODEL_ID." >&2
  exit 1
fi

if [[ ! -d "$MERGES_ROOT" ]]; then
  echo "Error: merges root not found: $MERGES_ROOT" >&2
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

mkdir -p "$OUTPUT_ROOT" "$STATE_DIR"

sanitize_checkpoint_name() {
  local checkpoint_name="$1"
  printf '%s' "$checkpoint_name" | tr '/[:space:]' '__'
}

state_dir_is_empty() {
  ! find "$STATE_DIR" -mindepth 1 -print -quit | grep -q .
}

is_finished_checkpoint() {
  local checkpoint_name="$1"
  local export_dir="${OUTPUT_ROOT}/${checkpoint_name}"
  if [[ -f "${export_dir}/.conversion_finished" ]]; then
    return 0
  fi

  if [[ -d "$export_dir" ]] && find "$export_dir" -mindepth 1 -print -quit | grep -q .; then
    return 0
  fi

  return 1
}

is_scheduled_checkpoint() {
  local checkpoint_name="$1"
  local marker_name
  marker_name="$(sanitize_checkpoint_name "$checkpoint_name")"
  [[ -f "${STATE_DIR}/${marker_name}" ]]
}

mark_scheduled_checkpoint() {
  local checkpoint_name="$1"
  local marker_name
  marker_name="$(sanitize_checkpoint_name "$checkpoint_name")"
  printf '%s\n' "$checkpoint_name" > "${STATE_DIR}/${marker_name}"
}

mapfile -t checkpoint_names < <(
  find "$MERGES_ROOT" -maxdepth 1 -mindepth 1 -type d -printf '%f\n' | sort -V
)

if [[ "${#checkpoint_names[@]}" -eq 0 ]]; then
  echo "No merged checkpoints found under $MERGES_ROOT"
  exit 0
fi

if [[ "$START_FROM_LATEST" == "true" ]] && state_dir_is_empty; then
  for checkpoint_name in "${checkpoint_names[@]}"; do
    if [[ "$DRY_RUN" == "true" ]]; then
      echo "DRY_RUN: would mark merged checkpoint as already scheduled: $checkpoint_name"
    else
      mark_scheduled_checkpoint "$checkpoint_name"
    fi
  done
  if [[ "$DRY_RUN" != "true" ]]; then
    echo "Initialized state markers for existing merged checkpoints."
  fi
  exit 0
fi

submitted_any=false

for checkpoint_name in "${checkpoint_names[@]}"; do
  checkpoint_dir="${MERGES_ROOT}/${checkpoint_name}"
  export_dir="${OUTPUT_ROOT}/${checkpoint_name}"

  if [[ ! -f "${checkpoint_dir}/run_config.yaml" ]]; then
    continue
  fi

  if is_finished_checkpoint "$checkpoint_name"; then
    continue
  fi

  if is_scheduled_checkpoint "$checkpoint_name"; then
    continue
  fi

  echo "Ready merged checkpoint found: $checkpoint_name"

  submit_cmd=(
    "$SBATCH_BIN"
    "$SBATCH_SCRIPT"
    "$checkpoint_dir"
    "$export_dir"
    "$HF_MODEL_ID_ARG"
  )

  if [[ "$DRY_RUN" == "true" ]]; then
    printf 'DRY_RUN:'
    printf ' %q' "${submit_cmd[@]}"
    printf '\n'
  else
    submission_output="$("${submit_cmd[@]}")"
    echo "$submission_output"
    mark_scheduled_checkpoint "$checkpoint_name"
  fi

  submitted_any=true
done

if [[ "$submitted_any" != "true" ]]; then
  echo "No new merged checkpoints to submit."
fi