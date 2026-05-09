#!/usr/bin/env bash

set -Eeuo pipefail

usage() {
  cat <<'USAGE'
Usage:
  submit_existing_hf_conversions.sh [experiments_root] [hf_export_root] [hf_model_id]

Arguments:
  experiments_root  Root containing qwen-3-1p7b-data-ablations-sampling_outputs_* experiments.
                    Default: /data/data-ablations/results
  hf_export_root    Root where converted Hugging Face checkpoints are written.
                    Default: /data/results/hf_exports/data-ablations
  hf_model_id       Optional. Falls back to HF_MODEL_ID, then Qwen/Qwen3-1.7B.

Environment variables:
  SBATCH_SCRIPT      Path to the sbatch wrapper.
                     Default: ./convert_iteration_to_hf.sh
  SBATCH_BIN         Path to the `sbatch` binary.
                     Default: /cm/local/apps/slurm/current/bin/sbatch when present,
                     otherwise `sbatch`
  EXPERIMENT_PREFIX  Experiment directory basename prefix.
                     Default: qwen-3-1p7b-data-ablations-sampling_outputs_
  DRY_RUN            When true, print sbatch commands without submitting.
                     Default: false
  SKIP_EXISTING      When true, skip existing export dirs or finished markers.
                     Default: true
USAGE
}

if [[ $# -gt 3 ]]; then
  usage >&2
  exit 1
fi

EXPERIMENTS_ROOT="${1:-/data/data-ablations/results}"
HF_EXPORT_ROOT="${2:-/data/results/hf_exports/data-ablations}"
HF_MODEL_ID_ARG="${3:-${HF_MODEL_ID:-Qwen/Qwen3-1.7B}}"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-./convert_iteration_to_hf.sh}"
if [[ -z "${SBATCH_BIN:-}" ]]; then
  if [[ -x /cm/local/apps/slurm/current/bin/sbatch ]]; then
    SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch
  else
    SBATCH_BIN=sbatch
  fi
fi
EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-qwen-3-1p7b-data-ablations-sampling_outputs_}"
DRY_RUN="${DRY_RUN:-false}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"

if [[ ! -d "$EXPERIMENTS_ROOT" ]]; then
  echo "Error: experiments root not found: $EXPERIMENTS_ROOT" >&2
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

if [[ "$DRY_RUN" != "true" ]]; then
  mkdir -p "$HF_EXPORT_ROOT"
fi

mapfile -t experiment_dirs < <(
  find "$EXPERIMENTS_ROOT" \
    -maxdepth 1 \
    -mindepth 1 \
    \( -type d -o -type l \) \
    -name "${EXPERIMENT_PREFIX}*" \
    | sort -V
)

submitted_any=false

for experiment_dir in "${experiment_dirs[@]}"; do
  experiment_name="$(basename "$experiment_dir")"

  if [[ ! "$experiment_name" =~ ^${EXPERIMENT_PREFIX}([A-Za-z][0-9][0-9])$ ]]; then
    echo "Ignoring non-canonical experiment directory: $experiment_dir"
    continue
  fi

  ablation_id="${BASH_REMATCH[1]}"
  checkpoint_root="${experiment_dir}/checkpoints"
  output_root="${HF_EXPORT_ROOT}/${ablation_id}"

  if [[ ! -d "$checkpoint_root" ]]; then
    echo "No checkpoints directory found under: $experiment_dir"
    continue
  fi

  mapfile -t iteration_dirs < <(
    find "$checkpoint_root" \
      -maxdepth 1 \
      -mindepth 1 \
      -type d \
      -name 'iter_*' \
      -printf '%f\n' \
      | sort -V
  )

  if [[ ${#iteration_dirs[@]} -eq 0 ]]; then
    echo "No checkpoint iterations found under: $checkpoint_root"
    continue
  fi

  if [[ "$DRY_RUN" != "true" ]]; then
    mkdir -p "$output_root"
  fi

  for iteration_dir_name in "${iteration_dirs[@]}"; do
    iteration_text="${iteration_dir_name#iter_}"

    if [[ ! "$iteration_text" =~ ^[0-9]+$ ]]; then
      continue
    fi

    iteration=$((10#$iteration_text))
    export_dir="${output_root}/${iteration_dir_name}"
    finished_marker="${output_root}/.finished_${iteration_dir_name}"

    if [[ "$SKIP_EXISTING" == "true" && ( -d "$export_dir" || -f "$finished_marker" ) ]]; then
      echo "Skipping existing export: $export_dir"
      continue
    fi

    submit_cmd=(
      "$SBATCH_BIN"
      "$SBATCH_SCRIPT"
      "$checkpoint_root"
      "$output_root"
      "$iteration"
      "$HF_MODEL_ID_ARG"
    )

    if [[ "$DRY_RUN" == "true" ]]; then
      printf 'DRY_RUN:'
      printf ' %q' "${submit_cmd[@]}"
      printf '\n'
    else
      "${submit_cmd[@]}"
    fi

    submitted_any=true
  done
done

if [[ "$submitted_any" != "true" ]]; then
  echo "No Qwen 3 1.7B ablation checkpoints were submitted."
fi