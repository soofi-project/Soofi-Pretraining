#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  schedule_checkpoint_backups.sh <input_path> <s3_destination>

Arguments:
  input_path       A Modalities `checkpoints` directory, experiment directory,
                   or run root containing one or more experiment subdirectories.
  s3_destination   `rclone` destination root, e.g.
                   `otc-s3:soofi/checkpoints/modalities/modalities-run-on-3T`.

Environment variables:
  SBATCH_SCRIPT    Path to the sbatch wrapper.
                   Default: `<this_dir>/backup_checkpoint_to_s3.sh`
  SBATCH_BIN       Path to the `sbatch` binary. Default: `sbatch`
  SQUEUE_BIN       Path to the `squeue` binary. Default: `squeue`
  RCLONE_BIN       Path to the `rclone` binary. Default: `rclone`
  MARKER_NAME      Remote marker written after a successful upload.
                   Default: `.backup_complete`
  DRY_RUN          When `true`, print actions without submitting jobs.
                   Default: `false`

Examples:
  schedule_checkpoint_backups.sh \
    /data/results/modalities/modalities-run-on-3T \
    otc-s3:soofi/checkpoints/modalities/modalities-run-on-3T

  DRY_RUN=true schedule_checkpoint_backups.sh \
    /data/results/modalities/modalities-run-on-3T \
    otc-s3:soofi/checkpoints/modalities/modalities-run-on-3T
USAGE
}

if [[ $# -ne 2 ]]; then
  usage >&2
  exit 1
fi

INPUT_PATH="$(realpath "$1")"
S3_DESTINATION="$2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${SCRIPT_DIR}/backup_checkpoint_to_s3.sh}"
DISCOVERY_SCRIPT="${DISCOVERY_SCRIPT:-${SCRIPT_DIR}/discover_checkpoints.py}"
SBATCH_BIN="${SBATCH_BIN:-sbatch}"
SQUEUE_BIN="${SQUEUE_BIN:-squeue}"
RCLONE_BIN="${RCLONE_BIN:-rclone}"
MARKER_NAME="${MARKER_NAME:-.backup_complete}"
DRY_RUN="${DRY_RUN:-false}"

if [[ ! -d "$INPUT_PATH" ]]; then
  echo "Error: input path not found: $INPUT_PATH" >&2
  exit 1
fi

if [[ ! -f "$SBATCH_SCRIPT" ]]; then
  echo "Error: sbatch script not found: $SBATCH_SCRIPT" >&2
  exit 1
fi

if [[ ! -f "$DISCOVERY_SCRIPT" ]]; then
  echo "Error: discovery script not found: $DISCOVERY_SCRIPT" >&2
  exit 1
fi

if ! command -v "$RCLONE_BIN" >/dev/null 2>&1; then
  echo "Error: rclone binary not found: $RCLONE_BIN" >&2
  exit 1
fi

if [[ "$DRY_RUN" != "true" ]] && ! command -v "$SBATCH_BIN" >/dev/null 2>&1; then
  echo "Error: sbatch binary not found: $SBATCH_BIN" >&2
  exit 1
fi

if [[ "$DRY_RUN" != "true" ]] && ! command -v "$SQUEUE_BIN" >/dev/null 2>&1; then
  echo "Error: squeue binary not found: $SQUEUE_BIN" >&2
  exit 1
fi

checkpoint_is_already_backed_up() {
  local checkpoint_dir_name="$1"
  local remote_dir="${S3_DESTINATION%/}/${checkpoint_dir_name}"
  local marker_listing

  marker_listing="$($RCLONE_BIN lsf "$remote_dir" --files-only --include "$MARKER_NAME" 2>/dev/null || true)"
  [[ "$marker_listing" == *"$MARKER_NAME"* ]]
}

backup_job_is_active() {
  local job_name="$1"
  local output
  [[ -n "$job_name" ]] || return 1
  output="$($SQUEUE_BIN -h -n "$job_name" -o '%A' 2>/dev/null || true)"
  [[ -n "$output" ]]
}

mapfile -t checkpoint_entries < <("$DISCOVERY_SCRIPT" "$INPUT_PATH")

if [[ ${#checkpoint_entries[@]} -eq 0 ]]; then
  echo "No finished checkpoints found under: $INPUT_PATH"
  exit 0
fi

submitted_any=false

for checkpoint_entry in "${checkpoint_entries[@]}"; do
  IFS=$'\t' read -r checkpoint_id checkpoint_seen_steps checkpoint_rel_path checkpoint_root checkpoint_dir_name checkpoint_dir <<< "$checkpoint_entry"
  job_name="backup-modalities-checkpoint-to-s3-${checkpoint_dir_name}"

  if [[ ! -d "$checkpoint_dir" ]]; then
    echo "Skipping missing checkpoint directory: $checkpoint_dir"
    continue
  fi

  if checkpoint_is_already_backed_up "$checkpoint_dir_name"; then
    echo "Already backed up: $checkpoint_rel_path"
    continue
  fi

  if [[ "$DRY_RUN" != "true" ]] && backup_job_is_active "$job_name"; then
    echo "Backup already queued or running for $checkpoint_rel_path ($job_name)"
    continue
  fi

  echo "Ready checkpoint found: $checkpoint_rel_path"

  submit_cmd=(
    "$SBATCH_BIN"
    --job-name "$job_name"
    "$SBATCH_SCRIPT"
    "$checkpoint_dir"
    "$S3_DESTINATION"
  )

  if [[ "$DRY_RUN" == "true" ]]; then
    printf 'DRY_RUN:'
    printf ' %q' "${submit_cmd[@]}"
    printf '\n'
  else
    submission_output="$("${submit_cmd[@]}")"
    echo "$submission_output"
  fi

  submitted_any=true
done

if [[ "$submitted_any" != "true" ]]; then
  echo "No new finished checkpoints to submit under: $INPUT_PATH"
fi
