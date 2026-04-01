#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  schedule_checkpoint_backups.sh <export_root> <s3_destination> [iteration_divisor]

Arguments:
  export_root       Root containing `iter_<iteration>` directories,
                    `.finished_<iteration>` markers, and optionally
                    `.latest_hf_submission`.
  s3_destination    `rclone` destination root, e.g.
                    `otc-s3:soofi/checkpoints/transformers/nano_on_20T_4`.
  iteration_divisor Optional. Only iterations divisible by this value are
                    handled. Default: `1`

Environment variables:
  SBATCH_SCRIPT     Path to the sbatch wrapper.
                    Default: `<this_dir>/backup_iteration_to_s3.sh`
  SBATCH_BIN        Path to the `sbatch` binary. Default: `sbatch`
  RCLONE_BIN        Path to the `rclone` binary. Default: `rclone`
  SQUEUE_BIN        Path to the `squeue` binary. Default: `squeue`
  MARKER_NAME       Remote marker written after a successful upload.
                    Default: `.backup_complete`
  ITERATION_DIVISOR Only handle iterations divisible by this value.
                    Overridden by argument 3. Default: `1`
  DRY_RUN           When `true`, print actions without submitting jobs.
                    Default: `false`

Examples:
  schedule_checkpoint_backups.sh \
    /data/results/hf_exports/nemotron-3-nano/20T-training_4 \
    otc-s3:soofi/checkpoints/transformers/nano_on_20T_4

  schedule_checkpoint_backups.sh \
    /data/results/hf_exports/nemotron-3-nano/20T-training_4 \
    otc-s3:soofi/checkpoints/transformers/nano_on_20T_4 \
    4000

  DRY_RUN=true schedule_checkpoint_backups.sh \
    /data/results/hf_exports/nemotron-3-nano/20T-training_4 \
    otc-s3:soofi/checkpoints/transformers/nano_on_20T_4
USAGE
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage >&2
  exit 1
fi

EXPORT_ROOT="$1"
S3_DESTINATION="$2"
ITERATION_DIVISOR="${3:-${ITERATION_DIVISOR:-1}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${SCRIPT_DIR}/backup_iteration_to_s3.sh}"
SBATCH_BIN="${SBATCH_BIN:-sbatch}"
RCLONE_BIN="${RCLONE_BIN:-rclone}"
SQUEUE_BIN="${SQUEUE_BIN:-squeue}"
MARKER_NAME="${MARKER_NAME:-.backup_complete}"
DRY_RUN="${DRY_RUN:-false}"
LATEST_HF_SUBMISSION_FILE="${EXPORT_ROOT%/}/.latest_hf_submission"

if [[ ! "$ITERATION_DIVISOR" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: iteration divisor must be a positive integer: $ITERATION_DIVISOR" >&2
  exit 1
fi

iteration_is_selected() {
  local iteration="$1"
  (( iteration % ITERATION_DIVISOR == 0 ))
}

if [[ ! -d "$EXPORT_ROOT" ]]; then
  echo "Error: export root not found: $EXPORT_ROOT" >&2
  exit 1
fi

if [[ ! -f "$SBATCH_SCRIPT" ]]; then
  echo "Error: sbatch script not found: $SBATCH_SCRIPT" >&2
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

RCLONE_ARGS=(
  --progress
  --contimeout "${RCLONE_CONTIMEOUT:-60s}"
  --timeout "${RCLONE_TIMEOUT:-600s}"
  --retries "${RCLONE_RETRIES:-10}"
  --low-level-retries "${RCLONE_LOW_LEVEL_RETRIES:-20}"
  --retries-sleep "${RCLONE_RETRIES_SLEEP:-30s}"
  --s3-chunk-size "${RCLONE_S3_CHUNK_SIZE:-512M}"
  --s3-upload-concurrency "${RCLONE_S3_UPLOAD_CONCURRENCY:-10}"
  --transfers "${RCLONE_TRANSFERS:-10}"
  --checkers "${RCLONE_CHECKERS:-10}"
  --multi-thread-streams "${RCLONE_MULTI_THREAD_STREAMS:-10}"
  --multi-thread-cutoff "${RCLONE_MULTI_THREAD_CUTOFF:-256M}"
  --stats "${RCLONE_STATS:-10s}"
  --log-level "${RCLONE_LOG_LEVEL:-INFO}"
  --s3-no-check-bucket
)

sync_file() {
  local source_file="$1"
  local remote_file="$2"

  if [[ "$DRY_RUN" == "true" ]]; then
    printf 'DRY_RUN: %q copyto %q %q' "$RCLONE_BIN" "$source_file" "$remote_file"
    printf ' %q' "${RCLONE_ARGS[@]}"
    printf '\n'
    return 0
  fi

  "$RCLONE_BIN" copyto "$source_file" "$remote_file" "${RCLONE_ARGS[@]}"
}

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
  output="$("$SQUEUE_BIN" -h -n "$job_name" -o '%A' 2>/dev/null || true)"
  [[ -n "$output" ]]
}

if [[ -f "$LATEST_HF_SUBMISSION_FILE" ]]; then
  echo "Uploading .latest_hf_submission metadata"
  sync_file "$LATEST_HF_SUBMISSION_FILE" "${S3_DESTINATION%/}/.latest_hf_submission"
fi

mapfile -t finished_markers < <(
  find "$EXPORT_ROOT" -maxdepth 1 -mindepth 1 -type f -name '.finished_*' -printf '%f\n' | sort -V
)

submitted_any=false

for finished_marker_name in "${finished_markers[@]}"; do
  iteration_text="${finished_marker_name#.finished_}"

  if [[ ! "$iteration_text" =~ ^[0-9]+$ ]]; then
    continue
  fi

  iteration=$((10#$iteration_text))
  checkpoint_dir_name="iter_${iteration_text}"
  checkpoint_dir="${EXPORT_ROOT%/}/${checkpoint_dir_name}"
  job_name="backup-transformers-checkpoint-to-s3-${checkpoint_dir_name}"

  if ! iteration_is_selected "$iteration"; then
    continue
  fi

  if [[ ! -d "$checkpoint_dir" ]]; then
    echo "Skipping ${finished_marker_name}: missing checkpoint directory ${checkpoint_dir}"
    continue
  fi

  if checkpoint_is_already_backed_up "$checkpoint_dir_name"; then
    echo "Already backed up: $checkpoint_dir_name"
    continue
  fi

  if [[ "$DRY_RUN" != "true" ]] && backup_job_is_active "$job_name"; then
    echo "Backup already queued or running for $checkpoint_dir_name ($job_name)"
    continue
  fi

  echo "Queueing backup for $checkpoint_dir_name"
  submit_cmd=(
    "$SBATCH_BIN"
    --job-name "$job_name"
    "$SBATCH_SCRIPT"
    "$EXPORT_ROOT"
    "$S3_DESTINATION"
    "$iteration"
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
  echo "No missing finished checkpoints found for divisor $ITERATION_DIVISOR"
fi
