#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  schedule_checkpoint_backups.sh <checkpoint_root> <s3_destination> [iteration_divisor]

Arguments:
  checkpoint_root  Root containing `iter_<iteration>` directories and
                   `latest_checkpointed_iteration.txt`.
  s3_destination   `rclone` destination root, e.g.
                   `otc-s3:soofi/checkpoints/bridge/nano_on_20T`.
  iteration_divisor Optional. Only iterations divisible by this value are
                    handled. Default: `1`

Environment variables:
  SBATCH_SCRIPT     Path to the sbatch wrapper.
                    Default: `<this_dir>/backup_iteration_to_s3.sh`
  SBATCH_BIN        Path to the `sbatch` binary. Default: `sbatch`
  LATEST_FILE       Override path to `latest_checkpointed_iteration.txt`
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
    /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
    otc-s3:soofi/checkpoints/bridge/nano_on_20T

  schedule_checkpoint_backups.sh \
    /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
    otc-s3:soofi/checkpoints/bridge/nano_on_20T \
    4000

  DRY_RUN=true schedule_checkpoint_backups.sh \
    /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
    otc-s3:soofi/checkpoints/bridge/nano_on_20T
USAGE
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage >&2
  exit 1
fi

CHECKPOINT_ROOT="$1"
S3_DESTINATION="$2"
ITERATION_DIVISOR="${3:-${ITERATION_DIVISOR:-1}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${SCRIPT_DIR}/backup_iteration_to_s3.sh}"
SBATCH_BIN="${SBATCH_BIN:-sbatch}"
LATEST_FILE="${LATEST_FILE:-${CHECKPOINT_ROOT%/}/latest_checkpointed_iteration.txt}"
RCLONE_BIN="${RCLONE_BIN:-rclone}"
SQUEUE_BIN="${SQUEUE_BIN:-squeue}"
MARKER_NAME="${MARKER_NAME:-.backup_complete}"
DRY_RUN="${DRY_RUN:-false}"

if [[ ! "$ITERATION_DIVISOR" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: iteration divisor must be a positive integer: $ITERATION_DIVISOR" >&2
  exit 1
fi

iteration_is_selected() {
  local iteration="$1"
  (( iteration % ITERATION_DIVISOR == 0 ))
}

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

latest_iteration_raw="$(head -n 1 "$LATEST_FILE" | awk '{print $1}')"
if [[ ! "$latest_iteration_raw" =~ ^[0-9]+$ ]]; then
  echo "Error: invalid iteration value in $LATEST_FILE: $latest_iteration_raw" >&2
  exit 1
fi
latest_iteration=$((10#$latest_iteration_raw))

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

write_remote_iteration_file() {
  local iteration="$1"
  local remote_file="$2"
  local temp_file

  temp_file="$(mktemp)"
  printf '%s\n' "$iteration" > "$temp_file"
  sync_file "$temp_file" "$remote_file"
  rm -f "$temp_file"
}

read_remote_iteration_file() {
  local remote_file="$1"
  local remote_value

  remote_value="$($RCLONE_BIN cat "$remote_file" 2>/dev/null | head -n 1 | awk '{print $1}' || true)"
  if [[ "$remote_value" =~ ^[0-9]+$ ]]; then
    printf '%s\n' "$remote_value"
  else
    printf '0\n'
  fi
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

remote_latest_iteration_raw="$(read_remote_iteration_file "${S3_DESTINATION%/}/latest_checkpointed_iteration.txt")"
remote_latest_iteration=$((10#$remote_latest_iteration_raw))
remote_latest_file="${S3_DESTINATION%/}/latest_checkpointed_iteration.txt"

echo "Uploading latest checkpoint metadata first"

shopt -s nullglob
for latest_file in "${CHECKPOINT_ROOT%/}"/latest_*; do
  if [[ -f "$latest_file" ]]; then
    latest_basename="$(basename "$latest_file")"
    if [[ "$latest_basename" == "latest_checkpointed_iteration.txt" ]]; then
      continue
    fi

    if [[ "$latest_basename" == "latest_train_state.pt" ]]; then
      if ! iteration_is_selected "$latest_iteration"; then
        echo "Skipping latest_train_state.pt because latest iteration $latest_iteration is not divisible by $ITERATION_DIVISOR"
        continue
      fi

      printf -v ITERATION_PADDED "%07d" "$latest_iteration"
      sync_file "$latest_file" "${S3_DESTINATION%/}/latest_train_state_${ITERATION_PADDED}.pt"
      continue
    fi

    sync_file "$latest_file" "${S3_DESTINATION%/}/${latest_basename}"
  fi
done
shopt -u nullglob

if [[ -f "${CHECKPOINT_ROOT%/}/progress.txt" ]]; then
  sync_file "${CHECKPOINT_ROOT%/}/progress.txt" "${S3_DESTINATION%/}/progress.txt"
fi

mapfile -t checkpoint_dirs < <(
  find "$CHECKPOINT_ROOT" -maxdepth 1 -mindepth 1 -type d -name 'iter_*' -printf '%f\n' | sort -V
)

submitted_any=false
contiguous_remote_latest_iteration=$remote_latest_iteration
remote_watermark_blocked=false

for checkpoint_dir_name in "${checkpoint_dirs[@]}"; do
  iteration_text="${checkpoint_dir_name#iter_}"

  if [[ ! "$iteration_text" =~ ^[0-9]+$ ]]; then
    continue
  fi

  iteration=$((10#$iteration_text))
  job_name="backup-m-bridge-checkpoint-to-s3-${checkpoint_dir_name}"

  if ! iteration_is_selected "$iteration"; then
    continue
  fi

  if (( iteration > latest_iteration )); then
    continue
  fi

  if (( iteration <= remote_latest_iteration )); then
    echo "Already covered by remote latest checkpoint marker: $checkpoint_dir_name"
    continue
  fi

  if checkpoint_is_already_backed_up "$checkpoint_dir_name"; then
    if [[ "$remote_watermark_blocked" != "true" ]]; then
      contiguous_remote_latest_iteration=$iteration
    fi
    echo "Already backed up: $checkpoint_dir_name"
    continue
  fi

  remote_watermark_blocked=true

  if [[ "$DRY_RUN" != "true" ]] && backup_job_is_active "$job_name"; then
    echo "Backup already queued or running for $checkpoint_dir_name ($job_name)"
    continue
  fi

  echo "Queueing backup for $checkpoint_dir_name"
  submit_cmd=(
    "$SBATCH_BIN"
    --job-name "$job_name"
    "$SBATCH_SCRIPT"
    "$CHECKPOINT_ROOT"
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

if (( contiguous_remote_latest_iteration > remote_latest_iteration )); then
  current_remote_latest_raw="$(read_remote_iteration_file "$remote_latest_file")"
  current_remote_latest=$((10#$current_remote_latest_raw))

  if (( contiguous_remote_latest_iteration > current_remote_latest )); then
    echo "Advancing remote latest checkpoint marker to $contiguous_remote_latest_iteration"
    write_remote_iteration_file "$contiguous_remote_latest_iteration" "$remote_latest_file"
  fi
fi

if [[ "$submitted_any" != "true" ]]; then
  echo "No missing completed checkpoints found for divisor $ITERATION_DIVISOR after remote iteration $remote_latest_iteration and up to local iteration $latest_iteration"
fi
