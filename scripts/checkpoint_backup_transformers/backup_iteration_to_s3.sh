#!/usr/bin/env bash

#SBATCH --job-name=backup-transformers-checkpoint-to-s3
#SBATCH --partition=dev
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-node=0
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/data/results/backup_logs/%x-%j.out.log
#SBATCH --licenses=transformers_upload_limit:1

set -Eeuxo pipefail

on_error() {
  bash teams_alert.sh
}

on_cancel() {
  bash teams_alert.sh
  exit 143
}

trap on_error ERR
trap on_cancel TERM INT HUP

usage() {
  cat <<'USAGE'
Usage:
  sbatch backup_iteration_to_s3.sh <export_root> <s3_destination> <iteration>

Arguments:
  export_root      Root containing `iter_<iteration>` directories and
                   matching `.finished_<iteration>` markers.
  s3_destination   `rclone` destination, e.g.
                   `otc-s3:soofi/checkpoints/transformers/nano_on_20T_4`.
  iteration        Iteration number to upload.

Environment variables:
  RCLONE_BIN                   Path to the `rclone` binary. Default: `rclone`
  MARKER_NAME                  Remote marker written after a successful upload.
                               Default: `.backup_complete`
  RCLONE_CONTIMEOUT            Default: `60s`
  RCLONE_TIMEOUT               Default: `600s`
  RCLONE_RETRIES               Default: `10`
  RCLONE_LOW_LEVEL_RETRIES     Default: `20`
  RCLONE_RETRIES_SLEEP         Default: `30s`
  RCLONE_S3_CHUNK_SIZE         Default: `512M`
  RCLONE_S3_UPLOAD_CONCURRENCY Default: `10`
  RCLONE_TRANSFERS             Default: `10`
  RCLONE_CHECKERS              Default: `10`
  RCLONE_MULTI_THREAD_STREAMS  Default: `10`
  RCLONE_MULTI_THREAD_CUTOFF   Default: `256M`
  RCLONE_STATS                 Default: `10s`
  RCLONE_LOG_LEVEL             Default: `INFO`
USAGE
}

if [[ $# -ne 3 ]]; then
  usage >&2
  exit 1
fi

EXPORT_ROOT="$1"
S3_DESTINATION="$2"
ITERATION="$3"
RCLONE_BIN="${RCLONE_BIN:-rclone}"
MARKER_NAME="${MARKER_NAME:-.backup_complete}"

if [[ ! -d "$EXPORT_ROOT" ]]; then
  echo "Error: export root not found: $EXPORT_ROOT" >&2
  exit 1
fi

if [[ ! "$ITERATION" =~ ^[0-9]+$ ]]; then
  echo "Error: iteration must be an integer, got: $ITERATION" >&2
  exit 1
fi

if ! command -v "$RCLONE_BIN" >/dev/null 2>&1; then
  echo "Error: rclone binary not found: $RCLONE_BIN" >&2
  exit 1
fi

printf -v ITERATION_PADDED "%07d" "$ITERATION"
export ITERATION="$ITERATION_PADDED"

CHECKPOINT_DIR="${EXPORT_ROOT%/}/iter_${ITERATION_PADDED}"
FINISHED_MARKER="${EXPORT_ROOT%/}/.finished_${ITERATION_PADDED}"
DESTINATION_DIR="${S3_DESTINATION%/}/iter_${ITERATION_PADDED}"
DESTINATION_FINISHED_MARKER="${S3_DESTINATION%/}/.finished_${ITERATION_PADDED}"

if [[ ! -d "$CHECKPOINT_DIR" ]]; then
  echo "Error: checkpoint directory not found: $CHECKPOINT_DIR" >&2
  exit 1
fi

if [[ ! -f "$FINISHED_MARKER" ]]; then
  echo "Error: finished marker not found: $FINISHED_MARKER" >&2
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
)

MARKER_FILE="$(mktemp)"
cleanup() {
  rm -f "$MARKER_FILE"
}
trap cleanup EXIT

cat > "$MARKER_FILE" <<EOF
iteration=${ITERATION_PADDED}
source=${CHECKPOINT_DIR}
finished_marker=${FINISHED_MARKER}
destination=${DESTINATION_DIR}
finished_at=$(date --iso-8601=seconds)
host=$(hostname)
slurm_job_id=${SLURM_JOB_ID:-n/a}
EOF

echo "Uploading checkpoint iter_${ITERATION_PADDED}"
echo "Source:      $CHECKPOINT_DIR"
echo "Destination: $DESTINATION_DIR"

"$RCLONE_BIN" copy "$CHECKPOINT_DIR" "$DESTINATION_DIR" --ignore-existing "${RCLONE_ARGS[@]}"
"$RCLONE_BIN" copyto "$FINISHED_MARKER" "$DESTINATION_FINISHED_MARKER" --s3-no-check-bucket "${RCLONE_ARGS[@]}"
"$RCLONE_BIN" copyto "$MARKER_FILE" "${DESTINATION_DIR}/${MARKER_NAME}" --s3-no-check-bucket "${RCLONE_ARGS[@]}"

echo "Checkpoint iter_${ITERATION_PADDED} uploaded successfully."
