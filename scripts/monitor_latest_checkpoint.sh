#!/usr/bin/env bash
set -euo pipefail

# Usage and help text
usage() {
  cat <<'USAGE'
Usage:
  monitor_latest_checkpoint.sh <checkpoint_root> [poll_seconds] [--start-from-latest[=true|false]]
  monitor_latest_checkpoint.sh <checkpoint_root> --start-from-latest[=true|false] [poll_seconds]
  monitor_latest_checkpoint.sh <checkpoint_root> [poll_seconds] [--skip-root-check]

Environment variables (optional):
  LATEST_FILE   Override path to latest_checkpointed_iteration.txt

Behavior:
  --start-from-latest=true (default) ignores existing checkpoints at startup.
  --start-from-latest=false reacts immediately to the newest existing checkpoint.
  --skip-root-check allows startup before the checkpoint root exists.

Example:
  monitor_latest_checkpoint.sh /checkpoints/qwen3_1p7b 15
  LATEST_FILE=/checkpoints/qwen3_1p7b/latest_checkpointed_iteration.txt \
    monitor_latest_checkpoint.sh /checkpoints/qwen3_1p7b 10
  monitor_latest_checkpoint.sh /checkpoints/qwen3_1p7b 10 --start-from-latest=false
USAGE
}

# Validate required arguments
if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

# Parse arguments and options
CHECKPOINT_ROOT="$1"
POLL_SECONDS="30"
START_FROM_LATEST="true"
SKIP_ROOT_CHECK="false"
shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --start-from-latest=false)
      START_FROM_LATEST="false"
      shift
      ;;
    --start-from-latest=true|--start-from-latest)
      START_FROM_LATEST="true"
      shift
      ;;
    --skip-root-check)
      SKIP_ROOT_CHECK="true"
      shift
      ;;
    *)
      if [[ "$1" =~ ^[0-9]+$ ]]; then
        POLL_SECONDS="$1"
        shift
      else
        echo "Unknown option: $1" >&2
        usage
        exit 1
      fi
      ;;
  esac
done

# Resolve checkpoint metadata file
LATEST_FILE="${LATEST_FILE:-${CHECKPOINT_ROOT}/latest_checkpointed_iteration.txt}"

# Validate checkpoint root (unless skipped)
if [[ "$SKIP_ROOT_CHECK" != "true" ]]; then
  if [[ ! -d "$CHECKPOINT_ROOT" ]]; then
    echo "Checkpoint root not found: $CHECKPOINT_ROOT" >&2
    exit 1
  fi
fi

# Track the most recent checkpoint directory already handled
last_seen_dir=""

# Optionally ignore existing checkpoints at startup
if [[ "$START_FROM_LATEST" == "true" && -d "$CHECKPOINT_ROOT" ]]; then
  mapfile -t initial_iter_dirs < <(find "$CHECKPOINT_ROOT" -maxdepth 1 -type d -name 'iter_*' -printf '%f\n' 2>/dev/null | sort -V)
  if [[ ${#initial_iter_dirs[@]} -gt 0 ]]; then
    last_seen_dir="${initial_iter_dirs[-1]}"
  fi
fi

# Main monitoring loop
while true; do
  # Check for latest checkpoint metadata file
  if [[ ! -f "$LATEST_FILE" ]]; then
    echo "latest_checkpointed_iteration.txt not found: $LATEST_FILE" >&2
    sleep "$POLL_SECONDS"
    continue
  fi

  # Read latest checkpointed iteration
  latest_iter_raw="$(head -n 1 "$LATEST_FILE" | awk '{print $1}')"
  if [[ ! "$latest_iter_raw" =~ ^[0-9]+$ ]]; then
    echo "Invalid iteration in $LATEST_FILE: $latest_iter_raw" >&2
    sleep "$POLL_SECONDS"
    continue
  fi
  latest_iter="$latest_iter_raw"

  # Discover available checkpoint directories
  mapfile -t iter_dirs < <(find "$CHECKPOINT_ROOT" -maxdepth 1 -type d -name 'iter_*' -printf '%f\n' 2>/dev/null | sort -V)

  if [[ ${#iter_dirs[@]} -eq 0 ]]; then
    sleep "$POLL_SECONDS"
    continue
  fi

  # Determine newest checkpoint directory
  newest_dir="${iter_dirs[-1]}"
  newest_iter="${newest_dir#iter_}"
  if [[ ! "$newest_iter" =~ ^[0-9]+$ ]]; then
    sleep "$POLL_SECONDS"
    continue
  fi

  # Trigger only when a new checkpoint appears and latest iteration has progressed
  if [[ "$newest_dir" != "$last_seen_dir" ]] && (( latest_iter > newest_iter )); then
    echo "newest checkpoint: ${CHECKPOINT_ROOT}/${newest_dir}"
    # sleep 5  # Optional delay to ensure checkpoint files are fully written before processing
    # TODO: Perform checkpoint transfer/conversion/evaluation here
    last_seen_dir="$newest_dir"
  fi

  sleep "$POLL_SECONDS"
done
