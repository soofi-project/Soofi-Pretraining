#!/usr/bin/env bash

set -euo pipefail

set_default_from_existing_file() {
  local variable_name="$1"
  shift
  local candidate_path

  if [[ -n "${!variable_name:-}" ]]; then
    return 0
  fi

  for candidate_path in "$@"; do
    if [[ -f "$candidate_path" ]]; then
      export "$variable_name=$candidate_path"
      return 0
    fi
  done

  return 1
}

usage() {
  cat <<'USAGE'
Usage:
  run_schedule_checkpoint_backups_with_systemd.sh <checkpoint_root> <s3_destination>

This wrapper sources `~/.bashrc`, provides default Slurm binary paths, and then
executes `schedule_checkpoint_backups.sh`.
USAGE
}

if [[ $# -ne 2 ]]; then
  usage >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCHEDULER_SCRIPT="${SCRIPT_DIR}/schedule_checkpoint_backups.sh"
CHECKPOINT_ROOT="$1"
S3_DESTINATION="$2"

if [[ ! -f "$SCHEDULER_SCRIPT" ]]; then
  echo "Error: scheduler script not found: $SCHEDULER_SCRIPT" >&2
  exit 1
fi

if [[ -f "$HOME/.bashrc" ]]; then
  # shellcheck source=/dev/null
  source "$HOME/.bashrc"
fi

export SBATCH_BIN="${SBATCH_BIN:-/cm/local/apps/slurm/current/bin/sbatch}"
export SQUEUE_BIN="${SQUEUE_BIN:-/cm/local/apps/slurm/current/bin/squeue}"
set_default_from_existing_file \
  SLURM_CONF \
  /cm/shared/apps/slurm/etc/slurm/slurm.conf \
  /cm/local/apps/slurm/var/etc/slurm.conf \
  /etc/slurm/slurm.conf \
  /etc/slurm-llnl/slurm.conf || true
set_default_from_existing_file \
  SLURMDBD_CONF \
  /cm/shared/apps/slurm/etc/slurm/slurmdbd.conf \
  /etc/slurm/slurmdbd.conf \
  /etc/slurm-llnl/slurmdbd.conf || true

exec "$SCHEDULER_SCRIPT" "$CHECKPOINT_ROOT" "$S3_DESTINATION"
