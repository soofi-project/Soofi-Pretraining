#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WATCH_SCRIPT="${SCRIPT_DIR}/watch_drain_reasons.sh"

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

if [[ ! -f "$WATCH_SCRIPT" ]]; then
  echo "Error: watch script not found: $WATCH_SCRIPT" >&2
  exit 1
fi

if [[ -f "$HOME/.bashrc" ]]; then
  # shellcheck source=/dev/null
  source "$HOME/.bashrc"
fi

export SINFO_BIN="${SINFO_BIN:-/cm/local/apps/slurm/current/bin/sinfo}"
export SCONTROL_BIN="${SCONTROL_BIN:-/cm/local/apps/slurm/current/bin/scontrol}"
export SQUEUE_BIN="${SQUEUE_BIN:-/cm/local/apps/slurm/current/bin/squeue}"
export SACCT_BIN="${SACCT_BIN:-/cm/local/apps/slurm/current/bin/sacct}"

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

exec "$WATCH_SCRIPT"
