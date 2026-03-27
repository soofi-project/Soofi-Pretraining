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
  run_schedule_hf_conversions_with_systemd.sh <input_path> <output_root> [config_path]

This wrapper sources `~/.bashrc`, provides a default Slurm binary path, and then
executes `schedule_hf_conversions.sh`.
USAGE
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCHEDULER_SCRIPT="${SCRIPT_DIR}/schedule_hf_conversions.sh"
INPUT_PATH="$1"
OUTPUT_ROOT="$2"
CONFIG_PATH="${3:-}"

if [[ ! -f "$SCHEDULER_SCRIPT" ]]; then
  echo "Error: scheduler script not found: $SCHEDULER_SCRIPT" >&2
  exit 1
fi

if [[ -f "$HOME/.bashrc" ]]; then
  # shellcheck source=/dev/null
  source "$HOME/.bashrc"
fi

export SBATCH_BIN="${SBATCH_BIN:-/cm/local/apps/slurm/current/bin/sbatch}"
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

if [[ -n "$CONFIG_PATH" ]]; then
  exec "$SCHEDULER_SCRIPT" "$INPUT_PATH" "$OUTPUT_ROOT" "$CONFIG_PATH"
fi

exec "$SCHEDULER_SCRIPT" "$INPUT_PATH" "$OUTPUT_ROOT"
