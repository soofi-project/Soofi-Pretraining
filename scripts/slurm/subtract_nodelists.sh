#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  subtract_nodelists.sh <first_nodelist> <second_nodelist>

Returns the nodes present in <first_nodelist> but not in <second_nodelist>
as a cleaned SLURM nodelist.

Notes:
  - Inputs may be concatenated SLURM nodelists.
  - Duplicate nodes in either input are ignored.
  - Requires `scontrol`.

Examples:
  subtract_nodelists.sh 'dgx-3nc-[04-05]-[01-04],dgx-3nc-04-01' 'dgx-3nc-05-[03-04],dgx-3nc-04-01'
  subtract_nodelists.sh 'node[001-004],node003' 'node[002,004]'
USAGE
}

if [[ $# -ne 2 ]]; then
  usage >&2
  exit 1
fi

if ! command -v scontrol >/dev/null 2>&1; then
  echo "Error: scontrol not found in PATH." >&2
  exit 1
fi

first_nodelist="$1"
second_nodelist="$2"

expand_nodelist() {
  local nodelist="$1"

  if [[ -z "$nodelist" ]]; then
    return 0
  fi

  scontrol show hostnames "$nodelist"
}

mapfile -t remaining_hosts < <(
  comm -23 \
    <(expand_nodelist "$first_nodelist" | sort -u) \
    <(expand_nodelist "$second_nodelist" | sort -u)
)

if [[ ${#remaining_hosts[@]} -eq 0 ]]; then
  echo ""
  exit 0
fi

echo ""
remaining_csv="$(printf '%s\n' "${remaining_hosts[@]}" | paste -sd, -)"
num_nodes=$(scontrol show hostnames "$remaining_csv" | wc -l)
echo "Remaining nodes after subtraction (${num_nodes}):"
scontrol show hostlistsorted "$remaining_csv"