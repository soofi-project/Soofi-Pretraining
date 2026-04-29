#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  split_nodelist.sh <nodelist> <sizes_csv>

Splits <nodelist> into sequential SLURM nodelists with the sizes given in
<sizes_csv>. The sizes must be comma-separated positive integers and must sum
to the number of unique nodes in <nodelist>.

Notes:
  - Inputs may be concatenated SLURM nodelists.
  - Duplicate nodes in the input are ignored, keeping the first occurrence.
  - Requires `scontrol`.

Examples:
  split_nodelist.sh 'node[001-128]' '64,64'
  split_nodelist.sh 'dgx-3nc-[04-05]-[01-04]' '4,4'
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

nodelist="$1"
sizes_csv="$2"

if [[ -z "$nodelist" ]]; then
  echo "Error: nodelist must not be empty." >&2
  exit 1
fi

if [[ ! "$sizes_csv" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo "Error: sizes must be comma-separated positive integers." >&2
  exit 1
fi

IFS=',' read -r -a sizes <<< "$sizes_csv"

total_requested=0
for size in "${sizes[@]}"; do
  if [[ "$size" -le 0 ]]; then
    echo "Error: sizes must be positive integers." >&2
    exit 1
  fi

  total_requested=$((total_requested + size))
done

mapfile -t hosts < <(scontrol show hostnames "$nodelist" | awk '!seen[$0]++')
total_hosts=${#hosts[@]}

if [[ "$total_requested" -ne "$total_hosts" ]]; then
  echo "Error: requested sizes sum to ${total_requested}, but nodelist contains ${total_hosts} unique nodes." >&2
  exit 1
fi

start_index=0
for index in "${!sizes[@]}"; do
  size=${sizes[$index]}
  chunk_hosts=("${hosts[@]:start_index:size}")
  chunk_csv="$(printf '%s\n' "${chunk_hosts[@]}" | paste -sd, -)"
  chunk_count=$(scontrol show hostnames "$chunk_csv" | wc -l)

  echo "Split $((index + 1)) (${chunk_count}):"
  scontrol show hostlistsorted "$chunk_csv"

  start_index=$((start_index + size))
done