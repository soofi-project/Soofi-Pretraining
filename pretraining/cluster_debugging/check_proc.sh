#!/usr/bin/env bash

set -euo pipefail

PATTERN="${1:-}"
INTERVAL="${2:-1}"

if [[ -z "$PATTERN" ]]; then
  echo "Usage: $0 <pattern> [interval_seconds]"
  exit 1
fi

printf "%-6s %-6s %-8s %-6s %-s\n" "PID" "CPU" "CORE" "%CPU" "CMD"

while true; do
  mapfile -t PIDS < <(pgrep -f "$PATTERN" || true)

  echo "------------------- `date` --------------------------"
  for pid in "${PIDS[@]}"; do
    cpu="$(awk '{print $39}' "/proc/$pid/stat" 2>/dev/null || echo -1)"
    core="$(cat "/sys/devices/system/cpu/cpu${cpu}/topology/core_id" 2>/dev/null || echo -1)"
    read -r pcpu cmdline <<<"$(ps -p "$pid" -o %cpu= -o args= 2>/dev/null || echo "0.0 ?")"

    printf "%-6s %-6s %-8s %-6s %-s\n" "$pid" "$cpu" "$core" "$pcpu" "$cmdline"
  done

  sleep "$INTERVAL"
done
