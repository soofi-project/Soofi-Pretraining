#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  watch_cluster_nodes.sh

This script snapshots `sinfo` node states for the `all` partition, compares them
to the previous run, and sends Teams alerts when:
  - a node newly enters a watched bad state such as `drain`, `down`, or `drng`
  - a node was `idle` on the previous check and is still `idle` now

Environment variables:
  PARTITION         Slurm partition to inspect. Default: `all`
  SINFO_BIN         Path to the `sinfo` binary. Default: `sinfo`
  STATE_DIR         Directory for persisted watcher state.
                    Default: `${XDG_STATE_HOME:-$HOME/.local/state}/soofi-cluster-watch`
  STATE_FILE        Override the persisted state file path.
                    Default: `<STATE_DIR>/last_sinfo_states.tsv`
  TIMESTAMP_FILE    Override the persisted timestamp file path.
                    Default: `<STATE_DIR>/last_check_timestamp.txt`
  WATCH_STATES_CSV  Comma-separated short Slurm states to treat as unhealthy.
                    Default: `drain,drain*,down,down*,drng`
  ALERT_SCRIPT      Path to the Teams alert helper.
                    Default: `<this_dir>/teams_alert.sh`

Examples:
  watch_cluster_nodes.sh

  WATCH_STATES_CSV='drain,drain*,down,down*,drng,fail,fail*' \
  watch_cluster_nodes.sh
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARTITION="${PARTITION:-all}"
SINFO_BIN="${SINFO_BIN:-sinfo}"
STATE_DIR="${STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/soofi-cluster-watch}"
STATE_FILE="${STATE_FILE:-${STATE_DIR}/last_sinfo_states.tsv}"
TIMESTAMP_FILE="${TIMESTAMP_FILE:-${STATE_DIR}/last_check_timestamp.txt}"
WATCH_STATES_CSV="${WATCH_STATES_CSV:-drain,drain*,down,down*,drng}"
ALERT_SCRIPT="${ALERT_SCRIPT:-${SCRIPT_DIR}/teams_alert.sh}"

if ! command -v "$SINFO_BIN" >/dev/null 2>&1; then
  echo "Error: sinfo binary not found: $SINFO_BIN" >&2
  exit 1
fi

if [[ ! -x "$ALERT_SCRIPT" ]]; then
  echo "Error: alert script is not executable: $ALERT_SCRIPT" >&2
  exit 1
fi

mkdir -p "$STATE_DIR"

current_state_file="$(mktemp)"
cleanup() {
  rm -f "$current_state_file"
}
trap cleanup EXIT

"$SINFO_BIN" -p "$PARTITION" -N -h -o '%N|%t' \
  | awk -F'|' 'NF >= 2 && $1 != "" && $2 != "" { print $1 "\t" $2 }' \
  | sort -u > "$current_state_file"

if [[ ! -s "$current_state_file" ]]; then
  echo "Error: no node states were returned by sinfo for partition: $PARTITION" >&2
  exit 1
fi

declare -A current_states=()
declare -A previous_states=()

while IFS=$'\t' read -r node state; do
  [[ -n "$node" ]] || continue
  current_states["$node"]="$state"
done < "$current_state_file"

previous_check_label="previous check"
if [[ -f "$TIMESTAMP_FILE" ]]; then
  previous_check_label="$(head -n 1 "$TIMESTAMP_FILE")"
fi

had_previous_state=false
if [[ -f "$STATE_FILE" ]]; then
  had_previous_state=true
  while IFS=$'\t' read -r node state; do
    [[ -n "$node" ]] || continue
    previous_states["$node"]="$state"
  done < "$STATE_FILE"
fi

IFS=',' read -r -a watched_state_patterns <<< "$WATCH_STATES_CSV"

trim_whitespace() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s\n' "$value"
}

matches_watched_state() {
  local state="$1"
  local pattern

  for pattern in "${watched_state_patterns[@]}"; do
    pattern="$(trim_whitespace "$pattern")"
    [[ -n "$pattern" ]] || continue
    if [[ "$state" == $pattern ]]; then
      return 0
    fi
  done

  return 1
}

join_lines() {
  local -n items_ref=$1
  local output=""
  local item

  for item in "${items_ref[@]}"; do
    if [[ -n "$output" ]]; then
      output+=$'\n'
    fi
    output+="$item"
  done

  printf '%s' "$output"
}

new_bad_state_lines=()
persistent_idle_lines=()

if [[ "$had_previous_state" == true ]]; then
  while IFS=$'\t' read -r node current_state; do
    previous_state="${previous_states[$node]:-}"

    if matches_watched_state "$current_state"; then
      if ! matches_watched_state "$previous_state"; then
        new_bad_state_lines+=("- ${node}: ${previous_state:-unknown} -> ${current_state}")
      fi
    fi

    if [[ "$previous_state" == "idle" && "$current_state" == "idle" ]]; then
      persistent_idle_lines+=("- ${node}: idle for at least two checks (${previous_check_label} -> now)")
    fi
  done < "$current_state_file"
fi

cp "$current_state_file" "$STATE_FILE"
date --iso-8601=seconds > "$TIMESTAMP_FILE"

if (( ${#new_bad_state_lines[@]} == 0 && ${#persistent_idle_lines[@]} == 0 )); then
  echo "No cluster watch alerts for partition '$PARTITION'."
  exit 0
fi

message_sections=()

if (( ${#new_bad_state_lines[@]} > 0 )); then
  message_sections+=("$(printf 'Nodes that entered watched unhealthy states since %s:\n%s' "$previous_check_label" "$(join_lines new_bad_state_lines)")")
fi

if (( ${#persistent_idle_lines[@]} > 0 )); then
  message_sections+=("$(printf 'Nodes that remained idle across consecutive checks:\n%s' "$(join_lines persistent_idle_lines)")")
fi

alert_message=$(printf 'Partition: %s\nHost: %s\nCurrent check: %s' \
  "$PARTITION" \
  "$(hostname)" \
  "$(date --iso-8601=seconds)")

for section in "${message_sections[@]}"; do
  alert_message+=$'\n\n'
  alert_message+="$section"
done

TITLE="Soofi Cluster Alert" \
COLOR="attention" \
MESSAGE="$alert_message" \
"$ALERT_SCRIPT"

echo "Cluster watch alert sent for partition '$PARTITION'."
