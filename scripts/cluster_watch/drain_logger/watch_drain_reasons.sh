#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  watch_drain_reasons.sh

This script snapshots `sinfo` node states across the `all` and `dev`
partitions, compares them to the previous run, and appends a log entry when a
node newly enters a watched drain-like state such as `drain`, `drain*`, or
`drng`.

For every new drain event, the script:
  - runs `scontrol show node <node>` and extracts the current `Reason=`
  - looks for `JobId=<id>` inside the reason
  - when a job id is present, runs `sacct` and logs JobID, JobName, User,
    State, Start, and End for that job

Environment variables:
  PARTITIONS         Comma-separated Slurm partitions to inspect.
                     Default: `all,dev`
  SINFO_BIN          Path to the `sinfo` binary. Default: `sinfo`
  SCONTROL_BIN       Path to the `scontrol` binary. Default: `scontrol`
  SACCT_BIN          Path to the `sacct` binary. Default: `sacct`
  STATE_DIR          Directory for persisted watcher state and logs.
                     Default: `${XDG_STATE_HOME:-$HOME/.local/state}/soofi-cluster-watch/drain-logger`
  STATE_FILE         Override the persisted state file path.
                     Default: `<STATE_DIR>/last_node_states.tsv`
  TIMESTAMP_FILE     Override the timestamp file path.
                     Default: `<STATE_DIR>/last_check_timestamp.txt`
  LOG_FILE           Override the drain event log path.
                     Default: `<STATE_DIR>/drain_events.log`
  WATCH_STATES_CSV   Comma-separated short Slurm states to treat as drain-like.
                     Default: `drain,drain*,drng,drng*`

Examples:
  watch_drain_reasons.sh

  PARTITIONS='all,dev,pretraining-512' \
  WATCH_STATES_CSV='drain,drain*,drng,drng*,down,down*' \
  watch_drain_reasons.sh
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARTITIONS="${PARTITIONS:-all,dev}"
SINFO_BIN="${SINFO_BIN:-sinfo}"
SCONTROL_BIN="${SCONTROL_BIN:-scontrol}"
SACCT_BIN="${SACCT_BIN:-sacct}"
STATE_DIR="${STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/soofi-cluster-watch/drain-logger}"
STATE_FILE="${STATE_FILE:-${STATE_DIR}/last_node_states.tsv}"
TIMESTAMP_FILE="${TIMESTAMP_FILE:-${STATE_DIR}/last_check_timestamp.txt}"
LOG_FILE="${LOG_FILE:-${STATE_DIR}/drain_events.log}"
WATCH_STATES_CSV="${WATCH_STATES_CSV:-drain,drain*,drng,drng*}"

if ! command -v "$SINFO_BIN" >/dev/null 2>&1; then
  echo "Error: sinfo binary not found: $SINFO_BIN" >&2
  exit 1
fi

if ! command -v "$SCONTROL_BIN" >/dev/null 2>&1; then
  echo "Error: scontrol binary not found: $SCONTROL_BIN" >&2
  exit 1
fi

if ! command -v "$SACCT_BIN" >/dev/null 2>&1; then
  echo "Error: sacct binary not found: $SACCT_BIN" >&2
  exit 1
fi

mkdir -p "$STATE_DIR"
touch "$LOG_FILE"

trim_whitespace() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s\n' "$value"
}

normalize_partition() {
  local partition="$1"
  partition="$(trim_whitespace "$partition")"
  partition="${partition%\*}"
  printf '%s\n' "$partition"
}

append_csv_unique() {
  local existing="$1"
  local item="$2"
  local normalized_existing=",${existing},"

  if [[ -z "$existing" ]]; then
    printf '%s\n' "$item"
    return 0
  fi

  if [[ "$normalized_existing" == *",${item},"* ]]; then
    printf '%s\n' "$existing"
    return 0
  fi

  printf '%s,%s\n' "$existing" "$item"
}

IFS=',' read -r -a watched_state_patterns <<< "$WATCH_STATES_CSV"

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

extract_scontrol_reason() {
  local scontrol_output="$1"

  printf '%s\n' "$scontrol_output" \
    | awk '/^[[:space:]]*Reason=/{sub(/^[[:space:]]*Reason=/, ""); print; exit}'
}

extract_job_id() {
  local reason="$1"

  if [[ "$reason" =~ JobId=([0-9]+) ]]; then
    printf '%s\n' "${BASH_REMATCH[1]}"
    return 0
  fi

  return 1
}

format_sacct_summary() {
  local job_id="$1"
  local sacct_output=""
  local selected_job_id=""
  local selected_job_name=""
  local selected_user=""
  local selected_state=""
  local selected_start=""
  local selected_end=""
  local record_job_id=""
  local record_job_name=""
  local record_user=""
  local record_state=""
  local record_start=""
  local record_end=""

  sacct_output="$($SACCT_BIN -j "$job_id" -X --parsable2 -n -o JobID,JobName%100,User%30,State,Start,End 2>/dev/null || true)"

  while IFS='|' read -r record_job_id record_job_name record_user record_state record_start record_end; do
    [[ -n "$record_job_id" ]] || continue

    if [[ -z "$selected_job_id" || "$record_job_id" == "$job_id" ]]; then
      selected_job_id="$record_job_id"
      selected_job_name="$record_job_name"
      selected_user="$record_user"
      selected_state="$record_state"
      selected_start="$record_start"
      selected_end="$record_end"
    fi

    if [[ "$record_job_id" == "$job_id" ]]; then
      break
    fi
  done <<< "$sacct_output"

  if [[ -z "$selected_job_id" ]]; then
    return 1
  fi

  printf 'JobID=%s | JobName=%s | User=%s | State=%s | Start=%s | End=%s\n' \
    "$selected_job_id" \
    "${selected_job_name:-unknown}" \
    "${selected_user:-unknown}" \
    "${selected_state:-unknown}" \
    "${selected_start:-unknown}" \
    "${selected_end:-unknown}"
}

current_state_file="$(mktemp)"
cleanup() {
  rm -f "$current_state_file"
}
trap cleanup EXIT

"$SINFO_BIN" -p "$PARTITIONS" -N -h -o '%P|%N|%t' \
  | awk -F'|' 'NF >= 3 && $1 != "" && $2 != "" && $3 != "" { print $1 "\t" $2 "\t" $3 }' \
  | sort -u > "$current_state_file"

if [[ ! -s "$current_state_file" ]]; then
  echo "Error: no node states were returned by sinfo for partitions: $PARTITIONS" >&2
  exit 1
fi

declare -A current_states=()
declare -A current_partitions=()
declare -A previous_states=()
had_previous_state=false

while IFS=$'\t' read -r partition node state; do
  [[ -n "$node" ]] || continue

  partition="$(normalize_partition "$partition")"
  current_states["$node"]="$state"
  current_partitions["$node"]="$(append_csv_unique "${current_partitions[$node]:-}" "$partition")"
done < "$current_state_file"

printf '' > "$current_state_file"
for node in "${!current_states[@]}"; do
  printf '%s\t%s\t%s\n' "$node" "${current_partitions[$node]}" "${current_states[$node]}"
done | sort -u > "$current_state_file"

if [[ -s "$STATE_FILE" ]]; then
  had_previous_state=true
  while IFS=$'\t' read -r node partitions state; do
    [[ -n "$node" ]] || continue
    previous_states["$node"]="$state"
  done < "$STATE_FILE"
fi

newly_drained_nodes=()

if [[ "$had_previous_state" == true ]]; then
  while IFS=$'\t' read -r node partitions current_state; do
    previous_state="${previous_states[$node]:-}"

    if matches_watched_state "$current_state"; then
      if ! matches_watched_state "$previous_state"; then
        newly_drained_nodes+=("$node")
      fi
    fi
  done < "$current_state_file"
fi

cp "$current_state_file" "$STATE_FILE"
current_check_timestamp="$(date --iso-8601=seconds)"
printf '%s\n' "$current_check_timestamp" > "$TIMESTAMP_FILE"

if [[ "$had_previous_state" == false ]]; then
  echo "Initialized drain logger state for partitions '$PARTITIONS'."
  exit 0
fi

if (( ${#newly_drained_nodes[@]} == 0 )); then
  echo "No new drain events detected for partitions '$PARTITIONS'."
  exit 0
fi

for node in "${newly_drained_nodes[@]}"; do
  previous_state="${previous_states[$node]:-unknown}"
  current_state="${current_states[$node]}"
  partitions="${current_partitions[$node]}"
  scontrol_output=""
  reason=""
  job_id=""
  sacct_summary=""

  scontrol_output="$($SCONTROL_BIN show node "$node" 2>/dev/null || true)"
  reason="$(extract_scontrol_reason "$scontrol_output")"
  reason="${reason:-Reason unavailable}"

  if job_id="$(extract_job_id "$reason" 2>/dev/null)"; then
    sacct_summary="$(format_sacct_summary "$job_id" || true)"
  fi

  {
    printf '=== %s ===\n' "$current_check_timestamp"
    printf 'Node: %s\n' "$node"
    printf 'Partitions: %s\n' "$partitions"
    printf 'State transition: %s -> %s\n' "$previous_state" "$current_state"
    printf 'Reason: %s\n' "$reason"
    if [[ -n "$job_id" ]]; then
      printf 'JobId: %s\n' "$job_id"
    fi
    if [[ -n "$sacct_summary" ]]; then
      printf 'sacct: %s\n' "$sacct_summary"
    fi
    printf '\n'
  } >> "$LOG_FILE"
done

echo "Logged ${#newly_drained_nodes[@]} new drain event(s) to '$LOG_FILE'."
