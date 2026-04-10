#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  watch_cluster_nodes.sh

This script snapshots `sinfo` node states for the `all` partition, compares them
to the previous run, and sends Teams alerts when:
  - a node newly enters a watched bad state such as `drain`, `down`, or `drng`
  - nodes were `idle` on the previous check and are still `idle` now
  - filesystem usage on `/data` reaches 99% or higher

Nodes listed in `IGNORE_NODELIST` are excluded from all checks, state tracking,
and alerts.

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
  WATCH_NODELIST    Slurm-style nodelist of nodes to include in monitoring.
                    When non-empty, only these nodes are watched.
                    Overrides `WATCH_NODELIST_FILE` when set.
                    Default: empty
  WATCH_NODELIST_FILE
                    Path to a file containing the default watch nodelist.
                    Supports comma-separated and/or newline-separated entries.
                    Default: `/data/results/mission_control/node_watch_list.txt`
  IGNORE_NODELIST   Slurm-style nodelist of nodes to ignore entirely.
                    Default: the configured DGX ignore list in this script
  DATA_MOUNT        Filesystem path to monitor for disk usage. Default: `/data`
  DATA_USAGE_ALERT_PERCENT
                    Alert threshold for filesystem usage percent.
                    Default: `99`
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
WATCH_NODELIST_FILE="${WATCH_NODELIST_FILE:-/data/results/mission_control/node_watch_list.txt}"
WATCH_NODELIST="${WATCH_NODELIST:-}"
IGNORE_NODELIST_DEFAULT=''
IGNORE_NODELIST="${IGNORE_NODELIST:-$IGNORE_NODELIST_DEFAULT}"
DATA_MOUNT="${DATA_MOUNT:-/data}"
DATA_USAGE_ALERT_PERCENT="${DATA_USAGE_ALERT_PERCENT:-99}"
ALERT_SCRIPT="${ALERT_SCRIPT:-${SCRIPT_DIR}/teams_alert.sh}"

if ! command -v "$SINFO_BIN" >/dev/null 2>&1; then
  echo "Error: sinfo binary not found: $SINFO_BIN" >&2
  exit 1
fi

if [[ ! -x "$ALERT_SCRIPT" ]]; then
  echo "Error: alert script is not executable: $ALERT_SCRIPT" >&2
  exit 1
fi

if [[ ! "$DATA_USAGE_ALERT_PERCENT" =~ ^[0-9]+$ ]]; then
  echo "Error: DATA_USAGE_ALERT_PERCENT must be an integer: $DATA_USAGE_ALERT_PERCENT" >&2
  exit 1
fi

mkdir -p "$STATE_DIR"

trim_whitespace() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s\n' "$value"
}

load_nodelist_from_file() {
  local file_path="$1"

  if [[ ! -f "$file_path" ]]; then
    printf '%s' ""
    return 0
  fi

  awk '
    {
      gsub(/\r/, "")
      sub(/[[:space:]]*#.*/, "")
      gsub(/^[[:space:]]+|[[:space:]]+$/, "")
      if ($0 != "") {
        gsub(/[[:space:]]*,[[:space:]]*/, ",")
        print
      }
    }
  ' "$file_path" | paste -sd, -
}

if [[ -z "$WATCH_NODELIST" ]]; then
  WATCH_NODELIST="$(load_nodelist_from_file "$WATCH_NODELIST_FILE")"
fi

split_nodelist_entries() {
  local input="$1"
  local -n entries_ref=$2
  local char=""
  local current=""
  local depth=0
  local index

  entries_ref=()

  for (( index = 0; index < ${#input}; index += 1 )); do
    char="${input:index:1}"

    case "$char" in
      '[')
        depth=$((depth + 1))
        current+="$char"
        ;;
      ']')
        if (( depth > 0 )); then
          depth=$((depth - 1))
        fi
        current+="$char"
        ;;
      ',')
        if (( depth == 0 )); then
          current="$(trim_whitespace "$current")"
          if [[ -n "$current" ]]; then
            entries_ref+=("$current")
          fi
          current=""
        else
          current+="$char"
        fi
        ;;
      *)
        current+="$char"
        ;;
    esac
  done

  current="$(trim_whitespace "$current")"
  if [[ -n "$current" ]]; then
    entries_ref+=("$current")
  fi
}

append_range_values() {
  local spec="$1"
  local -n values_ref=$2
  local start=""
  local end=""
  local width=0
  local value

  if [[ "$spec" =~ ^([0-9]+)-([0-9]+)$ ]]; then
    start="${BASH_REMATCH[1]}"
    end="${BASH_REMATCH[2]}"
    width=${#start}
    if (( ${#end} > width )); then
      width=${#end}
    fi

    if (( 10#$start <= 10#$end )); then
      for (( value = 10#$start; value <= 10#$end; value += 1 )); do
        printf -v value '%0*d' "$width" "$value"
        values_ref+=("$value")
      done
    else
      for (( value = 10#$start; value >= 10#$end; value -= 1 )); do
        printf -v value '%0*d' "$width" "$value"
        values_ref+=("$value")
      done
    fi
    return
  fi

  values_ref+=("$spec")
}

expand_node_expression() {
  local expression="$1"
  local output_array_name="$2"
  local -n output_array_ref="$output_array_name"
  local prefix=""
  local bracket_and_rest=""
  local range_spec=""
  local suffix=""
  local range_parts=()
  local range_part=""
  local expanded_parts=()
  local expanded_part=""

  if [[ "$expression" != *'['* ]]; then
    output_array_ref+=("$expression")
    return
  fi

  prefix="${expression%%[*}"
  bracket_and_rest="${expression#*[}"
  range_spec="${bracket_and_rest%%]*}"
  suffix="${bracket_and_rest#*]}"

  IFS=',' read -r -a range_parts <<< "$range_spec"
  for range_part in "${range_parts[@]}"; do
    range_part="$(trim_whitespace "$range_part")"
    [[ -n "$range_part" ]] || continue

    expanded_parts=()
    append_range_values "$range_part" expanded_parts

    for expanded_part in "${expanded_parts[@]}"; do
      expand_node_expression "${prefix}${expanded_part}${suffix}" "$output_array_name"
    done
  done
}

declare -A ignored_nodes=()
build_node_set() {
  local input="$1"
  local output_array_name="$2"
  local -n output_array_ref="$output_array_name"
  local entries=()
  local entry=""
  local expanded_nodes=()
  local expanded_node=""

  output_array_ref=()

  [[ -n "$input" ]] || return 0

  split_nodelist_entries "$input" entries

  for entry in "${entries[@]}"; do
    expanded_nodes=()
    expand_node_expression "$entry" expanded_nodes

    for expanded_node in "${expanded_nodes[@]}"; do
      output_array_ref["$expanded_node"]=1
    done
  done
}

declare -A watched_nodes=()
watch_nodes_restricted=false

if [[ -n "$WATCH_NODELIST" ]]; then
  build_node_set "$WATCH_NODELIST" watched_nodes
  if (( ${#watched_nodes[@]} > 0 )); then
    watch_nodes_restricted=true
  fi
fi

build_node_set "$IGNORE_NODELIST" ignored_nodes

should_watch_node() {
  local node="$1"

  if [[ -n "${ignored_nodes[$node]:-}" ]]; then
    return 1
  fi

  if [[ "$watch_nodes_restricted" == true && -z "${watched_nodes[$node]:-}" ]]; then
    return 1
  fi

  return 0
}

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
  if ! should_watch_node "$node"; then
    continue
  fi
  current_states["$node"]="$state"
done < "$current_state_file"

printf '' > "$current_state_file"
for node in "${!current_states[@]}"; do
  printf '%s\t%s\n' "$node" "${current_states[$node]}"
done | sort -u > "$current_state_file"

if [[ ! -s "$current_state_file" ]]; then
  echo "Error: all node states were filtered out by WATCH_NODELIST/IGNORE_NODELIST for partition: $PARTITION" >&2
  exit 1
fi

previous_check_label="previous check"
if [[ -f "$TIMESTAMP_FILE" ]]; then
  previous_check_label="$(head -n 1 "$TIMESTAMP_FILE")"
fi

had_previous_state=false
if [[ -f "$STATE_FILE" ]]; then
  had_previous_state=true
  while IFS=$'\t' read -r node state; do
    [[ -n "$node" ]] || continue
    if ! should_watch_node "$node"; then
      continue
    fi
    previous_states["$node"]="$state"
  done < "$STATE_FILE"
fi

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
persistent_idle_count=0
data_usage_percent="$(df -P "$DATA_MOUNT" | awk 'NR == 2 { gsub(/%/, "", $5); print $5 }')"

if [[ -z "$data_usage_percent" || ! "$data_usage_percent" =~ ^[0-9]+$ ]]; then
  echo "Error: failed to determine filesystem usage for: $DATA_MOUNT" >&2
  exit 1
fi

if [[ "$had_previous_state" == true ]]; then
  while IFS=$'\t' read -r node current_state; do
    previous_state="${previous_states[$node]:-}"

    if matches_watched_state "$current_state"; then
      if ! matches_watched_state "$previous_state"; then
        new_bad_state_lines+=("- ${node}: ${previous_state:-unknown} -> ${current_state}")
      fi
    fi

    if [[ "$previous_state" == "idle" && "$current_state" == "idle" ]]; then
      ((persistent_idle_count += 1))
    fi
  done < "$current_state_file"
fi

cp "$current_state_file" "$STATE_FILE"
current_check_timestamp="$(date --iso-8601=seconds)"
printf '%s\n' "$current_check_timestamp" > "$TIMESTAMP_FILE"

data_usage_alert=false
if (( data_usage_percent >= DATA_USAGE_ALERT_PERCENT )); then
  data_usage_alert=true
fi

if (( ${#new_bad_state_lines[@]} == 0 && persistent_idle_count == 0 )) && [[ "$data_usage_alert" == false ]]; then
  echo "No cluster watch alerts for partition '$PARTITION'."
  exit 0
fi

message_sections=()

if (( ${#new_bad_state_lines[@]} > 0 )); then
  message_sections+=("$(printf 'Nodes that entered watched unhealthy states since %s:\n%s' "$previous_check_label" "$(join_lines new_bad_state_lines)")")
fi

if (( persistent_idle_count > 0 )); then
  message_sections+=("$(printf 'Idle nodes over the last 15 minutes: %d' "$persistent_idle_count")")
fi

if [[ "$data_usage_alert" == true ]]; then
  message_sections+=("$(printf 'Filesystem usage alert: %s is at %s%% (threshold: %s%%)' "$DATA_MOUNT" "$data_usage_percent" "$DATA_USAGE_ALERT_PERCENT")")
fi

alert_message=$(printf 'Partition: %s\nHost: %s\nCurrent check: %s' \
  "$PARTITION" \
  "$(hostname)" \
  "$current_check_timestamp")

for section in "${message_sections[@]}"; do
  alert_message+=$'\n\n'
  alert_message+="$section"
done

TITLE="Soofi Cluster Alert" \
COLOR="attention" \
MESSAGE="$alert_message" \
"$ALERT_SCRIPT"

echo "Cluster watch alert sent for partition '$PARTITION'."
