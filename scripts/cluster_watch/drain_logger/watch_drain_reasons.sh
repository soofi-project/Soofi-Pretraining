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
  - logs ended jobs that were last seen on the drained node and had not yet
    been cleared by a later successful job start on that node

Environment variables:
  PARTITIONS         Comma-separated Slurm partitions to inspect.
                     Default: `all,dev`
  SINFO_BIN          Path to the `sinfo` binary. Default: `sinfo`
  SCONTROL_BIN       Path to the `scontrol` binary. Default: `scontrol`
  SQUEUE_BIN         Path to the `squeue` binary. Default: `squeue`
  SACCT_BIN          Path to the `sacct` binary. Default: `sacct`
  STATE_DIR          Directory for persisted watcher state and logs.
                     Default: `${XDG_STATE_HOME:-$HOME/.local/state}/soofi-cluster-watch/drain-logger`
  STATE_FILE         Override the persisted state file path.
                     Default: `<STATE_DIR>/last_node_states.tsv`
  JOB_STATE_FILE     Override the persisted job/node memory file path.
                     Default: `<STATE_DIR>/job_node_memory.psv`
  TIMESTAMP_FILE     Override the timestamp file path.
                     Default: `<STATE_DIR>/last_check_timestamp.txt`
  LOG_FILE           Override the drain event log path.
                     Default: `<STATE_DIR>/drain_events.log`
  WATCH_STATES_CSV   Comma-separated short Slurm states to treat as drain-like.
                     Default: `drain,drain*,drng,drng*`
  AUTO_UNDRAIN_ENABLED
                     When `true`, automatically runs
                     `sudo scontrol update "NodeName=<node>" State=RESUME`
                     for newly drained nodes unless the node is temporarily
                     blocked after repeated redrains.
                     Default: `false`
  AUTO_UNDRAIN_SUDO_BIN
                     Path to the `sudo` binary used for auto-undrain.
                     Default: `sudo`
  AUTO_UNDRAIN_STATE_FILE
                     Override the persisted auto-undrain tracker state file.
                     Default: `<STATE_DIR>/auto_undrain_state.psv`

Examples:
  watch_drain_reasons.sh

  PARTITIONS='all,dev,pretraining-512' \
  WATCH_STATES_CSV='drain,drain*,drng,drng*,down,down*' \
  watch_drain_reasons.sh

  AUTO_UNDRAIN_ENABLED=true \
  watch_drain_reasons.sh
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTO_UNDRAIN_LIB="${SCRIPT_DIR}/auto_undrain_lib.sh"
PARTITIONS="${PARTITIONS:-all,dev}"
SINFO_BIN="${SINFO_BIN:-sinfo}"
SCONTROL_BIN="${SCONTROL_BIN:-scontrol}"
SQUEUE_BIN="${SQUEUE_BIN:-squeue}"
SACCT_BIN="${SACCT_BIN:-sacct}"
STATE_DIR="${STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/soofi-cluster-watch/drain-logger}"
STATE_FILE="${STATE_FILE:-${STATE_DIR}/last_node_states.tsv}"
JOB_STATE_FILE="${JOB_STATE_FILE:-${STATE_DIR}/job_node_memory.psv}"
TIMESTAMP_FILE="${TIMESTAMP_FILE:-${STATE_DIR}/last_check_timestamp.txt}"
LOG_FILE="${LOG_FILE:-${STATE_DIR}/drain_events.log}"
WATCH_STATES_CSV="${WATCH_STATES_CSV:-drain,drain*,drng,drng*}"

if [[ ! -f "$AUTO_UNDRAIN_LIB" ]]; then
  echo "Error: auto-undrain helper not found: $AUTO_UNDRAIN_LIB" >&2
  exit 1
fi

# shellcheck source=/dev/null
source "$AUTO_UNDRAIN_LIB"

if ! command -v "$SINFO_BIN" >/dev/null 2>&1; then
  echo "Error: sinfo binary not found: $SINFO_BIN" >&2
  exit 1
fi

if ! command -v "$SCONTROL_BIN" >/dev/null 2>&1; then
  echo "Error: scontrol binary not found: $SCONTROL_BIN" >&2
  exit 1
fi

if ! command -v "$SQUEUE_BIN" >/dev/null 2>&1; then
  echo "Error: squeue binary not found: $SQUEUE_BIN" >&2
  exit 1
fi

if ! command -v "$SACCT_BIN" >/dev/null 2>&1; then
  echo "Error: sacct binary not found: $SACCT_BIN" >&2
  exit 1
fi

mkdir -p "$STATE_DIR"
touch "$LOG_FILE"

auto_undrain_init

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

  [[ -n "$item" ]] || {
    printf '%s\n' "$existing"
    return 0
  }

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

csv_contains() {
  local existing="$1"
  local item="$2"

  [[ -n "$item" ]] || return 1
  [[ ",${existing}," == *",${item},"* ]]
}

remove_csv_item() {
  local existing="$1"
  local item="$2"
  local result=""
  local value
  local -a values=()

  IFS=',' read -r -a values <<< "$existing"
  for value in "${values[@]}"; do
    [[ -n "$value" ]] || continue
    [[ "$value" != "$item" ]] || continue
    result="$(append_csv_unique "$result" "$value")"
  done

  printf '%s\n' "$result"
}

sanitize_state_field() {
  local value="$1"

  value="${value//$'\t'/ }"
  value="${value//$'\r'/ }"
  value="${value//$'\n'/ }"
  value="${value//|/ }"
  printf '%s\n' "$value"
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

expand_nodelist() {
  local nodelist="$1"

  "$SCONTROL_BIN" show hostnames "$nodelist" 2>/dev/null || printf '%s\n' "$nodelist"
}

format_stored_job_summary() {
  local job_id="$1"

  printf 'JobID=%s | JobName=%s | User=%s | LastSqueueState=%s | Start=%s | LastSeen=%s | RememberedNodes=%s\n' \
    "$job_id" \
    "${remembered_job_names[$job_id]:-unknown}" \
    "${remembered_job_users[$job_id]:-unknown}" \
    "${remembered_job_states[$job_id]:-unknown}" \
    "${remembered_job_starts[$job_id]:-unknown}" \
    "${remembered_job_last_seen[$job_id]:-unknown}" \
    "${remembered_job_nodes[$job_id]:-unknown}"
}

remove_remembered_node() {
  local node="$1"
  local job_id

  for job_id in "${!remembered_job_nodes[@]}"; do
    remembered_job_nodes["$job_id"]="$(remove_csv_item "${remembered_job_nodes[$job_id]}" "$node")"

    if [[ -z "${remembered_job_nodes[$job_id]}" ]]; then
      unset 'remembered_job_nodes[$job_id]'
      unset 'remembered_job_names[$job_id]'
      unset 'remembered_job_users[$job_id]'
      unset 'remembered_job_states[$job_id]'
      unset 'remembered_job_starts[$job_id]'
      unset 'remembered_job_last_seen[$job_id]'
    fi
  done
}

write_job_state_file() {
  local output_file="$1"
  local job_id

  {
    for job_id in "${!current_job_nodes[@]}"; do
      printf '%s|%s|%s|%s|%s|%s|%s|%s\n' \
        "$(sanitize_state_field "$job_id")" \
        "$(sanitize_state_field "${current_job_names[$job_id]:-unknown}")" \
        "$(sanitize_state_field "${current_job_users[$job_id]:-unknown}")" \
        "$(sanitize_state_field "${current_job_states[$job_id]:-unknown}")" \
        "$(sanitize_state_field "${current_job_starts[$job_id]:-unknown}")" \
        "$(sanitize_state_field "$current_check_timestamp")" \
        "$(sanitize_state_field "${current_job_nodes[$job_id]}")" \
        ""
    done

    for job_id in "${!remembered_job_nodes[@]}"; do
      [[ -z "${current_job_nodes[$job_id]:-}" ]] || continue
      [[ -n "${remembered_job_nodes[$job_id]}" ]] || continue

      printf '%s|%s|%s|%s|%s|%s|%s|%s\n' \
        "$(sanitize_state_field "$job_id")" \
        "$(sanitize_state_field "${remembered_job_names[$job_id]:-unknown}")" \
        "$(sanitize_state_field "${remembered_job_users[$job_id]:-unknown}")" \
        "$(sanitize_state_field "${remembered_job_states[$job_id]:-unknown}")" \
        "$(sanitize_state_field "${remembered_job_starts[$job_id]:-unknown}")" \
        "$(sanitize_state_field "${remembered_job_last_seen[$job_id]:-unknown}")" \
        "" \
        "$(sanitize_state_field "${remembered_job_nodes[$job_id]}")"
    done
  } | sort -u > "$output_file"
}

persist_state_files() {
  local auto_undrain_output_file="$1"

  write_job_state_file "$next_job_state_file"
  cp "$next_job_state_file" "$JOB_STATE_FILE"
  auto_undrain_write_state_file "$auto_undrain_output_file"
  cp "$auto_undrain_output_file" "$AUTO_UNDRAIN_STATE_FILE"
}

current_state_file="$(mktemp)"
current_squeue_file="$(mktemp)"
next_job_state_file="$(mktemp)"
next_auto_undrain_state_file="$(mktemp)"
cleanup() {
  rm -f "$current_state_file" "$current_squeue_file" "$next_job_state_file" "$next_auto_undrain_state_file"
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
declare -A previous_job_ids=()
declare -A previous_job_names=()
declare -A previous_job_users=()
declare -A previous_job_states=()
declare -A previous_job_starts=()
declare -A previous_job_last_seen=()
declare -A previous_job_active_nodes=()
declare -A previous_job_remembered_nodes=()
declare -A current_job_names=()
declare -A current_job_users=()
declare -A current_job_states=()
declare -A current_job_starts=()
declare -A current_job_nodes=()
declare -A node_current_jobs=()
declare -A node_new_job_started=()
declare -A remembered_job_names=()
declare -A remembered_job_users=()
declare -A remembered_job_states=()
declare -A remembered_job_starts=()
declare -A remembered_job_last_seen=()
declare -A remembered_job_nodes=()
had_previous_state=false

while IFS=$'\t' read -r partition node state; do
  [[ -n "$node" ]] || continue

  partition="$(normalize_partition "$partition")"
  current_states["$node"]="$state"
  current_partitions["$node"]="$(append_csv_unique "${current_partitions[$node]:-}" "$partition")"
done < "$current_state_file"

printf '' > "$current_state_file"
for node in "${!current_states[@]}"; do
  if matches_watched_state "${current_states[$node]}"; then
    auto_undrain_record_observation "$node" true
  else
    auto_undrain_record_observation "$node" false
  fi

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

current_check_timestamp="$(date --iso-8601=seconds)"

if [[ -s "$JOB_STATE_FILE" ]]; then
  while IFS='|' read -r job_id job_name job_user job_state job_start job_last_seen active_nodes remembered_nodes; do
    [[ -n "$job_id" ]] || continue

    previous_job_ids["$job_id"]=true
    previous_job_names["$job_id"]="$job_name"
    previous_job_users["$job_id"]="$job_user"
    previous_job_states["$job_id"]="$job_state"
    previous_job_starts["$job_id"]="$job_start"
    previous_job_last_seen["$job_id"]="$job_last_seen"
    previous_job_active_nodes["$job_id"]="${active_nodes:-}"
    previous_job_remembered_nodes["$job_id"]="${remembered_nodes:-}"
  done < "$JOB_STATE_FILE"
fi

"$SQUEUE_BIN" -p "$PARTITIONS" -h -t R -o '%i|%j|%u|%T|%S|%N' > "$current_squeue_file"

while IFS='|' read -r job_id job_name job_user job_state job_start nodelist; do
  [[ -n "$job_id" ]] || continue
  [[ -n "$nodelist" ]] || continue
  [[ "$nodelist" != "N/A" && "$nodelist" != "(null)" && "$nodelist" != "None" ]] || continue

  while IFS= read -r node; do
    [[ -n "$node" ]] || continue
    [[ -n "${current_states[$node]:-}" ]] || continue

    current_job_nodes["$job_id"]="$(append_csv_unique "${current_job_nodes[$job_id]:-}" "$node")"
    node_current_jobs["$node"]="$(append_csv_unique "${node_current_jobs[$node]:-}" "$job_id")"
  done < <(expand_nodelist "$nodelist")

  [[ -n "${current_job_nodes[$job_id]:-}" ]] || continue
  current_job_names["$job_id"]="$job_name"
  current_job_users["$job_id"]="$job_user"
  current_job_states["$job_id"]="$job_state"
  current_job_starts["$job_id"]="$job_start"
done < "$current_squeue_file"

for job_id in "${!current_job_nodes[@]}"; do
  IFS=',' read -r -a job_nodes <<< "${current_job_nodes[$job_id]}"
  for node in "${job_nodes[@]}"; do
    [[ -n "$node" ]] || continue
    if ! csv_contains "${previous_job_active_nodes[$job_id]:-}" "$node"; then
      node_new_job_started["$node"]=true
    fi
  done
done

for job_id in "${!previous_job_ids[@]}"; do
  [[ -z "${current_job_nodes[$job_id]:-}" ]] || continue

  remembered_nodes="${previous_job_remembered_nodes[$job_id]:-}"
  IFS=',' read -r -a job_nodes <<< "${previous_job_active_nodes[$job_id]:-}"
  for node in "${job_nodes[@]}"; do
    [[ -n "$node" ]] || continue
    remembered_nodes="$(append_csv_unique "$remembered_nodes" "$node")"
  done

  [[ -n "$remembered_nodes" ]] || continue
  remembered_job_nodes["$job_id"]="$remembered_nodes"
  remembered_job_names["$job_id"]="${previous_job_names[$job_id]:-unknown}"
  remembered_job_users["$job_id"]="${previous_job_users[$job_id]:-unknown}"
  remembered_job_states["$job_id"]="${previous_job_states[$job_id]:-unknown}"
  remembered_job_starts["$job_id"]="${previous_job_starts[$job_id]:-unknown}"
  remembered_job_last_seen["$job_id"]="${previous_job_last_seen[$job_id]:-unknown}"
done

for node in "${!node_new_job_started[@]}"; do
  if ! matches_watched_state "${current_states[$node]:-}"; then
    remove_remembered_node "$node"
  fi
done

cp "$current_state_file" "$STATE_FILE"
printf '%s\n' "$current_check_timestamp" > "$TIMESTAMP_FILE"

if [[ "$had_previous_state" == false ]]; then
  persist_state_files "$next_auto_undrain_state_file"
  echo "Initialized drain logger state for partitions '$PARTITIONS'."
  exit 0
fi

if (( ${#newly_drained_nodes[@]} == 0 )); then
  persist_state_files "$next_auto_undrain_state_file"
  echo "No new drain events detected for partitions '$PARTITIONS'."
  exit 0
fi

auto_undrain_success_count=0
auto_undrain_failure_count=0
auto_undrain_skip_count=0

for node in "${newly_drained_nodes[@]}"; do
  previous_state="${previous_states[$node]:-unknown}"
  current_state="${current_states[$node]}"
  partitions="${current_partitions[$node]}"
  scontrol_output=""
  reason=""
  job_id=""
  sacct_summary=""
  remembered_job_id=""
  remembered_summary=""
  auto_undrain_status="$(auto_undrain_describe_status "$node")"
  auto_undrain_action=""
  node_remembered_jobs=()

  for remembered_job_id in "${!remembered_job_nodes[@]}"; do
    if csv_contains "${remembered_job_nodes[$remembered_job_id]}" "$node"; then
      node_remembered_jobs+=("$remembered_job_id")
    fi
  done

  scontrol_output="$($SCONTROL_BIN show node "$node" 2>/dev/null || true)"
  reason="$(extract_scontrol_reason "$scontrol_output")"
  reason="${reason:-Reason unavailable}"

  if job_id="$(extract_job_id "$reason" 2>/dev/null)"; then
    sacct_summary="$(format_sacct_summary "$job_id" || true)"
  fi

  if [[ "$AUTO_UNDRAIN_ENABLED" == true ]]; then
    if auto_undrain_attempt_resume "$node"; then
      auto_undrain_action="$AUTO_UNDRAIN_LAST_ACTION"
      auto_undrain_success_count=$((auto_undrain_success_count + 1))
    else
      auto_undrain_action="$AUTO_UNDRAIN_LAST_ACTION"
      if [[ "$auto_undrain_action" == skipped:* ]]; then
        auto_undrain_skip_count=$((auto_undrain_skip_count + 1))
      else
        auto_undrain_failure_count=$((auto_undrain_failure_count + 1))
      fi
    fi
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
    if (( ${#node_remembered_jobs[@]} > 0 )); then
      printf 'Remembered jobs on node before drain:\n'
      for remembered_job_id in "${node_remembered_jobs[@]}"; do
        remembered_summary="$(format_sacct_summary "$remembered_job_id" || format_stored_job_summary "$remembered_job_id")"
        printf '  - %s\n' "$remembered_summary"
      done
    fi
    if [[ "$AUTO_UNDRAIN_ENABLED" == true ]]; then
      printf 'Auto-undrain status: %s\n' "$auto_undrain_status"
      printf 'Auto-undrain action: %s\n' "${auto_undrain_action:-not attempted}"
    fi
    printf '\n'
  } >> "$LOG_FILE"

  remove_remembered_node "$node"
done

persist_state_files "$next_auto_undrain_state_file"

if [[ "$AUTO_UNDRAIN_ENABLED" == true ]]; then
  echo "Auto-undrain results: ${auto_undrain_success_count} resumed, ${auto_undrain_skip_count} skipped, ${auto_undrain_failure_count} failed."
fi
echo "Logged ${#newly_drained_nodes[@]} new drain event(s) to '$LOG_FILE'."
