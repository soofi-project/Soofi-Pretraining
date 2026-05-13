#!/usr/bin/env bash

auto_undrain_normalize_bool() {
  local value="${1:-}"

  case "${value,,}" in
    1|true|yes|on)
      printf 'true\n'
      ;;
    *)
      printf 'false\n'
      ;;
  esac
}

auto_undrain_init() {
  AUTO_UNDRAIN_ENABLED="$(auto_undrain_normalize_bool "${AUTO_UNDRAIN_ENABLED:-false}")"
  AUTO_UNDRAIN_SUDO_BIN="${AUTO_UNDRAIN_SUDO_BIN:-sudo}"
  AUTO_UNDRAIN_STATE_FILE="${AUTO_UNDRAIN_STATE_FILE:-${STATE_DIR}/auto_undrain_state.psv}"

  declare -gA auto_undrain_blocked=()
  declare -gA auto_undrain_blocked_clean_streak=()
  declare -gA auto_undrain_monitor_active=()
  declare -gA auto_undrain_monitor_checks=()
  declare -gA auto_undrain_monitor_redrain_streak=()

  if [[ "$AUTO_UNDRAIN_ENABLED" == true ]]; then
    if ! command -v "$AUTO_UNDRAIN_SUDO_BIN" >/dev/null 2>&1; then
      echo "Error: sudo binary not found: $AUTO_UNDRAIN_SUDO_BIN" >&2
      exit 1
    fi
  fi

  if [[ -s "$AUTO_UNDRAIN_STATE_FILE" ]]; then
    while IFS='|' read -r node blocked clean_streak monitor_active monitor_checks monitor_redrain_streak; do
      [[ -n "$node" ]] || continue

      auto_undrain_blocked["$node"]="${blocked:-0}"
      auto_undrain_blocked_clean_streak["$node"]="${clean_streak:-0}"
      auto_undrain_monitor_active["$node"]="${monitor_active:-0}"
      auto_undrain_monitor_checks["$node"]="${monitor_checks:-0}"
      auto_undrain_monitor_redrain_streak["$node"]="${monitor_redrain_streak:-0}"
    done < "$AUTO_UNDRAIN_STATE_FILE"
  fi
}

auto_undrain_record_observation() {
  local node="$1"
  local is_drained="$2"
  local blocked="${auto_undrain_blocked[$node]:-0}"
  local clean_streak="${auto_undrain_blocked_clean_streak[$node]:-0}"
  local monitor_active="${auto_undrain_monitor_active[$node]:-0}"
  local monitor_checks="${auto_undrain_monitor_checks[$node]:-0}"
  local redrain_streak="${auto_undrain_monitor_redrain_streak[$node]:-0}"

  if [[ "$blocked" == "1" ]]; then
    if [[ "$is_drained" == true ]]; then
      clean_streak=0
    else
      clean_streak=$((clean_streak + 1))
      if (( clean_streak >= 2 )); then
        blocked=0
        clean_streak=0
      fi
    fi

    auto_undrain_blocked["$node"]="$blocked"
    auto_undrain_blocked_clean_streak["$node"]="$clean_streak"
    return 0
  fi

  if [[ "$monitor_active" != "1" ]]; then
    return 0
  fi

  monitor_checks=$((monitor_checks + 1))
  if [[ "$is_drained" == true ]]; then
    redrain_streak=$((redrain_streak + 1))
  else
    redrain_streak=0
  fi

  if (( monitor_checks <= 2 && redrain_streak >= 2 )); then
    auto_undrain_blocked["$node"]=1
    auto_undrain_blocked_clean_streak["$node"]=0
    auto_undrain_monitor_active["$node"]=0
    auto_undrain_monitor_checks["$node"]=0
    auto_undrain_monitor_redrain_streak["$node"]=0
    return 0
  fi

  if (( monitor_checks >= 2 )); then
    monitor_active=0
    monitor_checks=0
    redrain_streak=0
  fi

  auto_undrain_monitor_active["$node"]="$monitor_active"
  auto_undrain_monitor_checks["$node"]="$monitor_checks"
  auto_undrain_monitor_redrain_streak["$node"]="$redrain_streak"
}

auto_undrain_describe_status() {
  local node="$1"

  if [[ "$AUTO_UNDRAIN_ENABLED" != true ]]; then
    printf 'disabled\n'
    return 0
  fi

  if [[ "${auto_undrain_blocked[$node]:-0}" == "1" ]]; then
    printf 'blocked until two clean activations are observed\n'
    return 0
  fi

  if [[ "${auto_undrain_monitor_active[$node]:-0}" == "1" ]]; then
    printf 'monitoring redrains (%s/2 checks used, streak=%s)\n' \
      "${auto_undrain_monitor_checks[$node]:-0}" \
      "${auto_undrain_monitor_redrain_streak[$node]:-0}"
    return 0
  fi

  printf 'eligible\n'
}

auto_undrain_can_resume() {
  local node="$1"

  [[ "$AUTO_UNDRAIN_ENABLED" == true ]] || return 1
  [[ "${auto_undrain_blocked[$node]:-0}" != "1" ]]
}

auto_undrain_attempt_resume() {
  local node="$1"
  local command_output=""

  AUTO_UNDRAIN_LAST_ACTION=""

  if ! auto_undrain_can_resume "$node"; then
    AUTO_UNDRAIN_LAST_ACTION="skipped: $(auto_undrain_describe_status "$node")"
    return 1
  fi

  if command_output="$("$AUTO_UNDRAIN_SUDO_BIN" "$SCONTROL_BIN" update "NodeName=$node" State=RESUME 2>&1)"; then
    if [[ "${auto_undrain_monitor_active[$node]:-0}" != "1" ]]; then
      auto_undrain_monitor_active["$node"]=1
      auto_undrain_monitor_checks["$node"]=0
      auto_undrain_monitor_redrain_streak["$node"]=0
    fi
    auto_undrain_blocked_clean_streak["$node"]=0
    AUTO_UNDRAIN_LAST_ACTION="undrain command issued"
    return 0
  fi

  AUTO_UNDRAIN_LAST_ACTION="command failed: ${command_output:-unknown error}"
  return 1
}

auto_undrain_write_state_file() {
  local output_file="$1"
  local node
  declare -A all_nodes=()

  for node in "${!auto_undrain_blocked[@]}"; do
    all_nodes["$node"]=1
  done
  for node in "${!auto_undrain_blocked_clean_streak[@]}"; do
    all_nodes["$node"]=1
  done
  for node in "${!auto_undrain_monitor_active[@]}"; do
    all_nodes["$node"]=1
  done
  for node in "${!auto_undrain_monitor_checks[@]}"; do
    all_nodes["$node"]=1
  done
  for node in "${!auto_undrain_monitor_redrain_streak[@]}"; do
    all_nodes["$node"]=1
  done

  {
    for node in "${!all_nodes[@]}"; do
      printf '%s|%s|%s|%s|%s|%s\n' \
        "$node" \
        "${auto_undrain_blocked[$node]:-0}" \
        "${auto_undrain_blocked_clean_streak[$node]:-0}" \
        "${auto_undrain_monitor_active[$node]:-0}" \
        "${auto_undrain_monitor_checks[$node]:-0}" \
        "${auto_undrain_monitor_redrain_streak[$node]:-0}"
    done
  } | sort -u > "$output_file"
}