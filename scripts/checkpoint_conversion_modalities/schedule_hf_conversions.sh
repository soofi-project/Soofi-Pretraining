#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  schedule_hf_conversions.sh <input_path> <output_root> [config_path]

Arguments:
  input_path        A Modalities `checkpoints` directory, experiment directory,
                    or run root containing one or more experiment subdirectories.
  output_root       Root where converted Hugging Face checkpoints are written.
  config_path       Optional Modalities config YAML path. Auto-detected by the
                    converter when omitted.

Environment variables:
  SBATCH_SCRIPT       Path to the sbatch wrapper.
                      Default: <this_dir>/convert_checkpoint_to_hf.sh
  SBATCH_BIN          Path to the `sbatch` binary.
                      Default: `sbatch`
  STATE_FILE          File tracking submitted checkpoint paths.
                      Default: <output_root>/.latest_hf_submission
  START_FROM_LATEST   When true and STATE_FILE is missing, initialize the state
                      to all currently finished checkpoints and exit.
                      Default: false
  DRY_RUN             When true, print sbatch commands without submitting.
                      Default: false

Examples:
  schedule_hf_conversions.sh /data/results/modalities/run/checkpoints /data/results/hf_exports/run
  schedule_hf_conversions.sh /data/results/modalities/run /data/results/hf_exports/run /data/results/modalities/run/config_cold.yaml
  START_FROM_LATEST=true schedule_hf_conversions.sh /data/results/modalities/run /data/results/hf_exports/run
USAGE
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage >&2
  exit 1
fi

extract_seen_steps() {
  local checkpoint_name="$1"
  if [[ "$checkpoint_name" =~ -seen_steps_([0-9]+)(-|$) ]]; then
    echo "${BASH_REMATCH[1]}"
    return 0
  fi
  return 1
}

INPUT_PATH="$(realpath "$1")"
OUTPUT_ROOT="$(realpath -m "$2")"
CONFIG_PATH_ARG="${3:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${SCRIPT_DIR}/convert_checkpoint_to_hf.sh}"
SBATCH_BIN="${SBATCH_BIN:-sbatch}"
STATE_FILE="${STATE_FILE:-${OUTPUT_ROOT}/.latest_hf_submission}"
START_FROM_LATEST="${START_FROM_LATEST:-false}"
DRY_RUN="${DRY_RUN:-false}"

if [[ ! -d "$INPUT_PATH" ]]; then
  echo "Error: input path not found: $INPUT_PATH" >&2
  exit 1
fi

if [[ ! -f "$SBATCH_SCRIPT" ]]; then
  echo "Error: sbatch script not found: $SBATCH_SCRIPT" >&2
  exit 1
fi

if [[ "$DRY_RUN" != "true" ]] && ! command -v "$SBATCH_BIN" >/dev/null 2>&1; then
  echo "Error: sbatch binary not found: $SBATCH_BIN" >&2
  exit 1
fi

if [[ -n "$CONFIG_PATH_ARG" ]]; then
  CONFIG_PATH_ARG="$(realpath "$CONFIG_PATH_ARG")"
  if [[ ! -f "$CONFIG_PATH_ARG" ]]; then
    echo "Error: config path not found: $CONFIG_PATH_ARG" >&2
    exit 1
  fi
fi

mkdir -p "$OUTPUT_ROOT"

mapfile -t checkpoint_entries < <(
  python3 - "$INPUT_PATH" <<'PY'
import json
import re
import sys
from pathlib import Path

pattern = re.compile(r"-seen_steps_(\d+)(?:-|$)")
input_path = Path(sys.argv[1]).resolve()


def is_checkpoint_root(path: Path) -> bool:
    if not path.is_dir():
        return False
    if (path / "last_checkpoint_info.json").is_file():
        return True
    return any(child.is_dir() and child.name.startswith("eid_") for child in path.iterdir())


checkpoint_roots = []
if is_checkpoint_root(input_path):
    checkpoint_roots.append(input_path)
for candidate in input_path.rglob("checkpoints"):
    if is_checkpoint_root(candidate):
        checkpoint_roots.append(candidate.resolve())

checkpoint_roots = sorted(dict.fromkeys(checkpoint_roots))
if not checkpoint_roots:
    raise SystemExit(0)

items = []
canonical_by_seen_steps = {}
for checkpoint_root in checkpoint_roots:
    latest_file = checkpoint_root / "last_checkpoint_info.json"
    if not latest_file.is_file():
        continue
    payload = json.loads(latest_file.read_text(encoding="utf-8"))
    checkpoint_folder_path = payload.get("checkpoint_folder_path")
    if not isinstance(checkpoint_folder_path, str) or not checkpoint_folder_path:
        continue
    latest_name = Path(checkpoint_folder_path).name
    latest_match = pattern.search(latest_name)
    if latest_match is None:
        continue
    latest_seen_steps = int(latest_match.group(1))
    for checkpoint_dir in checkpoint_root.iterdir():
        if not checkpoint_dir.is_dir() or not checkpoint_dir.name.startswith("eid_"):
            continue
        match = pattern.search(checkpoint_dir.name)
        if match is None:
            continue
        seen_steps = int(match.group(1))
        if seen_steps > latest_seen_steps:
            continue
        rel_path = checkpoint_dir.relative_to(input_path)
        candidate = (seen_steps, str(rel_path), str(checkpoint_root), checkpoint_dir.name)
        existing = canonical_by_seen_steps.get(seen_steps)
        if existing is None or candidate[1] < existing[1]:
            canonical_by_seen_steps[seen_steps] = candidate

for seen_steps, rel_path, checkpoint_root, checkpoint_name in sorted(canonical_by_seen_steps.values()):
    print(f"{seen_steps}\t{rel_path}\t{checkpoint_root}\t{checkpoint_name}")
PY
)

if [[ ${#checkpoint_entries[@]} -eq 0 ]]; then
  echo "No finished checkpoints found under: $INPUT_PATH"
  exit 0
fi

declare -A submitted_paths=()
legacy_seen_steps_threshold=""
declare -A submitted_seen_steps=()

if [[ -f "$STATE_FILE" ]]; then
  while IFS= read -r state_line; do
    [[ -z "$state_line" ]] && continue
    if [[ "$state_line" =~ ^[0-9]+$ ]]; then
      legacy_seen_steps_threshold="$state_line"
      submitted_seen_steps["$state_line"]=1
      continue
    fi
    if [[ "$state_line" =~ ^seen_steps:([0-9]+)$ ]]; then
      submitted_seen_steps["${BASH_REMATCH[1]}"]=1
      continue
    fi
    submitted_paths["$state_line"]=1
  done < "$STATE_FILE"
elif [[ "$START_FROM_LATEST" == "true" ]]; then
  if [[ "$DRY_RUN" == "true" ]]; then
    echo "DRY_RUN: would initialize state file with all currently finished checkpoints"
  else
    : > "$STATE_FILE"
    for checkpoint_entry in "${checkpoint_entries[@]}"; do
      IFS=$'\t' read -r checkpoint_seen_steps checkpoint_rel_path _checkpoint_root _checkpoint_dir_name <<< "$checkpoint_entry"
      printf 'seen_steps:%s\n' "$checkpoint_seen_steps" >> "$STATE_FILE"
    done
    echo "Initialized state file with all currently finished checkpoints"
  fi
  exit 0
fi

submitted_any=false

for checkpoint_entry in "${checkpoint_entries[@]}"; do
  IFS=$'\t' read -r checkpoint_seen_steps checkpoint_rel_path checkpoint_root checkpoint_dir_name <<< "$checkpoint_entry"
  checkpoint_seen_steps=$((10#$checkpoint_seen_steps))

  if [[ -n "$legacy_seen_steps_threshold" ]] && (( checkpoint_seen_steps <= 10#$legacy_seen_steps_threshold )); then
    continue
  fi

  if [[ -n "${submitted_seen_steps[$checkpoint_seen_steps]:-}" ]]; then
    continue
  fi

  if [[ -n "${submitted_paths[$checkpoint_rel_path]:-}" ]]; then
    continue
  fi

  checkpoint_dir="${checkpoint_root}/${checkpoint_dir_name}"
  if [[ ! -d "$checkpoint_dir" ]]; then
    continue
  fi

  echo "Ready checkpoint found: $checkpoint_rel_path"

  submit_cmd=(
    "$SBATCH_BIN"
    "$SBATCH_SCRIPT"
    "$INPUT_PATH"
    "$OUTPUT_ROOT"
    "$checkpoint_dir_name"
  )

  if [[ -n "$CONFIG_PATH_ARG" ]]; then
    submit_cmd+=("$CONFIG_PATH_ARG")
  fi

  if [[ "$DRY_RUN" == "true" ]]; then
    printf 'DRY_RUN:'
    printf ' %q' "${submit_cmd[@]}"
    printf '\n'
  else
    submission_output="$("${submit_cmd[@]}")"
    echo "$submission_output"
    printf 'seen_steps:%s\n' "$checkpoint_seen_steps" >> "$STATE_FILE"
  fi

  submitted_paths["$checkpoint_rel_path"]=1
  submitted_seen_steps["$checkpoint_seen_steps"]=1
  submitted_any=true
done

if [[ "$submitted_any" != "true" ]]; then
  echo "No new finished checkpoints to submit under: $INPUT_PATH"
fi