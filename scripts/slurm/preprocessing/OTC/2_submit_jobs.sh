#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="${PIPELINE_SCRIPTS_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
SBATCH_SCRIPT="${SCRIPT_DIR}/2_shuffling_soofi.sbatch"

# Must match what the sbatch script uses (host paths, not container paths)
FILE_LIST="${PIPELINE_OUTPUT_DIR:?PIPELINE_OUTPUT_DIR is not set}/file_list.txt"
ROOT_DIR="${PIPELINE_INPUT_DIR:?PIPELINE_INPUT_DIR is not set}"
LOG_DIR="${PIPELINE_LOG_DIR:?PIPELINE_LOG_DIR is not set}"
NODELIST="${PIPELINE_NODELIST:-}"
CONTAINER_RUNTIME="${PIPELINE_CONTAINER_RUNTIME:-apptainer}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:?CONTAINER_IMAGE is not set}"
SOOFI_TRAINING_DIR="${SOOFI_TRAINING_DIR:?SOOFI_TRAINING_DIR is not set}"

MIN_MEM_GB=1       # minimum memory to request per job
OVERHEAD_GB=20     # fixed overhead

# If set to 1, this script will wait until all submitted jobs have finished (any status).
WAIT_FOR_CHILDREN="${WAIT_FOR_CHILDREN:-1}"
POLL_SECONDS="${POLL_SECONDS:-30}"

mkdir -p "$LOG_DIR"

if [[ ! -f "$SBATCH_SCRIPT" ]]; then
  echo "ERROR: SBATCH script not found: $SBATCH_SCRIPT" >&2
  exit 1
fi

if [[ ! -f "$FILE_LIST" ]]; then
  echo "ERROR: FILE_LIST not found: $FILE_LIST" >&2
  exit 1
fi

GIB=1000000000 # 1 gigabyte = 1000^3 bytes

jobids=()

line_no=0
while IFS= read -r filepath || [[ -n "$filepath" ]]; do
  line_no=$((line_no + 1))

  # skip empty lines
  [[ -z "$filepath" ]] && continue

  if [[ "$filepath" = /* ]]; then
    input_path="$filepath"
  else
    input_path="$ROOT_DIR/$filepath"
  fi

  if [[ ! -f "$input_path" ]]; then
    echo "WARN: missing input file (skipping): $input_path" >&2
    continue
  fi

  size_bytes=$(stat -c '%s' "$input_path")
  size_gib=$(( (size_bytes + GIB - 1) / GIB ))  # ceil(size_bytes / GiB)

  mem_gb=$(( size_gib + OVERHEAD_GB ))
  (( mem_gb < MIN_MEM_GB )) && mem_gb=$MIN_MEM_GB

  echo "Submitting line=$line_no file=$input_path size=${size_gib}GiB mem=${mem_gb}G"

  nodelist_args=()
  if [[ -n "$NODELIST" ]]; then
    nodelist_args+=(--nodelist="$NODELIST")
  fi

  jid="$(sbatch --parsable \
    --mem="${mem_gb}G" \
    --output="${LOG_DIR}/2_shuffling_%j.out" \
    --error="${LOG_DIR}/2_shuffling_%j.err" \
    "${nodelist_args[@]}" \
    --export=ALL,PIPELINE_INPUT_DIR="${PIPELINE_INPUT_DIR}",PIPELINE_OUTPUT_DIR="${PIPELINE_OUTPUT_DIR}",PIPELINE_LOG_DIR="${PIPELINE_LOG_DIR}",PIPELINE_NODELIST="${PIPELINE_NODELIST:-}",PIPELINE_CONTAINER_RUNTIME="${CONTAINER_RUNTIME}",CONTAINER_IMAGE="${CONTAINER_IMAGE}",SOOFI_TRAINING_DIR="${SOOFI_TRAINING_DIR}",LINE_INDEX="${line_no}" \
    "$SBATCH_SCRIPT")"

  jobids+=("$jid")
done < "$FILE_LIST"

if [[ "${#jobids[@]}" -eq 0 ]]; then
  echo "No jobs submitted."
  exit 0
fi

# Persist job ids for debugging/audit
jid_file="${SLURM_SUBMIT_DIR:-$PWD}/2a_submitted_jobids.txt"
printf "%s\n" "${jobids[@]}" > "$jid_file"
echo "Wrote jobids to: $jid_file"

if [[ "$WAIT_FOR_CHILDREN" != "1" ]]; then
  exit 0
fi

# Wait until all jobs disappear from squeue (finished in any state)
echo "Waiting for ${#jobids[@]} shuffling jobs to finish (any status)..."
jid_csv="$(IFS=,; echo "${jobids[*]}")"
while true; do
  if squeue -h -j "$jid_csv" >/dev/null 2>&1; then
    remaining="$(squeue -h -j "$jid_csv" | wc -l || true)"
  else
    remaining=0
  fi

  if [[ "$remaining" -eq 0 ]]; then
    break
  fi

  echo "Still running/pending: $remaining  (sleep ${POLL_SECONDS}s)"
  sleep "$POLL_SECONDS"
done

echo "All shuffling jobs finished."