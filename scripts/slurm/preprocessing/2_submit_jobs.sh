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
SHUFFLING_FILES_PER_TASK="${SHUFFLING_FILES_PER_TASK:-${SHUFFLE_SOURCE_FILES_PER_JOB:-${SHUFFLE_FILES_PER_JOB:-5}}}"  # source files handled by one shuffling task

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

if ! [[ "$SHUFFLING_FILES_PER_TASK" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: SHUFFLING_FILES_PER_TASK must be a positive integer (got: $SHUFFLING_FILES_PER_TASK)" >&2
  exit 1
fi

GB=1000000000 # 1 gigabyte = 1000^3 bytes

jobids=()

# Collect valid file-list line indices and each file's rounded GiB size.
line_indices=()
size_gb_by_index=()

line_no=0
while IFS= read -r filepath || [[ -n "$filepath" ]]; do
  line_no=$((line_no + 1))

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
  size_gb=$(( (size_bytes + GB - 1) / GB ))  # ceil(size_bytes / GiB)

  line_indices+=("$line_no")
  size_gb_by_index+=("$size_gb")
done < "$FILE_LIST"

total_valid="${#line_indices[@]}"
if [[ "$total_valid" -eq 0 ]]; then
  echo "No valid input files found to submit."
  exit 0
fi

echo "Preparing shuffling submissions: total_valid_files=$total_valid shuffling_files_per_task=$SHUFFLING_FILES_PER_TASK"

nodelist_args=()
if [[ -n "$NODELIST" ]]; then
  nodelist_args+=(--nodelist="$NODELIST")
fi

batch_idx=0
for ((start=0; start<total_valid; start+=SHUFFLING_FILES_PER_TASK)); do
  end=$(( start + SHUFFLING_FILES_PER_TASK ))
  if (( end > total_valid )); then
    end=$total_valid
  fi

  max_size_gb=0
  indices_csv=""
  for ((i=start; i<end; i++)); do
    current_size="${size_gb_by_index[$i]}"
    if (( current_size > max_size_gb )); then
      max_size_gb=$current_size
    fi

    if [[ -z "$indices_csv" ]]; then
      indices_csv="${line_indices[$i]}"
    else
      indices_csv+=",${line_indices[$i]}"
    fi
  done

  mem_gb=$(( max_size_gb + OVERHEAD_GB ))
  (( mem_gb < MIN_MEM_GB )) && mem_gb=$MIN_MEM_GB

  batch_idx=$((batch_idx + 1))
  echo "Submitting batch=$batch_idx lines=${indices_csv} max_file=${max_size_gb}GiB mem=${mem_gb}G"

  jid="$(sbatch --parsable \
    --mem="${mem_gb}G" \
    --output="${LOG_DIR}/2_shuffling_%j.out" \
    --error="${LOG_DIR}/2_shuffling_%j.err" \
    "${nodelist_args[@]}" \
    --export=PIPELINE_INPUT_DIR="${PIPELINE_INPUT_DIR}",PIPELINE_OUTPUT_DIR="${PIPELINE_OUTPUT_DIR}",PIPELINE_LOG_DIR="${PIPELINE_LOG_DIR}",PIPELINE_NODELIST="${PIPELINE_NODELIST:-}",PIPELINE_CONTAINER_RUNTIME="${CONTAINER_RUNTIME}",CONTAINER_IMAGE="${CONTAINER_IMAGE}",SOOFI_TRAINING_DIR="${SOOFI_TRAINING_DIR}" \
    "$SBATCH_SCRIPT" "$indices_csv")"

  jobids+=("$jid")
done

if [[ "${#jobids[@]}" -eq 0 ]]; then
  echo "No jobs submitted."
  exit 0
fi

# Persist job ids for debugging/audit
jid_file="${SLURM_SUBMIT_DIR:-$PWD}/2_submitted_jobids.txt"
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