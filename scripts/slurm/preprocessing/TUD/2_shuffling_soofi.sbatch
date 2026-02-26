#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/2a_shuffling_min_mem_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/2a_shuffling_min_mem_%j.err
# NOTE:
# - Do NOT hardcode --mem here; pass it via `sbatch --mem=...` per job.
# - Do NOT hardcode --array here if you want per-file mem; submit one job per file.

set -euo pipefail
env | grep -E '^SLURM_MEM_PER_' || true
# Paths (set these to real host locations before submitting):
CONTAINER_IMAGE="${CONTAINER_IMAGE:?CONTAINER_IMAGE is not set}"
SOOFI_TRAINING_DIR="${SOOFI_TRAINING_DIR:?SOOFI_TRAINING_DIR is not set}"
CONTAINER_RUNTIME="${PIPELINE_CONTAINER_RUNTIME:-apptainer}"

if [[ "$CONTAINER_RUNTIME" != "apptainer" && "$CONTAINER_RUNTIME" != "singularity" ]]; then
  echo "ERROR: PIPELINE_CONTAINER_RUNTIME must be 'apptainer' or 'singularity' (got: $CONTAINER_RUNTIME)" >&2
  exit 1
fi
FILE_LIST="${PIPELINE_OUTPUT_DIR:?PIPELINE_OUTPUT_DIR is not set}/file_list.txt"
ROOT_DIR="${PIPELINE_INPUT_DIR:?PIPELINE_INPUT_DIR is not set}"
OUTPUT_DIR="${PIPELINE_OUTPUT_DIR}/shuffled"
mkdir -p "$OUTPUT_DIR"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

# Determine which lines to process (1-based for sed -n 'Np')
TASK_LINE_INDICES_CSV="${1-}"
if [[ -z "${TASK_LINE_INDICES_CSV}" ]]; then
  TASK_LINE_INDICES_CSV="${LINE_INDICES-}"
fi

TASK_LINE_INDEX="${LINE_INDEX-}"
if [[ -z "${TASK_LINE_INDICES_CSV}" && -z "${TASK_LINE_INDEX}" && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  TASK_LINE_INDEX=$((SLURM_ARRAY_TASK_ID + 1))
fi

echo "DEBUG argv='$*' LINE_INDICES_ENV='${LINE_INDICES-<unset>}'"

if [[ -z "${TASK_LINE_INDICES_CSV}" && -z "${TASK_LINE_INDEX}" ]]; then
  echo "ERROR: Set arg1=LINE_INDICES csv, LINE_INDEX, or run as an array job." >&2
  exit 2
fi

if [[ -n "${TASK_LINE_INDICES_CSV}" ]]; then
  if ! [[ "${TASK_LINE_INDICES_CSV}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "ERROR: LINE_INDICES must be a comma-separated list of positive integers (got: ${TASK_LINE_INDICES_CSV})" >&2
    exit 2
  fi
  IFS=',' read -r -a TASK_LINE_INDICES <<< "${TASK_LINE_INDICES_CSV}"
elif [[ -n "${TASK_LINE_INDEX}" ]]; then
  if ! [[ "${TASK_LINE_INDEX}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: LINE_INDEX must be a positive integer (got: ${TASK_LINE_INDEX})" >&2
    exit 2
  fi
  TASK_LINE_INDICES=("${TASK_LINE_INDEX}")
fi

echo "START TIME: $(date)"
echo "Processing LINE_INDICES=${TASK_LINE_INDICES[*]}"

# If this leaks in from a parent job, it can conflict with --mem (SLURM_MEM_PER_NODE)
unset SLURM_MEM_PER_CPU || true
unset SLURM_MEM_PER_GPU || true

srun "$CONTAINER_RUNTIME" exec \
  -B "${SOOFI_TRAINING_DIR}:/opt/SoofiTraining" \
  -B "${ROOT_DIR}:${ROOT_DIR}" \
  -B "${OUTPUT_DIR}:${OUTPUT_DIR}" \
  -B "${FILE_LIST}:${FILE_LIST}" \
  "${CONTAINER_IMAGE}" \
  bash -lc '
    set -euo pipefail
    FILE_LIST="$1"
    ROOT_DIR="$2"
    OUTPUT_DIR="$3"
    shift 3
    cd /opt/SoofiTraining/src/preprocessing
    for idx in "$@"; do
      sh shuffle_jsonl_files.sh "$FILE_LIST" "$ROOT_DIR" "$OUTPUT_DIR" "$idx"
    done
  ' _ "$FILE_LIST" "$ROOT_DIR" "$OUTPUT_DIR" "${TASK_LINE_INDICES[@]}"

echo "END TIME: $(date)"
echo "=== FINISHED ==="