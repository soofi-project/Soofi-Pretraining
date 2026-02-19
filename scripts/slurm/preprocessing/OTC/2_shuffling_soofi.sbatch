#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/2a_shuffling_min_mem_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/2a_shuffling_min_mem_%j.err
#SBATCH --nodelist=node[01-10].soofi.otc
# NOTE:
# - Do NOT hardcode --mem here; pass it via `sbatch --mem=...` per job.
# - Do NOT hardcode --array here if you want per-file mem; submit one job per file.

set -euo pipefail
env | grep -E '^SLURM_MEM_PER_' || true
# Paths (set these to real host locations before submitting):
APPTAINER_IMAGE=/home/richard.rutmann/data/container/nemo_25_11.sif   # Apptainer image file.
SOOFI_TRAINING_DIR=/home/richard.rutmann/repos/SoofiTraining         # Host repo path bind-mounted into container.
FILE_LIST="${PIPELINE_OUTPUT_DIR:?PIPELINE_OUTPUT_DIR is not set}/file_list.txt"
ROOT_DIR="${PIPELINE_INPUT_DIR:?PIPELINE_INPUT_DIR is not set}"
OUTPUT_DIR="${PIPELINE_OUTPUT_DIR}/shuffled"
mkdir -p "$OUTPUT_DIR"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

# Determine which line to process (1-based for sed -n 'Np')
TASK_LINE_INDEX="${LINE_INDEX:-}"
if [[ -z "${TASK_LINE_INDEX}" && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  TASK_LINE_INDEX=$((SLURM_ARRAY_TASK_ID + 1))
fi

if [[ -z "${TASK_LINE_INDEX}" ]]; then
  echo "ERROR: Set LINE_INDEX (1-based) or run as an array job." >&2
  exit 2
fi

echo "START TIME: $(date)"
echo "Processing LINE_INDEX=${TASK_LINE_INDEX}"

export FILE_LIST ROOT_DIR OUTPUT_DIR TASK_LINE_INDEX

# If this leaks in from a parent job, it can conflict with --mem (SLURM_MEM_PER_NODE)
unset SLURM_MEM_PER_CPU || true
unset SLURM_MEM_PER_GPU || true

srun apptainer exec \
  -B "${SOOFI_TRAINING_DIR}:/opt/SoofiTraining" \
  -B "${ROOT_DIR}:${ROOT_DIR}" \
  -B "${OUTPUT_DIR}:${OUTPUT_DIR}" \
  -B "${FILE_LIST}:${FILE_LIST}" \
  "${APPTAINER_IMAGE}" \
  bash -lc 'cd /opt/SoofiTraining/src/preprocessing && sh shuffle_jsonl_files.sh "$FILE_LIST" "$ROOT_DIR" "$OUTPUT_DIR" "$TASK_LINE_INDEX"'

echo "END TIME: $(date)"
echo "=== FINISHED ==="