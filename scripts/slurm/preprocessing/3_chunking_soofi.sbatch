#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=168:00:00
#SBATCH --output=/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642/soofi/preprocessed/logs/3_chunking_soofi_%j.out
#SBATCH --error=/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642/soofi/preprocessed/logs/3_chunking_soofi_%j.err
#SBATCH --mem=30G
## Array config: set the upper bound to (num_files/CHUNKING_FILES_PER_TASK)-1
#SBATCH --array=0-30

set -euo pipefail

# Paths (provided by 0_submit_pipeline.sh):
CONTAINER_IMAGE="${CONTAINER_IMAGE:?CONTAINER_IMAGE is not set}"
SOOFI_TRAINING_DIR="${SOOFI_TRAINING_DIR:?SOOFI_TRAINING_DIR is not set}"
CONTAINER_RUNTIME="${PIPELINE_CONTAINER_RUNTIME:-apptainer}"

if [[ "$CONTAINER_RUNTIME" != "apptainer" && "$CONTAINER_RUNTIME" != "singularity" ]]; then
  echo "ERROR: PIPELINE_CONTAINER_RUNTIME must be 'apptainer' or 'singularity' (got: $CONTAINER_RUNTIME)" >&2
  exit 1
fi
INPUT_DIR="${PIPELINE_INPUT_DIR:?PIPELINE_INPUT_DIR is not set}"
OUTPUT_BASE="${PIPELINE_OUTPUT_DIR:?PIPELINE_OUTPUT_DIR is not set}"

# Chunking parameters
NUM_CHUNKS="${NUM_CHUNKS:-20}"
WORKERS=${SLURM_CPUS_PER_TASK}
CONCAT_WORKERS=$WORKERS
CHUNKING_FILES_PER_TASK="${CHUNKING_FILES_PER_TASK:-${FILES_PER_JOB:-16}}"

if ! [[ "$NUM_CHUNKS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: NUM_CHUNKS must be a positive integer (got: $NUM_CHUNKS)" >&2
  exit 1
fi

if ! [[ "$CHUNKING_FILES_PER_TASK" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: CHUNKING_FILES_PER_TASK must be a positive integer (got: $CHUNKING_FILES_PER_TASK)" >&2
  exit 1
fi

# 0-based line range for this array task; this is used by create_chunks.py to determine which files to process
# in this job and allows multiple jobs to run in parallel without overlap.
FILE_LIST_START=$((SLURM_ARRAY_TASK_ID * CHUNKING_FILES_PER_TASK))
FILE_LIST_END=$((FILE_LIST_START + CHUNKING_FILES_PER_TASK))

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Some clusters leak multiple SLURM_MEM_PER_* variables into the environment.
# srun treats these modes as mutually exclusive and aborts if more than one is set.
unset SLURM_MEM_PER_CPU || true
unset SLURM_MEM_PER_GPU || true

echo "START TIME: $(date)"

TASK_OUT_DIR="${OUTPUT_BASE}/3_chunked/task_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
TMP_DIR="${TASK_OUT_DIR}/tmp"
mkdir -p "$TMP_DIR"

srun "$CONTAINER_RUNTIME" exec \
  --pwd /opt/SoofiTraining \
  -B "$SOOFI_TRAINING_DIR:/opt/SoofiTraining" \
  -B "$INPUT_DIR:$INPUT_DIR" \
  -B "$OUTPUT_BASE:$OUTPUT_BASE" \
  "$CONTAINER_IMAGE" \
  python3 /opt/SoofiTraining/src/preprocessing/create_chunks.py \
    --file_list "${OUTPUT_BASE}/file_list.txt" \
    --file-list-start "$FILE_LIST_START" \
    --file-list-end "$FILE_LIST_END" \
    --root_dir "${OUTPUT_BASE}/2_shuffled" \
    --output_dir "${TASK_OUT_DIR}" \
    --num_chunks "$NUM_CHUNKS" \
    --workers "$WORKERS" \
    --concat-workers "$CONCAT_WORKERS" \
    --tmp-dir "${TMP_DIR}"

echo "END TIME: $(date)"
echo "=== FINISHED ==="
