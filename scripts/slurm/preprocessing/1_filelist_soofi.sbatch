#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/1_filelist_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/1_filelist_%j.err
#SBATCH --time=01:00:00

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
FILE_LIST="${OUTPUT_BASE}/file_list.txt"

mkdir -p "$OUTPUT_BASE"


export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "START TIME: $(date)"

# Launch the job via srun; Apptainer provides GPUs with --nv.
# Additional bind mounts (-B) can be added for datasets, scratch, etc.
srun "$CONTAINER_RUNTIME" exec \
  --pwd /opt/SoofiTraining \
  -B "$SOOFI_TRAINING_DIR:/opt/SoofiTraining" \
  -B "$INPUT_DIR:$INPUT_DIR" \
  -B "$OUTPUT_BASE:$OUTPUT_BASE" \
  "$CONTAINER_IMAGE" \
  sh /opt/SoofiTraining/src/preprocessing/file_list_creation/list_all_jsonl_files.sh \
    "$INPUT_DIR" "$FILE_LIST"

echo "END TIME: $(date)"
echo "=== FINISHED ==="
