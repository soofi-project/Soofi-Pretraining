#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/5_filelist_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/5_filelist_%j.err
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
OUTPUT_BASE="${PIPELINE_OUTPUT_DIR:?PIPELINE_OUTPUT_DIR is not set}"
DATA_DIR="${OUTPUT_BASE}/4_chunked_merged"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "START TIME: $(date)"

# Launch the job via srun; Apptainer provides GPUs with --nv.
# Additional bind mounts (-B) can be added for datasets, scratch, etc.
srun "$CONTAINER_RUNTIME" exec \
  --pwd /opt/SoofiTraining \
  -B "$SOOFI_TRAINING_DIR:/opt/SoofiTraining" \
  -B "$DATA_DIR:$DATA_DIR" \
  "$CONTAINER_IMAGE" \
  sh /opt/SoofiTraining/src/preprocessing/file_list_creation/list_all_jsonl_files.sh \
    "$DATA_DIR" "${DATA_DIR}/chunk_file_list.txt"

echo "END TIME: $(date)"
echo "=== FINISHED ==="
