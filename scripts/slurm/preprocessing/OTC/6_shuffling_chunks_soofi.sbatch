#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=168:00:00
#SBATCH --mem=450G
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/6_shuffling_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/6_shuffling_%j.err
#SBATCH --array=1-20  # array range should match the number of chunks used in chunking step

# Paths (provided by 0_submit_pipeline.sh):
CONTAINER_IMAGE="${CONTAINER_IMAGE:?CONTAINER_IMAGE is not set}"
SOOFI_TRAINING_DIR="${SOOFI_TRAINING_DIR:?SOOFI_TRAINING_DIR is not set}"
CONTAINER_RUNTIME="${PIPELINE_CONTAINER_RUNTIME:-apptainer}"

if [[ "$CONTAINER_RUNTIME" != "apptainer" && "$CONTAINER_RUNTIME" != "singularity" ]]; then
  echo "ERROR: PIPELINE_CONTAINER_RUNTIME must be 'apptainer' or 'singularity' (got: $CONTAINER_RUNTIME)" >&2
  exit 1
fi
OUTPUT_BASE="${PIPELINE_OUTPUT_DIR:?PIPELINE_OUTPUT_DIR is not set}"

# Paths inside the container:
FILE_LIST=${OUTPUT_BASE}/chunked_merged/chunk_file_list.txt
ROOT_DIR=${OUTPUT_BASE}/chunked_merged
OUTPUT_DIR=${OUTPUT_BASE}/chunked_shuffled
mkdir -p "$OUTPUT_DIR"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "START TIME: $(date)"

# Launch the job via srun; Singularity provides GPUs with --nv.
# Additional bind mounts (-B) can be added for datasets, scratch, etc.
srun "$CONTAINER_RUNTIME" exec \
  -B $SOOFI_TRAINING_DIR:/opt/SoofiTraining \
  -B "$OUTPUT_BASE:$OUTPUT_BASE" \
  "$CONTAINER_IMAGE" \
  bash -lc "
    cd /opt/SoofiTraining/src/preprocessing
    sh shuffle_jsonl_files.sh "$FILE_LIST" "$ROOT_DIR" "$OUTPUT_DIR" "$SLURM_ARRAY_TASK_ID"
  "

echo "END TIME: $(date)"
echo "=== FINISHED ==="
