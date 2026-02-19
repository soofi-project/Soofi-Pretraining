#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=05:00:00
#SBATCH --mem=220G
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/6_shuffling_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/6_shuffling_%j.err
#SBATCH --array=1-20  # array range should match the number of chunks used in chunking step
#SBATCH --nodelist=node[01-10].soofi.otc


# Paths (set these to real host locations before submitting):
APPTAINER_IMAGE=/home/richard.rutmann/data/container/nemo_25_11.sif	# Apptainer image file.
SOOFI_TRAINING_DIR=/home/richard.rutmann/repos/SoofiTraining    	# Host repo path bind-mounted into container.
DATA_DIR=/data/preprocessing

# Paths inside the container:
FILE_LIST=${DATA_DIR}/preprocessed/full_test_shuffled_chunked_merged/chunk_file_list.txt
ROOT_DIR=/data/preprocessing/preprocessed/full_test_shuffled_chunked_merged
OUTPUT_DIR=/data/preprocessing/preprocessed/full_test_shuffled_chunked_merged_shuffled
mkdir -p "$OUTPUT_DIR"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "START TIME: $(date)"

# Launch the job via srun; Singularity provides GPUs with --nv.
# Additional bind mounts (-B) can be added for datasets, scratch, etc.
srun apptainer exec \
  -B $SOOFI_TRAINING_DIR:/opt/SoofiTraining \
  -B $DATA_DIR:$DATA_DIR \
  "$APPTAINER_IMAGE" \
  bash -lc "
    cd /opt/SoofiTraining/src/preprocessing
    sh shuffle_jsonl_files.sh "$FILE_LIST" "$ROOT_DIR" "$OUTPUT_DIR" "$SLURM_ARRAY_TASK_ID"
  "

echo "END TIME: $(date)"
echo "=== FINISHED ==="
