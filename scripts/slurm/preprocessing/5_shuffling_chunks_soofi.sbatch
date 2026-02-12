#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=05:00:00
#SBATCH --mem=170G
#SBATCH --output=/home/riru140e/rrutmann/logs/soofi_preprocessing/shuffling_chunks_%j.out
#SBATCH --error=/home/riru140e/rrutmann/logs/soofi_preprocessing/shuffling_chunks_%j.err
#SBATCH --array=1-20  # array range should match the number of chunks used in chunking step

# Paths (set these to real host locations before submitting):
SINGULARITY_IMAGE=/home/riru140e/rrutmann/container/nemo_25_09_nccl_2_29_2-1.sif	# Singularity image file.
SOOFI_TRAINING_DIR=/home/riru140e/rrutmann/projects/Modalities/SoofiTraining        	# Host repo path bind-mounted into container.
DATA_DIR=/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642

# Paths inside the container:
FILE_LIST=/data/soofi_test_preprocessing/chunked/hplt3/ita_Latn/chunk_files.txt
ROOT_DIR=/data/soofi_test_preprocessing/chunked/hplt3/ita_Latn
OUTPUT_DIR=/data/soofi_test_preprocessing/chunked_shuffled2/hplt3/ita_Latn


export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "START TIME: $(date)"

# Launch the job via srun; Singularity provides GPUs with --nv.
# Additional bind mounts (-B) can be added for datasets, scratch, etc.
srun singularity exec \
  -B $SOOFI_TRAINING_DIR:/opt/SoofiTraining \
  -B $DATA_DIR:/data \
  "$SINGULARITY_IMAGE" \
  bash -lc "
    cd /opt/SoofiTraining/src/preprocessing
    sh shuffle_jsonl_files.sh "$FILE_LIST" "$ROOT_DIR" "$OUTPUT_DIR" "$SLURM_ARRAY_TASK_ID"
  "

echo "END TIME: $(date)"
echo "=== FINISHED ==="
