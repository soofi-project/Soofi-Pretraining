#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/home/riru140e/rrutmann/logs/soofi_preprocessing/chunking_%j.out
#SBATCH --error=/home/riru140e/rrutmann/logs/soofi_preprocessing/chunking_%j.err
#SBATCH --mem=50G

# Paths (set these to real host locations before submitting):
SINGULARITY_IMAGE=/home/riru140e/rrutmann/container/nemo_25_09_nccl_2_29_2-1.sif	# Singularity image file.
SOOFI_TRAINING_DIR=/home/riru140e/rrutmann/projects/Modalities/SoofiTraining        	# Host repo path bind-mounted into container.
DATA_DIR=/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642

# Chunking parameters
NUM_CHUNKS=20
WORKERS=${SLURM_CPUS_PER_TASK}
CONCAT_WORKERS=$WORKERS

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "START TIME: $(date)"

# Launch the job via srun
# Additional bind mounts (-B) can be added for datasets, scratch, etc.
srun singularity exec \
  -B $SOOFI_TRAINING_DIR:/opt/SoofiTraining \
  -B $DATA_DIR:/data \
  "$SINGULARITY_IMAGE" \
  bash -lc "
    cd /opt/SoofiTraining/src/preprocessing
    python3 create_chunks.py \
      --file_list /data/soofi_test_preprocessing/file_list.txt \
      --root_dir /data/soofi_test_preprocessing/shuffled/hplt3/ita_Latn \
      --output_dir /data/soofi_test_preprocessing/chunked/hplt3/ita_Latn \
      --num_chunks $NUM_CHUNKS \
      --workers $WORKERS \
      --concat-workers $CONCAT_WORKERS \
      --tmp-dir /data/soofi_test_preprocessing/tmp_${SLURM_JOB_ID}
  "

echo "END TIME: $(date)"
echo "=== FINISHED ==="
