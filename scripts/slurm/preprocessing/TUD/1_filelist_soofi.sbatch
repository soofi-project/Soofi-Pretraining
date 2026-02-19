#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/riru140e/rrutmann/logs/soofi_preprocessing/filelist_%j.out
#SBATCH --error=/home/riru140e/rrutmann/logs/soofi_preprocessing/filelist_%j.err
#SBATCH --time=01:00:00


# Paths (set these to real host locations before submitting):
SINGULARITY_IMAGE=/home/riru140e/rrutmann/container/nemo_25_09_nccl_2_29_2-1.sif	# Singularity image file.
SOOFI_TRAINING_DIR=/home/riru140e/rrutmann/projects/Modalities/SoofiTraining        	# Host repo path bind-mounted into container.
DATA_DIR=/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642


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
    sh file_list_creation/list_all_jsonl_files.sh /data/soofi/raw_data/hplt3/ita_Latn /data/soofi_test_preprocessing/file_list.txt
  "

echo "END TIME: $(date)"
echo "=== FINISHED ==="
