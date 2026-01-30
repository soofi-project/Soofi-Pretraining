#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00


# Paths (set these to real host locations before submitting):
SINGULARITY_IMAGE=/path/to/containers/nemo_25_09_nccl_2_29_2-1.sif	# Path to the Singularity image on the host.
SOOFI_TRAINING_DIR=/path/to/projects/SoofiTraining			# Host path to the SoofiTraining repo (bind-mounted into /opt/SoofiTraining).
DATA_DIR=/path/to/data/soofi					# Host path to your data root (bind-mounted into /data).

# In-container paths derived from the bind mounts (edit if you use different folders inside /data):
INPUT_DIR=/data/test_preprocessing/sample_data			# Directory containing input JSONL files.
FILE_LIST=/data/test_preprocessing/sample_data/file_list.txt	# Output file listing JSONL files.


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
    sh file_list_creation/list_all_jsonl_files.sh "$INPUT_DIR" "$FILE_LIST"
  "

echo "END TIME: $(date)"
echo "=== FINISHED ==="
