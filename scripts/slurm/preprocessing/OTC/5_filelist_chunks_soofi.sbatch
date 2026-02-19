#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/5_filelist_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/5_filelist_%j.err
#SBATCH --time=01:00:00
#SBATCH --nodelist=node[01-10].soofi.otc


# Paths (set these to real host locations before submitting):
APPTAINER_IMAGE=/home/richard.rutmann/data/container/nemo_25_11.sif	# Apptainer image file.
SOOFI_TRAINING_DIR=/home/richard.rutmann/repos/SoofiTraining    	# Host repo path bind-mounted into container.
OUTPUT_BASE="${PIPELINE_OUTPUT_DIR:?PIPELINE_OUTPUT_DIR is not set}"
DATA_DIR="${OUTPUT_BASE}/chunked_merged"


export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "START TIME: $(date)"

# Launch the job via srun; Apptainer provides GPUs with --nv.
# Additional bind mounts (-B) can be added for datasets, scratch, etc.
srun apptainer exec \
  -B $SOOFI_TRAINING_DIR:/opt/SoofiTraining \
  -B "$OUTPUT_BASE:$OUTPUT_BASE" \
  "$APPTAINER_IMAGE" \
  bash -lc "
    cd /opt/SoofiTraining/src/preprocessing
    sh file_list_creation/list_all_jsonl_files.sh ${DATA_DIR} ${DATA_DIR}/chunk_file_list.txt
  "

echo "END TIME: $(date)"
echo "=== FINISHED ==="
