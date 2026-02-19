#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=3 # Set to FILES_PER_JOB
#SBATCH --time=12:00:00
#SBATCH --output=/home/riru140e/rrutmann/logs/soofi_preprocessing/chunking_parallel_nodes_3_%j.out
#SBATCH --error=/home/riru140e/rrutmann/logs/soofi_preprocessing/chunking_parallel_nodes_3_%j.err
#SBATCH --mem=10G
## Array config: set the upper bound to (num_files/FILES_PER_JOB)-1
#SBATCH --array=0-9

# Paths (set these to real host locations before submitting):
SINGULARITY_IMAGE=/home/riru140e/rrutmann/container/nemo_25_09_nccl_2_29_2-1.sif	# Singularity image file.
SOOFI_TRAINING_DIR=/home/riru140e/rrutmann/projects/Modalities/SoofiTraining        	# Host repo path bind-mounted into container.
DATA_DIR=/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642

# Chunking parameters
NUM_CHUNKS=20
WORKERS=${SLURM_CPUS_PER_TASK}
CONCAT_WORKERS=$WORKERS
FILES_PER_JOB=3

# 0-based line range for this array task; this is used by create_chunks.py to determine which files to process
# in this job and allows multiple jobs to run in parallel without overlap.
FILE_LIST_START=$((SLURM_ARRAY_TASK_ID * FILES_PER_JOB))
FILE_LIST_END=$((FILE_LIST_START + FILES_PER_JOB))

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "START TIME: $(date)"

TASK_OUT_DIR="/data/soofi_test_preprocessing/chunked_node_parallel_3/hplt3/ita_Latn/task_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

srun singularity exec \
  -B $SOOFI_TRAINING_DIR:/opt/SoofiTraining \
  -B $DATA_DIR:/data \
  "$SINGULARITY_IMAGE" \
  bash -lc "
    cd /opt/SoofiTraining/src/preprocessing
    python3 create_chunks.py \
      --file_list /data/soofi_test_preprocessing/file_list.txt \
      --file-list-start $FILE_LIST_START \
      --file-list-end $FILE_LIST_END \
      --root_dir /data/soofi_test_preprocessing/shuffled/hplt3/ita_Latn \
      --output_dir ${TASK_OUT_DIR} \
      --num_chunks $NUM_CHUNKS \
      --workers $WORKERS \
      --concat-workers $CONCAT_WORKERS \
      --tmp-dir ${TASK_OUT_DIR}/tmp
  "

echo "END TIME: $(date)"
echo "=== FINISHED ==="
