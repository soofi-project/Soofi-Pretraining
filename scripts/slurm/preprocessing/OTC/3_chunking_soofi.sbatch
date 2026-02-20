#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/3a_chunking_round_robin_1_fpj_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/3a_chunking_round_robin_1_fpj_%j.err
#SBATCH --mem=10G
## Array config: set the upper bound to (num_files/FILES_PER_JOB)-1
#SBATCH --array=0-30
#SBATCH --nodelist=node[01-10].soofi.otc

# Paths (set these to real host locations before submitting):
APPTAINER_IMAGE=/home/richard.rutmann/data/container/nemo_25_11.sif	# Apptainer image file.
SOOFI_TRAINING_DIR=/home/richard.rutmann/repos/SoofiTraining    	# Host repo path bind-mounted into container.
INPUT_DIR="${PIPELINE_INPUT_DIR:?PIPELINE_INPUT_DIR is not set}"
OUTPUT_BASE="${PIPELINE_OUTPUT_DIR:?PIPELINE_OUTPUT_DIR is not set}"

# Chunking parameters
NUM_CHUNKS="${NUM_CHUNKS:-20}"
WORKERS=${SLURM_CPUS_PER_TASK}
CONCAT_WORKERS=$WORKERS
FILES_PER_JOB="${FILES_PER_JOB:-16}"

if ! [[ "$NUM_CHUNKS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: NUM_CHUNKS must be a positive integer (got: $NUM_CHUNKS)" >&2
  exit 1
fi

if ! [[ "$FILES_PER_JOB" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: FILES_PER_JOB must be a positive integer (got: $FILES_PER_JOB)" >&2
  exit 1
fi

# 0-based line range for this array task; this is used by create_chunks.py to determine which files to process
# in this job and allows multiple jobs to run in parallel without overlap.
FILE_LIST_START=$((SLURM_ARRAY_TASK_ID * FILES_PER_JOB))
FILE_LIST_END=$((FILE_LIST_START + FILES_PER_JOB))

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "START TIME: $(date)"

TASK_OUT_DIR="${OUTPUT_BASE}/chunked/task_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
TMP_DIR="${TASK_OUT_DIR}/tmp"
mkdir -p "$TMP_DIR"

srun apptainer exec \
  -B $SOOFI_TRAINING_DIR:/opt/SoofiTraining \
  -B "$INPUT_DIR:$INPUT_DIR" \
  -B "$OUTPUT_BASE:$OUTPUT_BASE" \
  "$APPTAINER_IMAGE" \
  bash -lc "
    cd /opt/SoofiTraining/src/preprocessing
    python3 create_chunks.py \
      --file_list ${OUTPUT_BASE}/file_list.txt \
      --file-list-start $FILE_LIST_START \
      --file-list-end $FILE_LIST_END \
      --root_dir ${OUTPUT_BASE}/shuffled \
      --output_dir ${TASK_OUT_DIR} \
      --num_chunks $NUM_CHUNKS \
      --workers $WORKERS \
      --concat-workers $CONCAT_WORKERS \
      --tmp-dir ${TMP_DIR}
  "

echo "END TIME: $(date)"
echo "=== FINISHED ==="
