#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --mem=58G
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/7_sanitize_chunks_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/7_sanitize_chunks_%j.err
#SBATCH --array=0-19

set -euo pipefail

# Paths (provided by 0_submit_pipeline.sh):
CONTAINER_IMAGE="${CONTAINER_IMAGE:?CONTAINER_IMAGE is not set}"
SOOFI_TRAINING_DIR="${SOOFI_TRAINING_DIR:?SOOFI_TRAINING_DIR is not set}"
CONTAINER_RUNTIME="${PIPELINE_CONTAINER_RUNTIME:-apptainer}"
OUTPUT_BASE="${PIPELINE_OUTPUT_DIR:?PIPELINE_OUTPUT_DIR is not set}"

if [[ "$CONTAINER_RUNTIME" != "apptainer" && "$CONTAINER_RUNTIME" != "singularity" ]]; then
  echo "ERROR: PIPELINE_CONTAINER_RUNTIME must be 'apptainer' or 'singularity' (got: $CONTAINER_RUNTIME)" >&2
  exit 1
fi

# Paths inside the container:
ROOT_DIR=${OUTPUT_BASE}/6_chunked_shuffled
OUTPUT_DIR=${OUTPUT_BASE}/7_chunked_sanitized
mkdir -p "$OUTPUT_DIR"

SANITIZE_LOG_DIR="${OUTPUT_DIR}/sanitize_logs"
mkdir -p "$SANITIZE_LOG_DIR"

echo "START TIME: $(date)"

# Some clusters export multiple SLURM_MEM_PER_* variables simultaneously.
# srun requires exactly one memory mode and fails if conflicting modes are set.
unset SLURM_MEM_PER_CPU || true
unset SLURM_MEM_PER_GPU || true

srun "$CONTAINER_RUNTIME" exec \
  --pwd /opt/SoofiTraining \
  -B "$SOOFI_TRAINING_DIR:/opt/SoofiTraining" \
  -B "$OUTPUT_BASE:$OUTPUT_BASE" \
  "$CONTAINER_IMAGE" \
  /opt/venv/bin/python3 /opt/SoofiTraining/src/preprocessing/sanitize_jsonl.py \
    --input "${ROOT_DIR}/chunk_${SLURM_ARRAY_TASK_ID}.jsonl" \
    --output "${OUTPUT_DIR}/chunk_${SLURM_ARRAY_TASK_ID}.sanitized.jsonl" \
    --stats-json "${SANITIZE_LOG_DIR}/chunk_${SLURM_ARRAY_TASK_ID}.stats.json" \
    --validate-json \
    --bad-lines-log "${SANITIZE_LOG_DIR}/chunk_${SLURM_ARRAY_TASK_ID}.bad_lines.txt" \
    --skip-invalid-json

echo "END TIME: $(date)"
echo "=== FINISHED ==="
