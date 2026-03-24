#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=168:00:00
#SBATCH --mem=234G
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/8_tokenize_chunks_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/8_tokenize_chunks_%j.err
#SBATCH --array=0-19

set -euo pipefail

# Paths (provided by 0_submit_pipeline.sh):
CONTAINER_IMAGE="${CONTAINER_IMAGE:?CONTAINER_IMAGE is not set}"
SOOFI_TRAINING_DIR="${SOOFI_TRAINING_DIR:?SOOFI_TRAINING_DIR is not set}"
CONTAINER_RUNTIME="${PIPELINE_CONTAINER_RUNTIME:-apptainer}"

if [[ "$CONTAINER_RUNTIME" != "apptainer" && "$CONTAINER_RUNTIME" != "singularity" ]]; then
  echo "ERROR: PIPELINE_CONTAINER_RUNTIME must be 'apptainer' or 'singularity' (got: $CONTAINER_RUNTIME)" >&2
  exit 1
fi
HF_TOKEN_FILE="${HOME}/.config/huggingface/token" # Optional: Read HF token from a protected file (do NOT hardcode into the script).
HF_CACHE_DIR="/data/cache/hf_cache" # Put HF caches somewhere writable and shared
TOKENIZER_MODEL="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
OUTPUT_BASE="${PIPELINE_OUTPUT_DIR:?PIPELINE_OUTPUT_DIR is not set}"

# Paths inside the container:
ROOT_DIR=${OUTPUT_BASE}/7_chunked_sanitized
OUTPUT_DIR=${OUTPUT_BASE}/8_chunked_tokenized
mkdir -p "$OUTPUT_DIR"

# Optional HF auth: only error if HF_TOKEN_FILE is set (non-empty) AND missing.
if [[ -n "${HF_TOKEN_FILE:-}" ]]; then
  if [[ ! -f "$HF_TOKEN_FILE" ]]; then
    echo "ERROR: HF token file not found at $HF_TOKEN_FILE" >&2
    exit 1
  fi

  # Strip newline/CR (very common when the token file was created with an editor).
  HF_TOKEN="$(tr -d '\r\n' < "$HF_TOKEN_FILE")"

  # Pass env vars into Singularity (APPTAINERENV_* is the most reliable way).
  export APPTAINERENV_HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
  export APPTAINERENV_HF_TOKEN="$HF_TOKEN"
fi

mkdir -p "$HF_CACHE_DIR"

# Pass env vars into Singularity (APPTAINERENV_* is the most reliable way).
export APPTAINERENV_HF_HOME="$HF_CACHE_DIR"
export APPTAINERENV_TRANSFORMERS_CACHE="$HF_CACHE_DIR/transformers"
export APPTAINERENV_HUGGINGFACE_HUB_CACHE="$HF_CACHE_DIR/hub"

echo "START TIME: $(date)"

# Some clusters export multiple SLURM_MEM_PER_* variables simultaneously.
# srun requires exactly one memory mode and fails if conflicting modes are set.
unset SLURM_MEM_PER_CPU || true
unset SLURM_MEM_PER_GPU || true

# Launch the job via srun.
# Additional bind mounts (-B) can be added for datasets, scratch, etc.
# Bind TMP_DIR explicitly so the container can read/write it.
srun "$CONTAINER_RUNTIME" exec \
  --pwd /opt/SoofiTraining \
  -B "$SOOFI_TRAINING_DIR:/opt/SoofiTraining" \
  -B "$OUTPUT_BASE:$OUTPUT_BASE" \
  -B "$HF_CACHE_DIR:$HF_CACHE_DIR" \
  "$CONTAINER_IMAGE" \
  /opt/venv/bin/python3 /opt/megatron-lm/tools/preprocess_data.py \
    --input "${ROOT_DIR}/chunk_${SLURM_ARRAY_TASK_ID}.sanitized.jsonl" \
    --output-prefix "${OUTPUT_DIR}/chunk_${SLURM_ARRAY_TASK_ID}" \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model "$TOKENIZER_MODEL" \
    --log-interval 10000 \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --append-eod

echo "END TIME: $(date)"
echo "=== FINISHED ==="
