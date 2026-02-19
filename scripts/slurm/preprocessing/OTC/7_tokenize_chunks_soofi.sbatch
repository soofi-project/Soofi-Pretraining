#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=16:00:00
#SBATCH --mem=10G
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/7_tokenize_chunks_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/7_tokenize_chunks_%j.err
#SBATCH --array=0-19
#SBATCH --nodelist=node[01-10].soofi.otc


# Paths (set these to real host locations before submitting):
APPTAINER_IMAGE=/home/richard.rutmann/data/container/nemo_25_11.sif	# Apptainer image file.
SOOFI_TRAINING_DIR=/home/richard.rutmann/repos/SoofiTraining    	# Host repo path bind-mounted into container.
HF_TOKEN_FILE="${HOME}/.config/huggingface/token" # Optional: Read HF token from a protected file (do NOT hardcode into the script).
HF_CACHE_DIR="/data/cache/hf_cache" # Put HF caches somewhere writable and shared

# Paths inside the container:
ROOT_DIR=/data/preprocessing/preprocessed/full_test_shuffled_chunked_merged_shuffled
OUTPUT_DIR=/data/preprocessing/preprocessed/full_test_shuffled_chunked_merged_shuffled_tokenized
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

# Launch the job via srun.
# Additional bind mounts (-B) can be added for datasets, scratch, etc.
srun apptainer exec \
  -B $SOOFI_TRAINING_DIR:/opt/SoofiTraining \
  -B $ROOT_DIR:$ROOT_DIR \
  -B $OUTPUT_DIR:$OUTPUT_DIR \
  -B $HF_CACHE_DIR:$HF_CACHE_DIR \
  "$APPTAINER_IMAGE" \
  bash -lc "
    /opt/venv/bin/python3 /opt/megatron-lm/tools/preprocess_data.py \
        --input ${ROOT_DIR}/chunk_${SLURM_ARRAY_TASK_ID}.jsonl \
        --output-prefix ${OUTPUT_DIR}/chunk_${SLURM_ARRAY_TASK_ID}\
        --tokenizer-type HuggingFaceTokenizer \
        --tokenizer-model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
        --log-interval 100 \
        --workers ${SLURM_CPUS_PER_TASK} \
        --append-eod
  "

echo "END TIME: $(date)"
echo "=== FINISHED ==="
