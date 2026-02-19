#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --mem=10G
#SBATCH --output=/home/riru140e/rrutmann/logs/soofi_preprocessing/tokenize_chunks_%j.out
#SBATCH --error=/home/riru140e/rrutmann/logs/soofi_preprocessing/tokenize_chunks_%j.err
#SBATCH --array=0-19

# Paths (set these to real host locations before submitting):
SINGULARITY_IMAGE=/home/riru140e/rrutmann/container/nemo_25_09_nccl_2_29_2-1.sif	# Singularity image file.
SOOFI_TRAINING_DIR=/home/riru140e/rrutmann/projects/Modalities/SoofiTraining        	# Host repo path bind-mounted into container.
DATA_DIR=/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642
HF_CACHE_DIR="/data/octopus/p_gptx/rrutmann/cache/hf_cache" # Put HF caches somewhere writable and shared
HF_TOKEN_FILE="${HOME}/.config/huggingface/token" # Optional: Read HF token from a protected file (do NOT hardcode into the script).

# Paths inside the container:
ROOT_DIR=/data/soofi_test_preprocessing/chunked_shuffled/hplt3/ita_Latn
OUTPUT_DIR=/data/soofi_test_preprocessing/chunked_tokenized2/hplt3/ita_Latn

# Optional HF auth: only error if HF_TOKEN_FILE is set (non-empty) AND missing.
if [[ -n "${HF_TOKEN_FILE:-}" ]]; then
  if [[ ! -f "$HF_TOKEN_FILE" ]]; then
    echo "ERROR: HF token file not found at $HF_TOKEN_FILE" >&2
    exit 1
  fi

  # Strip newline/CR (very common when the token file was created with an editor).
  HF_TOKEN="$(tr -d '\r\n' < "$HF_TOKEN_FILE")"

  # Pass env vars into Singularity (SINGULARITYENV_* is the most reliable way).
  export SINGULARITYENV_HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
  export SINGULARITYENV_HF_TOKEN="$HF_TOKEN"
fi

mkdir -p "$HF_CACHE_DIR"

# Pass env vars into Singularity (SINGULARITYENV_* is the most reliable way).
export SINGULARITYENV_HF_HOME="$HF_CACHE_DIR"
export SINGULARITYENV_TRANSFORMERS_CACHE="$HF_CACHE_DIR/transformers"
export SINGULARITYENV_HUGGINGFACE_HUB_CACHE="$HF_CACHE_DIR/hub"

echo "START TIME: $(date)"

# Launch the job via srun.
# Additional bind mounts (-B) can be added for datasets, scratch, etc.
srun singularity exec \
  -B $SOOFI_TRAINING_DIR:/opt/SoofiTraining \
  -B $DATA_DIR:/data \
  -B $HF_CACHE_DIR:$HF_CACHE_DIR \
  "$SINGULARITY_IMAGE" \
  bash -lc "
    /opt/venv/bin/python3 /opt/megatron-lm/tools/preprocess_data.py \
        --input ${ROOT_DIR}/chunk_${SLURM_ARRAY_TASK_ID}.jsonl \
        --output-prefix ${OUTPUT_DIR}/chunk_${SLURM_ARRAY_TASK_ID}\
        --tokenizer-type HuggingFaceTokenizer \
        --tokenizer-model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
        --log-interval 100 \
        --workers 8 \
        --append-eod
  "

echo "END TIME: $(date)"
echo "=== FINISHED ==="
