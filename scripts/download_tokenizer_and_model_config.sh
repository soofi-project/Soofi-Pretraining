#!/bin/bash
# Download a gated HF tokenizer inside the NeMo container, explicitly saving to a local folder.

# Set the model ID
MODEL_ID="Qwen/Qwen3-1.7B"
# MODEL_ID="meta-llama/Meta-Llama-3.1-8B"

# Determine Project Root (assuming this script is in examples/ or scripts/)
# If in examples/, parent is root.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

# Locate .env (assuming it's in scripts/ as per original setup)
ENV_FILE="${PROJECT_ROOT}/scripts/.env"

if [ ! -f "$ENV_FILE" ]; then
    echo "No .env found at $ENV_FILE. Please ensure you have HF_TOKEN set." >&2
    exit 1
fi

source "$ENV_FILE"

if [ -z "${HF_TOKEN:-}" ]; then
    echo "HF_TOKEN is not set in $ENV_FILE. Skipping download." >&2
    exit 1
fi

HF_CACHE_DIR="${PROJECT_ROOT}/.hf_cache"
mkdir -p "$HF_CACHE_DIR"
echo "Using HF cache at: $HF_CACHE_DIR"

# Ensure the target assets directory exists (optional, save_pretrained creates it)
# We will save to .hf_cache/tokenizer_assets

export NEMO_IMAGE="/leonardo_work/EUHPC_D21_101/deployment/singularity/images/nemo_container_25_11_nemotron_3_nano.sif"

# Python code to save pretrained to a specific local folder
PYTHON_CODE="
from transformers import AutoTokenizer, AutoConfig
import os

model_id = '${MODEL_ID}'
# Replace / with _ for filesystem safety
safe_model_id = model_id.replace('/', '_')
# Path inside container
save_path = f'/tokenizer/{safe_model_id}'

print(f'Downloading and loading tokenizer for {model_id}...')
# This loads from Hub (or cache if available)
tokenizer = AutoTokenizer.from_pretrained(model_id)
config = AutoConfig.from_pretrained(model_id)

print(f'Saving assets to {save_path}...')
# This saves the essential files (tokenizer.json, vocab.json, etc.) to the folder
tokenizer.save_pretrained(save_path)
config.save_pretrained(save_path)
print(f'✓ Successfully saved tokenizer and config to {save_path}')
"

HOST_CERT_FILE="/etc/pki/tls/certs/ca-bundle.crt"
CONTAINER_CERT_FILE="/tmp/ca-bundle.crt"

export SINGULARITYENV_HF_TOKEN="$HF_TOKEN"
export SINGULARITYENV_SSL_CERT_FILE="$CONTAINER_CERT_FILE"
export SINGULARITYENV_HF_HOME="/hf_cache"

echo "Running tokenizer download/save in container..."

singularity exec \
        --bind "$HOST_CERT_FILE:$CONTAINER_CERT_FILE" \
        --bind "$HF_CACHE_DIR:/hf_cache" \
        --bind "${PROJECT_ROOT}/tokenizer:/tokenizer" \
        "$NEMO_IMAGE" \
        python3 -c "$PYTHON_CODE"

echo "Done. Tokenizer assets should be in $HF_CACHE_DIR/tokenizer_assets"
