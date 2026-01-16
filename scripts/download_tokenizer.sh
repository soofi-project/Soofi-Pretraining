#!/bin/bash
# Download a gated HF tokenizer inside the NeMo container, reading credentials from a local .env
# Expected .env (not tracked): HF_TOKEN=<your_hf_token>

# Set the model ID for the tokenizer to download
MODEL_ID="Qwen/Qwen3-1.7B"
# MODEL_ID="meta-llama/Meta-Llama-3.1-8B"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"

if [ -f "$ENV_FILE" ]; then
	# shellcheck disable=SC1090
	source "$ENV_FILE"
else
	echo "No .env found at $ENV_FILE; nothing to do. Skipping download." >&2
	exit 0
fi

if [ -z "${HF_TOKEN:-}" ]; then
	echo "HF_TOKEN is not set in $ENV_FILE. Skipping download." >&2
	exit 0
fi

# Define cache directory within the project
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
HF_CACHE_DIR="${PROJECT_ROOT}/.hf_cache"
mkdir -p "$HF_CACHE_DIR"
echo "Using HF cache at: $HF_CACHE_DIR"

export NEMO_IMAGE="/leonardo_work/EUHPC_D21_101/deployment/singularity/images/nemo_container_25_11_nemotron_3_nano.sif"

# We use transformers directly to ensure we get the config as well, which is required by AutoBridge
PYTHON_CODE="
from transformers import AutoTokenizer, AutoConfig
model_id = '${MODEL_ID}'
print(f'Downloading config and tokenizer for {model_id}...')
AutoConfig.from_pretrained(model_id)
AutoTokenizer.from_pretrained(model_id)
print(f'✓ Successfully downloaded config and tokenizer for {model_id}')
"

HOST_CERT_FILE="/etc/pki/tls/certs/ca-bundle.crt"
CONTAINER_CERT_FILE="/tmp/ca-bundle.crt"

export SINGULARITYENV_HF_TOKEN="$HF_TOKEN"
export SINGULARITYENV_SSL_CERT_FILE="$CONTAINER_CERT_FILE"
# Set HF_HOME inside the container to the bound path
export SINGULARITYENV_HF_HOME="/hf_cache"

echo "Downloading tokenizer $MODEL_ID using token from $ENV_FILE..."

singularity exec \
	--bind "$HOST_CERT_FILE:$CONTAINER_CERT_FILE" \
	--bind "$HF_CACHE_DIR:/hf_cache" \
	"$NEMO_IMAGE" \
	python3 -c "$PYTHON_CODE"

echo "Done."