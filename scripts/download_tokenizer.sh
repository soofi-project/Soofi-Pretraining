#!/bin/bash
# Download a gated HF tokenizer inside the NeMo container, reading credentials from a local .env
# Expected .env (not tracked): HF_TOKEN=<your_hf_token>

# Set the model ID for the tokenizer to download
MODEL_ID="meta-llama/Llama-3.1-8B"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"

if [ -f "$ENV_FILE" ]; then
	# shellcheck disable=SC1090
	source "$ENV_FILE"
else
	echo "No .env found at $ENV_FILE; nothing to do. Skipping download." >&2
	exit 0
fi
§
if [ -z "${HF_TOKEN:-}" ]; then
	echo "HF_TOKEN is not set in $ENV_FILE. Skipping download." >&2
	exit 0
fi

export NEMO_IMAGE="/leonardo_work/EUHPC_D21_101/deployment/singularity/images/nemo_25.09.sif"

PYTHON_CODE="from nemo.collections.common.tokenizers.huggingface import AutoTokenizer; tok = AutoTokenizer(pretrained_model_name='${MODEL_ID}'); print(f'✓ Tokenizer loaded: vocab_size={tok.vocab_size}')"

HOST_CERT_FILE="/etc/pki/tls/certs/ca-bundle.crt"
CONTAINER_CERT_FILE="/tmp/ca-bundle.crt"

export SINGULARITYENV_HF_TOKEN="$HF_TOKEN"
export SINGULARITYENV_SSL_CERT_FILE="$CONTAINER_CERT_FILE"

echo "Downloading tokenizer $MODEL_ID using token from $ENV_FILE..."

singularity exec \
	--bind "$HOST_CERT_FILE:$CONTAINER_CERT_FILE" \
	"$NEMO_IMAGE" \
	python3 -c "$PYTHON_CODE"

echo "Done."