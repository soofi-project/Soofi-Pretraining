#!/bin/bash

# Determine Project Root
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

# Define paths
NEMO_IMAGE="/leonardo_work/EUHPC_D21_101/deployment/singularity/images/nemo_container_25_11_nemotron_3_nano.sif"

# We need the WANDB_API_KEY if you want to sync to the cloud
# Check if .env exists in scripts/
ENV_FILE="${SCRIPT_DIR}/.env"
if [ -f "$ENV_FILE" ]; then
    source "$ENV_FILE"
fi

if [ -z "${WANDB_API_KEY:-}" ]; then
    echo "Warning: WANDB_API_KEY is not set. If syncing fails, add it to your .env file."
fi

export SINGULARITYENV_WANDB_API_KEY="${WANDB_API_KEY:-}"

echo "Finding and syncing offline W&B runs inside the container..."

# Command to run inside the container
# We bind the project root so it can find the 'experiments/' folder
singularity exec \
    --bind "${PROJECT_ROOT}:${PROJECT_ROOT}" \
    --pwd "${PROJECT_ROOT}" \
    "$NEMO_IMAGE" \
    bash -c "find experiments/ -type d -path '*/wandb/offline-run*' -print0 | xargs -0 -r -P8 -I{} sh -c 'echo \"Syncing {}\"; wandb sync \"{}\"'"

echo "Done."
