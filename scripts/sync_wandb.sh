#!/bin/bash
# Sync W&B logs using the NeMo container to ensure version compatibility
# Usage: ./scripts/sync_wandb.sh [path_to_experiment_or_run]

PROJECT_ROOT="/leonardo_work/EUHPC_E05_119/dfitzek0/SoofiTraining"
NEMO_IMAGE="/leonardo_work/EUHPC_D21_101/deployment/singularity/images/nemo_container_25_11_nemotron_3_nano.sif"

# Check for API key
if [ -z "$WANDB_API_KEY" ]; then
    echo "Error: WANDB_API_KEY is not set. Please export it before running this script."
    echo "Example: export WANDB_API_KEY=..."
    exit 1
fi

# Path to sync (default to experiments dir if not provided)
SYNC_PATH="${1:-${PROJECT_ROOT}/experiments}"

echo "Syncing W&B logs from: $SYNC_PATH"

singularity exec \
    --bind "${PROJECT_ROOT}:${PROJECT_ROOT}" \
    "$NEMO_IMAGE" \
    wandb sync "$SYNC_PATH"
