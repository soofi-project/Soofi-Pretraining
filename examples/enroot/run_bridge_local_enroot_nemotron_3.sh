#!/bin/bash

# ============================================================================
# Local Enroot Script (Single node, 8 GPUs)
# Purpose: Run Megatron Bridge Training without Slurm
# ============================================================================

set -eux

# ============================================================================
# NOTE CHANGE BELOW NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

# DATA_ROOT="/path/to/data"
RESULTS=./results
ENROOT_CONTAINER_NAME="nemo-custom"

RUN_SCRIPT="nemotron_3_recipe.py"

# export CUDA_VISIBLE_DEVICES=0,1,2,3

# ============================================================================
# NOTE CHANGE ABOVE NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

EXPERIMENT_DIR="${RESULTS}/megatron-bridge-train-local-$(date +%Y%m%d_%H%M%S)"

mkdir -p "${EXPERIMENT_DIR}"

cp "${RUN_SCRIPT}" "${EXPERIMENT_DIR}/"
cp "$0" "${EXPERIMENT_DIR}/"

# NCCL environment variables
# export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH

# NeMo environment variables
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export WANDB_MODE=offline
export UB_SKIPMC=0

# Distributed settings
MASTER_ADDR=127.0.0.1
MASTER_PORT=29500
WORLD_SIZE=8

enroot start \
  --rw \
  --mount "${EXPERIMENT_DIR}:/results" \
  --mount "${HF_HOME}:/cache/hf_cache" \
  --env MASTER_ADDR=${MASTER_ADDR} \
  --env MASTER_PORT=${MASTER_PORT} \
  --env WORLD_SIZE=${WORLD_SIZE} \
  --env CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS} \
  --env HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE} \
  --env TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE} \
  --env HF_HUB_OFFLINE=${HF_HUB_OFFLINE} \
  --env HF_HOME=/cache/hf_cache \
  --env WANDB_MODE=${WANDB_MODE} \
  --env UB_SKIPMC=${UB_SKIPMC} \
  "${ENROOT_CONTAINER_NAME}" \
  bash -lc \
    "cd /results && \
     torchrun \
       --nproc_per_node=${WORLD_SIZE} \
       --nnodes=1 \
       --rdzv_backend=c10d \
       --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
       ${RUN_SCRIPT}" \
  || echo "Training failed, check logs"

echo "=========================================="
echo "Local run completed at: $(date)"
echo "=========================================="
