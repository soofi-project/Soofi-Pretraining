#!/bin/bash

# ============================================================================
# Leonardo SLURM Job Script (Enroot)
# Purpose: Run NCCL tests followed by Megatron Bridge Training
# ============================================================================

#SBATCH --job-name=megatron-bridge-train-nemotron-3-enroot
#SBATCH --account=<TODO>
#SBATCH --partition=<TODO>
#SBATCH --qos=<TODO>
#SBATCH --nodes=128
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=<TODO>
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out.log
#SBATCH --error=%x-%j.err.log
#SBATCH --exclusive

set -eux
module purge

# ============================================================================
# NOTE CHANGE BELOW NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

# Prepare containers via:
# enroot import dockerd://nvcr.io/nvidia/nemo:25.11.nemotron_3_nano
# enroot create --name nemo-25.11.nemotron_3_nano  nvcr.io+nvidia+nemo+25.11.nemotron_3_nano.sqsh
# enroot start --rw nemo-25.11.nemotron_3_nano bash -lc 'mkdir -p /results && mkdir -p /cache/hf_cache'
# and (for NCCL tests):
# docker pull nvcr.io/nvidia/hpc-benchmarks:25.09
# enroot import dockerd://nvcr.io/nvidia/hpc-benchmarks:25.09
# enroot create --name hpc-benchmarks nvcr.io+nvidia+hpc-benchmarks+25.09.sqsh

DATA_ROOT="/path/to/data"
RUN_SCRIPT="recipe_nemotron_3_nano.py"
ENROOT_CONTAINER_NAME="nemo-25.11.nemotron_3_nano"
RESULTS=/path/to/results
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

# --- Feature Toggles ---
ENABLE_NCCL_TESTS=true        # Set to false to skip NCCL performance tests

# ============================================================================
# NOTE CHANGE ABOVE NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

EXPERIMENT_DIR="${RESULTS}/megatron-bridge-train-${SLURM_JOB_ID}"

mkdir -p "${EXPERIMENT_DIR}/checkpoints"
mkdir -p "${EXPERIMENT_DIR}/logs"

cp "${RUN_SCRIPT}" "${EXPERIMENT_DIR}/"
cp "$0" "${EXPERIMENT_DIR}/"

# NCCL test configuration
NCCL_TESTS_CONTAINER_EXPERIMENT_ROOT="${EXPERIMENT_DIR}/nccl_tests/container"
NCCL_TESTS_CONTAINER_TIME_LIMIT="00:10:00"
NUM_RANKS=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))

# NCCL environment variables
# export TORCH_NCCL_ASYNC_ERROR_HANDLING=0
# export NCCL_ASYNC_ERROR_HANDLING=0
# export NCCL_DEBUG=
# export NCCL_DEBUG_SUBSYS=
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH

# NeMo environment variables
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export UB_SKIPMC=0

# environment variables for telekom cluster (from Nvidia) 
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TOKENIZERS_PARALLELISM=False
export NCCL_NVLS_ENABLE=0
export TORCH_NCCL_HIGH_PRIORITY=1
export CUDA_DEVICE_MAX_CONNECTIONS=32 #(up from 1 if deepep/hybridep are used, else 8)
export NVTE_FWD_LAYERNORM_SM_MARGIN=20
export NVTE_BWD_LAYERNORM_SM_MARGIN=20
export NVLINK_DOMAIN_SIZE=8
export USE_MNNVL=0
export NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8

# ============================================================================
# NCCL TESTS (inside Enroot container)
# ============================================================================

if [ "$ENABLE_NCCL_TESTS" = true ]; then
    echo "=========================================="
    echo "Starting NCCL Tests"
    echo "=========================================="

    TEST_NAME="all_reduce_perf_mpi"
    TEST_CMD="/workspace/microbenchmarks/nccl_tests/${TEST_NAME}"
    TEST_ARGS="-b 8 -e 8G -f 2 -g 1 -d float"

    NCCL_TEST_LOG_FOLDER="${NCCL_TESTS_CONTAINER_EXPERIMENT_ROOT}/${NUM_RANKS}/${SLURM_JOB_ID}"
    NCCL_TEST_OUT_LOG_FILE_PATH="${NCCL_TEST_LOG_FOLDER}/${TEST_NAME}_N${SLURM_JOB_NUM_NODES}n${NUM_RANKS}_container.out"
    NCCL_TEST_ERR_LOG_FILE_PATH="${NCCL_TEST_LOG_FOLDER}/${TEST_NAME}_N${SLURM_JOB_NUM_NODES}n${NUM_RANKS}_container.err"

    mkdir -p "${NCCL_TEST_LOG_FOLDER}"

    srun --time=$NCCL_TESTS_CONTAINER_TIME_LIMIT \
        --output="${NCCL_TEST_OUT_LOG_FILE_PATH}" \
        --error="${NCCL_TEST_ERR_LOG_FILE_PATH}" \
        --mpi=pmix_v3 \
        --cpu-bind=cores \
        enroot start \
        --rw \
        --mount "${EXPERIMENT_DIR}:/results" \
        --env TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING} \
        --env NCCL_ASYNC_ERROR_HANDLING=${NCCL_ASYNC_ERROR_HANDLING} \
        --env NCCL_DEBUG=${NCCL_DEBUG} \
        --env NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS} \
        --env CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS} \
        "hpc-benchmarks" ${TEST_CMD} ${TEST_ARGS}

    echo "✅ COMPLETED NCCL Container TEST ${TEST_NAME}"
fi

# ============================================================================
# PRETRAINING
# ============================================================================

echo "=========================================="
echo "Starting Megatron Bridge Training"
echo "=========================================="

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$(( 15000 + SLURM_JOB_ID % 20000 ))
WORLD_SIZE=$(( SLURM_NNODES * SLURM_NTASKS_PER_NODE ))


srun --mpi=pmix_v3 \
    --ntasks=$SLURM_JOB_NUM_NODES \
    --ntasks-per-node=1 \
    --cpu-bind=none \
    --output="$EXPERIMENT_DIR/slurm-srun-%j.out" \
    --error="$EXPERIMENT_DIR/slurm-srun-%j.err" \
    enroot start \
    --rw \
    --mount "${EXPERIMENT_DIR}:/results" \
    --mount "${HF_HOME}:/cache/hf_cache" \
    --mount "${DATA_ROOT}:/data" \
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
    bash -lc "cd /results && \
      torchrun \
        --nproc_per_node=${SLURM_NTASKS_PER_NODE} \
        --nnodes=${SLURM_JOB_NUM_NODES} \
        --rdzv_id=${SLURM_JOB_ID} \
        --rdzv_backend=c10d \
        --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
        ${RUN_SCRIPT}" \
    || { echo "Training failed, check logs"; exit 1; }

echo "=========================================="
echo "Job completed at: $(date)"
echo "=========================================="
