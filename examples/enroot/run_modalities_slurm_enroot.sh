#!/bin/bash

# ============================================================================
# SLURM Enroot Script (64 nodes, 8 GPUs per node)
# Purpose: Run Modalities training with enroot + torch.distributed.run
# ============================================================================

#SBATCH --job-name=modalities-enroot-64n
#SBATCH --account=REPLACE_ME
#SBATCH --partition=REPLACE_ME
#SBATCH --qos=REPLACE_ME
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=8
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out.log
#SBATCH --error=%x-%j.err.log
#SBATCH --exclusive

set -eux

# ============================================================================
# NOTE CHANGE BELOW NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

DATA_ROOT="./data"
CONFIG_PATH="./llama3_8b_fsdp.yaml"
OUTPUT_ROOT="./results"
ENROOT_CONTAINER_NAME="nemo-custom+modalities"

# --- Feature Toggles ---
ENABLE_NCCL_TESTS=true        # Set to false to skip NCCL performance tests

# ============================================================================
# NOTE CHANGE ABOVE NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

mkdir -p "${OUTPUT_ROOT}"

cp "$0" "${OUTPUT_ROOT}/"

# ============================================================================
# NCCL TESTS (inside Enroot container)
# ============================================================================

# NCCL test configuration
NCCL_TESTS_CONTAINER_EXPERIMENT_ROOT="${RESULTS}/nccl_tests/container"
NCCL_TESTS_CONTAINER_TIME_LIMIT="00:10:00"
NUM_RANKS=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))

# NCCL environment variables
export TORCH_NCCL_ASYNC_ERROR_HANDLING=0
export NCCL_ASYNC_ERROR_HANDLING=0
export NCCL_DEBUG=
export NCCL_DEBUG_SUBSYS=
# export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH

if [ "$ENABLE_NCCL_TESTS" = true ]; then
    echo "=========================================="
    echo "Starting NCCL Tests"
    echo "=========================================="

    TEST_NAME="all_reduce_perf"
    TEST_CMD="/opt/nccl-tests/build/${TEST_NAME}"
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
        --env CUDA_DEVICE_MAX_CONNECTIONS=1 \
        "${ENROOT_CONTAINER_NAME}" ${TEST_CMD} ${TEST_ARGS}

    echo "✅ COMPLETED NCCL Container TEST ${TEST_NAME}"
fi

# ============================================================================
# PRETRAINING
# ============================================================================

echo "=========================================="
echo "Starting Modalities Training"
echo "=========================================="

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$(( 15000 + SLURM_JOB_ID % 20000 ))
export MASTER_ADDR MASTER_PORT

srun --mpi=pmix_v3 \
    --ntasks=$SLURM_JOB_NUM_NODES \
    --ntasks-per-node=1 \
    --cpu-bind=none \
    --output="${OUTPUT_ROOT}/slurm-srun-%j.out" \
    --error="${OUTPUT_ROOT}/slurm-srun-%j.err" \
    enroot start \
        --rw \
        --mount "${DATA_ROOT}:/data:none:bind,ro" \
        --mount "${CONFIG_PATH}:/workspace/llama3_8b_fsdp.yaml:none:bind,ro,x-create=file" \
        --mount "${OUTPUT_ROOT}:/results" \
        --env MASTER_ADDR=${MASTER_ADDR} \
        --env MASTER_PORT=${MASTER_PORT} \
        "${ENROOT_CONTAINER_NAME}" \
        bash -lc "\
            python -m torch.distributed.run \
                --nproc_per_node=8 \
                --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
                --nnodes=${SLURM_JOB_NUM_NODES} \
                --node_rank=${SLURM_NODEID} \
                --rdzv_backend=c10d \
                /opt/modalities/src/modalities/__main__.py run \
                    --config_file_path /workspace/llama3_8b_fsdp.yaml \
                    --experiments_root_path /results \
        "
    || echo "Training failed, check logs"

echo "=========================================="
echo "Job completed at: $(date)"
echo "=========================================="

