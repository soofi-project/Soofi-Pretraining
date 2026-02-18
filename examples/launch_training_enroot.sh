#!/bin/bash

# ============================================================================
# Leonardo SLURM Job Script (Enroot)
# Purpose: Run NCCL tests followed by Megatron Bridge Training with Resiliency
# Usage: sbatch launch_training_enroot.sh
# ============================================================================

#SBATCH --job-name=megatron-bridge-train
#SBATCH --account=<to add>
# #SBATCH --partition=b<to add>
# #SBATCH --qos=<to add>
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=8
# #SBATCH --cpus-per-task=<to add>
#SBATCH --gpus-per-node=8
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out.log
#SBATCH --error=%x-%j.err.log
#SBATCH --exclusive

set -euo pipefail
module purge

# ============================================================================
# 1. USER CONFIGURATION
#    Modify these variables to match your environment and experiment needs.
# ============================================================================

# --- Paths ---
PROJECT_ROOT="/path/to/SoofiTraining"  # Root of your project (mounted inside container)
DATA_ROOT="/path/to/data"
CHECKPOINTS_ROOT="/path/to/checkpoints"

# Enroot container name created from nemo-custom+latest.sqsh
# Example:
#   enroot import dockerd://nemo-custom:latest
#   enroot create --name nemo-custom nemo-custom+latest.sqsh
CONTAINER_NAME="nemo-custom"

# --- Experiment Settings ---
RUN_SCRIPT_NAME="llama31_8b_resiliency_recipe.py"
RUN_SCRIPT_PATH="${PROJECT_ROOT}/examples/${RUN_SCRIPT_NAME}"
EXPERIMENT_DIR="${PROJECT_ROOT}/experiments/megatron-bridge-train-${SLURM_JOB_ID}"
CHECKPOINT_MONITOR_SCRIPT="${PROJECT_ROOT}/scripts/monitor_latest_checkpoint.sh"

# --- Feature Toggles ---
ENABLE_NCCL_TESTS=true        # Set to false to skip NCCL performance tests
ENABLE_NCCL_INSPECTOR=true    # Set to false to disable NCCL Inspector profiling
# NOTE if you enable fault tolerance, make sure your run script has FT config enabled!
ENABLE_FAULT_TOLERANCE=true  # Set to true to use ft_launcher, false for standard torchrun
ENABLE_CHECKPOINT_MONITOR=false   # Set to true to enable monitoring of latest checkpoints

# --- Resiliency / Fault Tolerance Settings ---
FT_MAX_RESTARTS=5
FT_TIMEOUT_SETUP=600
FT_TIMEOUT_STEP=180
FT_TIMEOUT_CHECKPOINT=420

# ============================================================================
# 2. SETUP & REPRODUCIBILITY
# ============================================================================

echo "Job ID: $SLURM_JOB_ID"
echo "Experiment Directory: ${EXPERIMENT_DIR}"
mkdir -p "${EXPERIMENT_DIR}"

# Archive scripts for reproducibility
cp "${RUN_SCRIPT_PATH}" "${EXPERIMENT_DIR}/"
cp "$0" "${EXPERIMENT_DIR}/"

# Link global checkpoints to local experiment folder
ln -s "${CHECKPOINTS_ROOT}" "${EXPERIMENT_DIR}/checkpoints"

# Define Mount Paths (Host:Container)
# Note: PROJECT_ROOT is mounted to the same path inside the container
ENROOT_MOUNTS=(
    "--mount" "${PROJECT_ROOT}:${PROJECT_ROOT}"
    "--mount" "${DATA_ROOT}:/data"
    "--mount" "${PROJECT_ROOT}/.hf_cache:/.hf_cache"
    "--mount" "${PROJECT_ROOT}/tokenizer:/tokenizer"
    "--mount" "${CHECKPOINTS_ROOT}:/checkpoints"
)

# ============================================================================
# 3. ENVIRONMENT VARIABLES
# ============================================================================

# --- System & Hardware Fixes ---
# UB_SKIPMC=1: Disables CUDA Multicast. Required on Leonardo to prevent hangs
# due to driver/hardware incompatibilities with Comm+GEMM overlap.
UB_SKIPMC=1
CUDA_DEVICE_MAX_CONNECTIONS=1
TORCH_CPP_LOG_LEVEL=error

# --- NCCL Configuration ---
TORCH_NCCL_ASYNC_ERROR_HANDLING=1
NCCL_ASYNC_ERROR_HANDLING=1
# NCCL_DEBUG=INFO
# NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH

# --- NeMo / HuggingFace Offline Mode ---
HF_DATASETS_OFFLINE=1
TRANSFORMERS_OFFLINE=1
HF_HUB_OFFLINE=1
WANDB_MODE=offline
HF_HOME="/.hf_cache"

# --- Resiliency Specific ---
# Monitor logs directory
MONITOR_LOG_DIR="${EXPERIMENT_DIR}/monitor_logs"
mkdir -p "${MONITOR_LOG_DIR}"
ENROOT_MOUNTS+=("--mount" "${MONITOR_LOG_DIR}:/monitor_logs")

# Required for resiliency extension (available in python path for both modes)
PYTHONPATH="/opt/nvidia-resiliency-ext/src:${PYTHONPATH:-}"

if [ "$ENABLE_FAULT_TOLERANCE" = true ]; then
    # Specific settings for ft_launcher / elastic training
    TORCH_NCCL_RETHROW_CUDA_ERRORS=0
    NCCL_NVLS_ENABLE=0 # Disable NVLink Sharp (often needed for stability with restarts)
fi

# --- NCCL Inspector (Optional) ---
if [ "$ENABLE_NCCL_INSPECTOR" = true ]; then
    NCCL_INSPECTOR_OUTPUT_DIR="${EXPERIMENT_DIR}/nccl_logs"
    mkdir -p "${NCCL_INSPECTOR_OUTPUT_DIR}"

    NCCL_PROFILER_PLUGIN="/opt/nccl-inspector/ext-profiler/inspector/libnccl-profiler-inspector.so"
    NCCL_INSPECTOR_ENABLE=1
    NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=500
    NCCL_INSPECTOR_DUMP_DIR="${NCCL_INSPECTOR_OUTPUT_DIR}"
    NCCL_INSPECTOR_PROM_DUMP=0
fi

ENROOT_ENV=(
    "--env" "UB_SKIPMC=${UB_SKIPMC}"
    "--env" "CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS}"
    "--env" "TORCH_CPP_LOG_LEVEL=${TORCH_CPP_LOG_LEVEL}"
    "--env" "TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING}"
    "--env" "NCCL_ASYNC_ERROR_HANDLING=${NCCL_ASYNC_ERROR_HANDLING}"
    "--env" "HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE}"
    "--env" "TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE}"
    "--env" "HF_HUB_OFFLINE=${HF_HUB_OFFLINE}"
    "--env" "WANDB_MODE=${WANDB_MODE}"
    "--env" "HF_HOME=${HF_HOME}"
    "--env" "PYTHONPATH=${PYTHONPATH}"
)

if [ "$ENABLE_FAULT_TOLERANCE" = true ]; then
    ENROOT_ENV+=(
        "--env" "TORCH_NCCL_RETHROW_CUDA_ERRORS=${TORCH_NCCL_RETHROW_CUDA_ERRORS}"
        "--env" "NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE}"
    )
fi

if [ "$ENABLE_NCCL_INSPECTOR" = true ]; then
    ENROOT_ENV+=(
        "--env" "NCCL_PROFILER_PLUGIN=${NCCL_PROFILER_PLUGIN}"
        "--env" "NCCL_INSPECTOR_ENABLE=${NCCL_INSPECTOR_ENABLE}"
        "--env" "NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=${NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS}"
        "--env" "NCCL_INSPECTOR_DUMP_DIR=${NCCL_INSPECTOR_DUMP_DIR}"
        "--env" "NCCL_INSPECTOR_PROM_DUMP=${NCCL_INSPECTOR_PROM_DUMP}"
    )
fi

# ============================================================================
# 4. NCCL PERFORMANCE TESTS (Optional)
# ============================================================================

if [ "$ENABLE_NCCL_TESTS" = true ]; then
    echo "=========================================="
    echo "Starting NCCL Tests"
    echo "=========================================="

    TEST_NAME="all_reduce_perf"
    # Note: Running inside container
    TEST_CMD="/opt/nccl-tests/build/${TEST_NAME}"
    TEST_ARGS="-b 8 -e 8G -f 2 -g 1 -d float"

    NCCL_LOG_DIR="${EXPERIMENT_DIR}/nccl_tests/container/${SLURM_NNODES}N_job${SLURM_JOB_ID}"
    mkdir -p "${NCCL_LOG_DIR}"

    # We use 'srun' here with the default allocation (all tasks)
    # This runs the test on ALL allocated ranks.
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH srun \
        --time=00:10:00 \
        --output="${NCCL_LOG_DIR}/${TEST_NAME}.out" \
        --error="${NCCL_LOG_DIR}/${TEST_NAME}.err" \
        --mpi=pmix_v3 \
        --cpu-bind=cores \
        enroot start --rw \
        "${ENROOT_MOUNTS[@]}" \
        "${ENROOT_ENV[@]}" \
        "${CONTAINER_NAME}" ${TEST_CMD} ${TEST_ARGS}

    echo "✅ NCCL Tests Completed. Logs in: ${NCCL_LOG_DIR}"
fi

# ============================================================================
# 5. Checkpoint Monitor (Optional)
# Note: This is a simple script that watches for new checkpoints and can be extended
# to trigger transfers, conversions, or evaluations.
# ============================================================================

if [ "$ENABLE_CHECKPOINT_MONITOR" = true ]; then
    echo "=========================================="
    echo "Starting Checkpoint Monitor"
    echo "=========================================="

    # We run the monitor in the background so it doesn't block the main training process.
    # It will log its output to a file in the logs directory.
    MONITOR_LOG_FILE="${EXPERIMENT_DIR}/logs/checkpoint_monitor.log"
    mkdir -p "${EXPERIMENT_DIR}/logs"

    bash ${CHECKPOINT_MONITOR_SCRIPT} \
        "${EXPERIMENT_DIR}/checkpoints/qwen3_1p7b" \
        --start-from-latest=true \
        --skip-root-check \
        > "$MONITOR_LOG_FILE" 2>&1 &

    # Ensure monitor stops when the batch script exits
    MONITOR_PID=$!
    trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT

    echo "✅ Checkpoint Monitor started in background. Logs in: ${MONITOR_LOG_FILE}"
fi

# ============================================================================
# 6. MEGATRON BRIDGE TRAINING
# ============================================================================

echo "=========================================="
echo "Starting Megatron Bridge Training"
echo "=========================================="

# Network Rendezvous Configuration
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$(( 15000 + SLURM_JOB_ID % 20000 )) # Semi-random port to avoid collisions
GPUS_PER_NODE=$SLURM_NTASKS_PER_NODE            # Assuming ntasks-per-node matches GPUs
NNODES=$SLURM_NNODES

ENROOT_ENV+=(
    "--env" "MASTER_ADDR=${MASTER_ADDR}"
    "--env" "MASTER_PORT=${MASTER_PORT}"
    "--env" "GPUS_PER_NODE=${GPUS_PER_NODE}"
    "--env" "NNODES=${NNODES}"
)

if [ "$ENABLE_FAULT_TOLERANCE" = true ]; then
    echo "Mode: Fault Tolerance (ft_launcher)"

    # Launch Command:
    # We use --ntasks=$NNODES and --ntasks-per-node=1 so that SLURM starts
    # ONE launcher process per node. The launcher then spawns the local GPU processes.
    # --cpu-bind=none is critical to let the launcher see all cores.
    srun --ntasks=$NNODES \
        --ntasks-per-node=1 \
        --cpu-bind=none \
        --output="$EXPERIMENT_DIR/slurm-train-%j.out" \
        --error="$EXPERIMENT_DIR/slurm-train-%j.err" \
        enroot start --rw \
        "${ENROOT_MOUNTS[@]}" \
        "${ENROOT_ENV[@]}" \
        --workdir "$EXPERIMENT_DIR" \
        "$CONTAINER_NAME" \
        bash -c "
        ft_launcher \
        --rdzv_backend=c10d \
        --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
        --nnodes=${NNODES} \
        --nproc-per-node=${GPUS_PER_NODE} \
        --max-restarts=${FT_MAX_RESTARTS} \
        --ft-param-rank_section_timeouts=setup:${FT_TIMEOUT_SETUP},step:${FT_TIMEOUT_STEP},checkpointing:${FT_TIMEOUT_CHECKPOINT} \
        --ft-param-rank_out_of_section_timeout=300 \
        --ft-param-initial_rank_heartbeat_timeout=1800 \
        --ft-param-rank_heartbeat_timeout=300 \
        ${RUN_SCRIPT_NAME}
        " || echo "Training failed (or finished with errors), check logs at $EXPERIMENT_DIR"

else
    echo "Mode: Standard Training (torchrun)"

    # Standard torchrun launch
    # Note: Using --mpi=pmix_v3 for better communication integration
    srun --mpi=pmix_v3 \
        --ntasks=$NNODES \
        --ntasks-per-node=1 \
        --cpu-bind=none \
        --output="$EXPERIMENT_DIR/slurm-train-%j.out" \
        --error="$EXPERIMENT_DIR/slurm-train-%j.err" \
        enroot start --rw \
        "${ENROOT_MOUNTS[@]}" \
        "${ENROOT_ENV[@]}" \
        --workdir "$EXPERIMENT_DIR" \
        "$CONTAINER_NAME" \
        torchrun \
        --nproc_per_node=$GPUS_PER_NODE \
        --nnodes=$NNODES \
        --rdzv_id=$SLURM_JOB_ID \
        --rdzv_backend=c10d \
        --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
        "${RUN_SCRIPT_NAME}" || echo "Training failed (or finished with errors), check logs at $EXPERIMENT_DIR"
fi

echo "=========================================="
echo "Job completed at: $(date)"
echo "Logs available in: ${EXPERIMENT_DIR}"
echo "=========================================="