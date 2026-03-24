#!/bin/bash

# ============================================================================
# Long-Running Pretraining SLURM Script
# Purpose: Production training with proper resumption across job boundaries
# Usage: sbatch this script to start or resume training
# ============================================================================

#SBATCH --job-name=llama31_8b-100b
#SBATCH --account=euhpc_e05_119
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal # boost_qos_dbg
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=23:59:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --exclusive
#SBATCH --signal=B:SIGUSR2@600

module purge

# ============================================================================
# 1. EXPERIMENT CONFIGURATION
#    IMPORTANT: Use a FIXED experiment name, not SLURM_JOB_ID
# ============================================================================

# --- Fixed Experiment Identity (survives across jobs) ---
EXPERIMENT_NAME="llama31_8b-100b-pretrain-test"  # <-- CHANGE THIS for each experiment

# --- Paths ---
# Adjust these paths as needed
PROJECT_ROOT="/leonardo_work/EUHPC_E05_119/dfitzek0/distributed_training"
DATA_ROOT="/leonardo_scratch/large/userexternal/dfitzek0/data"
CHECKPOINTS_ROOT="/leonardo_scratch/large/userexternal/dfitzek0/checkpoints"
CONTAINER_IMAGE="/leonardo_work/EUHPC_D21_101/deployment/singularity/images/nemo_25_11_nccl_2_29_2.sif"

# --- Experiment Directory (FIXED - same across all jobs for this experiment) ---
EXPERIMENT_DIR="${PROJECT_ROOT}/experiments/pretraining/${EXPERIMENT_NAME}"
RUN_SCRIPT_NAME="recipe.py"

# --- Feature Toggles ---
ENABLE_NCCL_TESTS=true        # Only enable for first run or debugging
ENABLE_NCCL_INSPECTOR=false   # Enable for performance profiling
ENABLE_FAULT_TOLERANCE=true   # Recommended for long runs
ENABLE_AUTO_RESUBMIT=true     # Automatically resubmit job on timeout/failure
MAX_CHAIN_JOBS=10             # Safety limit: max jobs in auto-resubmit chain

# --- Resiliency Settings ---
FT_MAX_RESTARTS=5
FT_TIMEOUT_SETUP=600
FT_TIMEOUT_STEP=360
FT_TIMEOUT_CHECKPOINT=420

# ============================================================================
# 2. EXPERIMENT DIRECTORY SETUP
#    Creates persistent structure that survives across job boundaries
# ============================================================================

echo "=============================================="
echo "Experiment: ${EXPERIMENT_NAME}"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Experiment Dir: ${EXPERIMENT_DIR}"
echo "=============================================="

# Create persistent experiment directory structure
mkdir -p "${EXPERIMENT_DIR}/logs/jobs"
mkdir -p "${EXPERIMENT_DIR}/monitor_logs"

# Create job-specific log directory
JOB_LOG_DIR="${EXPERIMENT_DIR}/logs/jobs/${SLURM_JOB_ID}"
mkdir -p "${JOB_LOG_DIR}"

# Move SLURM logs to experiment directory (they start in submission dir)
# Note: This happens after job starts, so initial output goes to submission dir
exec > >(tee -a "${JOB_LOG_DIR}/slurm.out") 2> >(tee -a "${JOB_LOG_DIR}/slurm.err" >&2)

# Track job history
echo "$(date): Job ${SLURM_JOB_ID} started on nodes: ${SLURM_NODELIST}" >> "${EXPERIMENT_DIR}/job_history.log"

# On FIRST run only: copy scripts for reproducibility
if [ ! -f "${EXPERIMENT_DIR}/${RUN_SCRIPT_NAME}" ]; then
    echo "First run - copying scripts to experiment directory"
    # You should copy your recipe here on first run
    # cp "${PROJECT_ROOT}/path/to/your/recipe.py" "${EXPERIMENT_DIR}/${RUN_SCRIPT_NAME}"
    cp "$0" "${EXPERIMENT_DIR}/launch.sh"
fi

# Create/verify checkpoint symlink
CHECKPOINT_DIR="${CHECKPOINTS_ROOT}/${EXPERIMENT_NAME}"
mkdir -p "${CHECKPOINT_DIR}"
if [ ! -L "${EXPERIMENT_DIR}/checkpoints" ]; then
    ln -sf "${CHECKPOINT_DIR}" "${EXPERIMENT_DIR}/checkpoints"
fi

# ============================================================================
# 3. BIND MOUNTS
# ============================================================================

BIND_MOUNTS=(
    "--bind" "${PROJECT_ROOT}:${PROJECT_ROOT}"
    "--bind" "${DATA_ROOT}:/data"
    "--bind" "${PROJECT_ROOT}/.hf_cache:/.hf_cache"
    "--bind" "${PROJECT_ROOT}/tokenizer:/tokenizer"
    "--bind" "${CHECKPOINT_DIR}:/checkpoints"
    "--bind" "${EXPERIMENT_DIR}/monitor_logs:/monitor_logs"
)

# ============================================================================
# 4. ENVIRONMENT VARIABLES
# ============================================================================

# --- Leonardo-specific ---
export UB_SKIPMC=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_CPP_LOG_LEVEL=error
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_ASYNC_ERROR_HANDLING=1

# --- Offline mode (all services) ---
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export SINGULARITYENV_HF_HOME="/.hf_cache"

# --- WandB run ID persistence (key for continuous logging across jobs) ---
WANDB_RUN_ID_FILE="${EXPERIMENT_DIR}/wandb_run_id"
if [ -f "${WANDB_RUN_ID_FILE}" ]; then
    WANDB_RUN_ID=$(cat "${WANDB_RUN_ID_FILE}")
    echo "Resuming WandB run: ${WANDB_RUN_ID}"
else
    WANDB_RUN_ID=$(tr -dc 'a-z0-9' < /dev/urandom | head -c 8)
    echo "${WANDB_RUN_ID}" > "${WANDB_RUN_ID_FILE}"
    echo "Created new WandB run: ${WANDB_RUN_ID}"
fi
export SINGULARITYENV_WANDB_RUN_ID="${WANDB_RUN_ID}" SINGULARITYENV_WANDB_RESUME="allow"

# --- Pass to container ---
export SINGULARITYENV_EXPERIMENT_NAME="${EXPERIMENT_NAME}"
export SINGULARITYENV_EXPERIMENT_DIR="${EXPERIMENT_DIR}"
export SINGULARITYENV_PYTHONPATH="/opt/nvidia-resiliency-ext/src:${SINGULARITYENV_PYTHONPATH:-}"

# --- Conditional: Fault tolerance ---
if [ "$ENABLE_FAULT_TOLERANCE" = true ]; then
    export TORCH_NCCL_RETHROW_CUDA_ERRORS=0 NCCL_NVLS_ENABLE=0
fi

# --- Conditional: NCCL Inspector ---
if [ "$ENABLE_NCCL_INSPECTOR" = true ]; then
    NCCL_INSPECTOR_OUTPUT_DIR="${EXPERIMENT_DIR}/logs/nccl_inspector/${SLURM_JOB_ID}"
    mkdir -p "${NCCL_INSPECTOR_OUTPUT_DIR}"
    export SINGULARITYENV_NCCL_PROFILER_PLUGIN="/opt/nccl-inspector/ext-profiler/inspector/libnccl-profiler-inspector.so"
    export SINGULARITYENV_NCCL_INSPECTOR_ENABLE=1
    export SINGULARITYENV_NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=500
    export SINGULARITYENV_NCCL_INSPECTOR_DUMP_DIR="${NCCL_INSPECTOR_OUTPUT_DIR}"
    export NCCL_INSPECTOR_PROM_DUMP=0
fi

# ============================================================================
# 5. NCCL TESTS (Optional - usually skip on resume)
# ============================================================================

if [ "$ENABLE_NCCL_TESTS" = true ]; then
    echo "Running NCCL Tests..."

    TEST_NAME="all_reduce_perf"
    TEST_CMD="/opt/nccl-tests/build/${TEST_NAME}"
    TEST_ARGS="-b 256M -e 2G -f 2 -g 1 -d float"  # Large messages only

    NCCL_LOG_DIR="${EXPERIMENT_DIR}/logs/nccl_tests/${SLURM_JOB_ID}"
    mkdir -p "${NCCL_LOG_DIR}"

    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH srun --time=00:02:00 \
        --output="${NCCL_LOG_DIR}/${TEST_NAME}.out" \
        --error="${NCCL_LOG_DIR}/${TEST_NAME}.err" \
        --mpi=pmix_v3 --cpu-bind=cores \
        singularity exec --nv "${BIND_MOUNTS[@]}" "${CONTAINER_IMAGE}" \
        ${TEST_CMD} ${TEST_ARGS}

    echo "NCCL Tests complete. Logs: ${NCCL_LOG_DIR}"
fi

# ============================================================================
# 6. AUTO-RESUBMIT (optional, singleton pattern)
# ============================================================================

COMPLETION_MARKER="${EXPERIMENT_DIR}/training_complete"

if [ "$ENABLE_AUTO_RESUBMIT" = true ]; then
    # Signal trap for graceful shutdown before timeout
    trap 'echo "$(date): Received SIGUSR2 (timeout approaching), exiting gracefully"; exit 0' SIGUSR2

    if [ -f "${COMPLETION_MARKER}" ]; then
        echo "Training complete marker found. NOT queueing continuation."
    else
        JOB_COUNT=$(grep -c "Job .* started" "${EXPERIMENT_DIR}/job_history.log" 2>/dev/null || echo "0")

        if [ "$JOB_COUNT" -ge "$MAX_CHAIN_JOBS" ]; then
            echo "ERROR: Reached max job chain limit (${MAX_CHAIN_JOBS}). NOT queueing continuation."
            echo "$(date): Auto-resubmit stopped - reached MAX_CHAIN_JOBS limit" >> "${EXPERIMENT_DIR}/job_history.log"
        else
            echo "Queueing continuation job (singleton: will wait for this job to finish)..."
            NEXT_JOB_ID=$(sbatch --parsable --dependency=singleton "${EXPERIMENT_DIR}/launch.sh")
            echo "Queued continuation job: ${NEXT_JOB_ID} (job ${JOB_COUNT}/${MAX_CHAIN_JOBS})"
            echo "$(date): Queued continuation job ${NEXT_JOB_ID}" >> "${EXPERIMENT_DIR}/job_history.log"
        fi
    fi
fi

# ============================================================================
# 7. TRAINING
# ============================================================================

echo "Starting Training..."
echo "Working directory: ${EXPERIMENT_DIR}"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$(( 15000 + SLURM_JOB_ID % 20000 ))
GPUS_PER_NODE=$SLURM_NTASKS_PER_NODE
NNODES=$SLURM_NNODES

export MASTER_ADDR MASTER_PORT GPUS_PER_NODE NNODES

# Build launcher command based on mode
if [ "$ENABLE_FAULT_TOLERANCE" = true ]; then
    echo "Mode: Fault Tolerance (ft_launcher)"
    LAUNCHER_CMD="ft_launcher \
        --rdzv_backend=c10d --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
        --nnodes=${NNODES} --nproc-per-node=${GPUS_PER_NODE} \
        --max-restarts=${FT_MAX_RESTARTS} \
        --ft-param-rank_section_timeouts=setup:${FT_TIMEOUT_SETUP},step:${FT_TIMEOUT_STEP},checkpointing:${FT_TIMEOUT_CHECKPOINT} \
        --ft-param-rank_out_of_section_timeout=300 \
        --ft-param-initial_rank_heartbeat_timeout=1800 \
        --ft-param-rank_heartbeat_timeout=300 \
        ${RUN_SCRIPT_NAME}"
else
    echo "Mode: Standard Training (torchrun)"
    LAUNCHER_CMD="torchrun \
        --nproc_per_node=$GPUS_PER_NODE --nnodes=$NNODES \
        --rdzv_id=$SLURM_JOB_ID --rdzv_backend=c10d \
        --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
        ${RUN_SCRIPT_NAME}"
fi

srun --ntasks=$NNODES --ntasks-per-node=1 --cpu-bind=none \
    --output="${JOB_LOG_DIR}/train.out" --error="${JOB_LOG_DIR}/train.err" \
    singularity exec --nv "${BIND_MOUNTS[@]}" --pwd "${EXPERIMENT_DIR}" \
    "$CONTAINER_IMAGE" bash -c "${LAUNCHER_CMD}"

# Track completion
echo "$(date): Job ${SLURM_JOB_ID} finished" >> "${EXPERIMENT_DIR}/job_history.log"

# ============================================================================
# 8. CLEANUP
# ============================================================================

# If auto-resubmit enabled and training complete, cancel queued continuation
if [ "$ENABLE_AUTO_RESUBMIT" = true ] && [ -f "${COMPLETION_MARKER}" ]; then
    echo "Training complete! Cancelling queued continuation job..."
    scancel --name="${SLURM_JOB_NAME}" --state=PENDING 2>/dev/null || true
    echo "$(date): Training completed, cancelled pending continuation jobs" >> "${EXPERIMENT_DIR}/job_history.log"
fi

echo "=============================================="
echo "Job completed at: $(date)"
echo "Logs: ${JOB_LOG_DIR}"
echo "=============================================="
