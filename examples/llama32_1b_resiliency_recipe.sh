#!/bin/bash

# ============================================================================
# Leonardo SLURM Job Script
# Purpose: Run NCCL tests followed by Megatron Bridge Training
# ============================================================================

#SBATCH --job-name=megatron-bridge-train
#SBATCH --account=euhpc_e05_119
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out.log
#SBATCH --error=%x-%j.err.log
#SBATCH --exclusive

set -eux
module purge

# ============================================================================
# NOTE CHANGE BELOW NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

PROJECT_ROOT="/leonardo_work/EUHPC_E05_119/dfitzek0/distributed_training"
DATA_ROOT="/leonardo_work/EUHPC_E05_119/dfitzek0/data"
CHECKPOINTS_ROOT="/leonardo_scratch/large/userexternal/dfitzek0/checkpoints"
EXPERIMENT_DIR="${PROJECT_ROOT}/experiments/megatron-bridge-train-${SLURM_JOB_ID}"
RUN_SCRIPT_NAME="llama32_1b_resiliency_recipe.py"
RUN_SCRIPT="${PROJECT_ROOT}/examples/megatron-bridge/resilience_features/${RUN_SCRIPT_NAME}"

# ============================================================================
# NOTE CHANGE ABOVE NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

# Create directories
mkdir -p "${EXPERIMENT_DIR}"

# Link checkpoints directory to experiment directory
ln -s "${CHECKPOINTS_ROOT}" "${EXPERIMENT_DIR}/checkpoints"

# Copy run script and this job script to experiment directory
cp "${RUN_SCRIPT}" "${EXPERIMENT_DIR}/"
cp "$0" "${EXPERIMENT_DIR}/"

# Container paths
CONTAINER_IMAGE="/leonardo_work/EUHPC_D21_101/deployment/singularity/images/nemo_25_11_nccl_2_29_2.sif"

# Container bind mounts
CONTAINER_BIND_SRC=${PROJECT_ROOT}
CONTAINER_BIND_DST=${PROJECT_ROOT}

# ============================================================================
# NCCL Inspector Configuration
# ============================================================================

NCCL_INSPECTOR_OUTPUT_DIR="${EXPERIMENT_DIR}/nccl_logs"
mkdir -p "${NCCL_INSPECTOR_OUTPUT_DIR}"

# NCCL Inspector environment variables (passed into container)
export SINGULARITYENV_NCCL_PROFILER_PLUGIN="/opt/nccl-inspector/ext-profiler/inspector/libnccl-profiler-inspector.so"
export SINGULARITYENV_NCCL_INSPECTOR_ENABLE=1
export SINGULARITYENV_NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=500
export NCCL_INSPECTOR_PROM_DUMP=0  # 0 = JSON Mode (Streaming), 1 = Prometheus Mode (Snapshot)
export SINGULARITYENV_NCCL_INSPECTOR_DUMP_DIR="${NCCL_INSPECTOR_OUTPUT_DIR}"
# Uncomment for verbose event traces:
# export SINGULARITYENV_NCCL_INSPECTOR_DUMP_VERBOSE=1

# ============================================================================
# Standard NCCL environment variables
# ============================================================================

# export UB_SKIPMC=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_CPP_LOG_LEVEL=error
# export NCCL_IB_RETURN_ASYNC_EVENTS=1

# NeMo environment variables
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export SINGULARITYENV_HF_HOME="/.hf_cache"
export SINGULARITYENV_PYTHONPATH="/opt/nvidia-resiliency-ext/src:${SINGULARITYENV_PYTHONPATH:-}"

# ============================================================================
# NCCL TESTS (inside Modalities container)
# ============================================================================

echo "=========================================="
echo "Starting NCCL Tests"
echo "=========================================="

# NCCL test configuration
NCCL_TESTS_CONTAINER_EXPERIMENT_ROOT="${EXPERIMENT_DIR}/nccl_tests/container"
NCCL_TESTS_CONTAINER_TIME_LIMIT="00:10:00"
NUM_RANKS=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))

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
     singularity exec --nv --bind "${CONTAINER_BIND_SRC}:${CONTAINER_BIND_DST}" \
     "${CONTAINER_IMAGE}" ${TEST_CMD} ${TEST_ARGS}

echo "✅ COMPLETED NCCL Container TEST ${TEST_NAME}"


# ============================================================================
# RESILIENCY FEATURES 
# ============================================================================

MONITOR_LOG_DIR="${EXPERIMENT_DIR}/monitor_logs"
mkdir -p "${MONITOR_LOG_DIR}"

# In-Process Restart environment variables
export TORCH_CPP_LOG_LEVEL=error
export TORCH_NCCL_RETHROW_CUDA_ERRORS=0
export NCCL_NVLS_ENABLE=0

# ============================================================================
# PRETRAINING
# ============================================================================

echo "=========================================="
echo "Starting Megatron Bridge Training"
echo "=========================================="

# Configure PyTorch distributed rendezvous to avoid port conflicts
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
# Derive a job-unique port in a high range to reduce collisions
MASTER_PORT=$(( 15000 + SLURM_JOB_ID % 20000 ))
# Capture GPUS_PER_NODE from SLURM allocation
GPUS_PER_NODE=$SLURM_NTASKS_PER_NODE
NNODES=$SLURM_NNODES

export MASTER_ADDR MASTER_PORT GPUS_PER_NODE NNODES

# We run 1 task per node (--ntasks-per-node=1) and let ft_launcher handle the GPUs on that node.
# NOTE: We use --cpu-bind=none to allow the single container task to access all CPUs on the node.
srun --ntasks=$NNODES \
    --ntasks-per-node=1 \
    --cpu-bind=none \
    --output="$EXPERIMENT_DIR/slurm-srun-%j.out" \
    --error="$EXPERIMENT_DIR/slurm-srun-%j.err" \
    singularity exec --nv \
    --bind "${CONTAINER_BIND_SRC}:${CONTAINER_BIND_DST}" \
    --bind "$DATA_ROOT:/data" \
    --bind "${PROJECT_ROOT}/.hf_cache:/.hf_cache" \
    --bind "${PROJECT_ROOT}/tokenizer:/tokenizer" \
    --bind "${CHECKPOINTS_ROOT}:/checkpoints" \
    --bind "${MONITOR_LOG_DIR}:/monitor_logs" \
    --pwd "$EXPERIMENT_DIR" \
    "$CONTAINER_IMAGE" \
    bash -c "
    ft_launcher \
    --rdzv_backend=c10d \
    --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    --nnodes=${NNODES} \
    --nproc-per-node=${GPUS_PER_NODE} \
    --max-restarts=5 \
    --ft-param-rank_section_timeouts=setup:600,step:180,checkpointing:420 \
    --ft-param-rank_out_of_section_timeout=300 \
    --ft-param-initial_rank_heartbeat_timeout=1800 \
    --ft-param-rank_heartbeat_timeout=300 \
    ${RUN_SCRIPT_NAME}
    " || echo "Training failed, check logs"

echo "=========================================="
echo "Job completed at: $(date)"
echo "=========================================="
