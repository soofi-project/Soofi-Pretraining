#!/bin/bash

# ============================================================================
# Leonardo SLURM Job Script
# Purpose: Run NCCL tests followed by Megatron Bridge Training
# ============================================================================

#SBATCH --job-name=megatron-bridge-train
#SBATCH --account=euhpc_e05_119
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg #normal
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
RUN_SCRIPT="llama31_8b_recipe.py"

# ============================================================================
# NOTE CHANGE ABOVE NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

EXPERIMENT_DIR="${PROJECT_ROOT}/experiments/megatron-bridge-train-${SLURM_JOB_ID}"
NEMO_EXPERIMENT_ROOT="${EXPERIMENT_DIR}"

# Create experiment directory
mkdir -p "${EXPERIMENT_DIR}"
mkdir -p "${NEMO_EXPERIMENT_ROOT}"

# Link checkpoints directory to experiment directory
ln -s "${CHECKPOINTS_ROOT}" "${EXPERIMENT_DIR}/checkpoints"

cp "${RUN_SCRIPT}" "${EXPERIMENT_DIR}/"
cp "$0" "${EXPERIMENT_DIR}/"

# Container paths
NEMO_IMAGE="/leonardo_work/EUHPC_D21_101/deployment/singularity/images/nemo_container_25_11_nemotron_3_nano.sif"
NCCL_TESTS_CONTAINER_IMAGE="/leonardo_work/EUHPC_D21_101/deployment/singularity/images/nemo_container_25_11_nemotron_3_nano_with_mpi.sif"

# Container bind mounts
CONTAINER_BIND_SRC=${PROJECT_ROOT}
CONTAINER_BIND_DST=${PROJECT_ROOT}

# NCCL test configuration
NCCL_TESTS_CONTAINER_EXPERIMENT_ROOT="${EXPERIMENT_DIR}/nccl_tests/container"
NCCL_TESTS_CONTAINER_TIME_LIMIT="00:10:00"
NUM_RANKS=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))

# NCCL environment variables
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH
# export NCCL_IB_RETURN_ASYNC_EVENTS=1

# NeMo environment variables
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export SINGULARITYENV_HF_HOME="/.hf_cache"

# ============================================================================
# NCCL TESTS (inside Modalities container)
# ============================================================================

echo "=========================================="
echo "Starting NCCL Tests"
echo "=========================================="

TEST_NAME="all_reduce_perf"
TEST_CMD="/nccl-tests/build/${TEST_NAME}"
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
     "${NCCL_TESTS_CONTAINER_IMAGE}" ${TEST_CMD} ${TEST_ARGS}

echo "✅ COMPLETED NCCL Container TEST ${TEST_NAME}"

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
WORLD_SIZE=$(( SLURM_NNODES * SLURM_NTASKS_PER_NODE ))
export MASTER_ADDR MASTER_PORT WORLD_SIZE

srun --mpi=pmix_v3 \
    --ntasks=$SLURM_JOB_NUM_NODES \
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
    --pwd "$EXPERIMENT_DIR" \
    "$NEMO_IMAGE" \
    torchrun \
    --nproc_per_node=4 \
    --nnodes=$SLURM_JOB_NUM_NODES \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    "${RUN_SCRIPT}" || echo "Training failed, check logs"

echo "=========================================="
echo "Job completed at: $(date)"
echo "=========================================="
