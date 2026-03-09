#!/bin/bash

# ============================================================================
# Run Megatron Bridge Training of Nemotron 3 Nano architecture (ft_launcher)
# ============================================================================

#SBATCH --job-name=megatron-bridge-train-nemotron-3-nano
#SBATCH --partition=all
#SBATCH --qos=small
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=28
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --output=%x-%j.out.log
#SBATCH --error=%x-%j.err.log
#SBATCH --exclusive

set -Eeuxo pipefail
sinfo

########### added by ms
  # --- NVIDIA / Mellanox ---
export MELLANOX_VISIBLE_DEVICES="all"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
  # --- UCX ---
export UCX_TLS="rc"
export UCX_NET_DEVICES="mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1,mlx5_10:1,mlx5_13:1,mlx5_14:1,mlx5_15:1"
  # --- NCCL ---
export NCCL_IB_HCA="=mlx5_4,mlx5_7,mlx5_8,mlx5_9,mlx5_10,mlx5_13,mlx5_14,mlx5_15"
export NCCL_SOCKET_IFNAME="bond0"
export NCCL_NVLS_ENABLE="1"
export NCCL_P2P_LEVEL="NVL"
export NCCL_MIN_CTAS="16"
  # --- MPI / PMIx ---
export PMIX_MCA_gds="hash"
export OMPI_ALLOW_RUN_AS_ROOT="1"
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1"
export OMPI_MCA_btl_openib_warn_default_gid_prefix="0"
export OMPI_MCA_coll_hcoll_enable="0"
export MCA_btl_tcp_if_include="bond0"
export MCA_oob_tcp_if_include="bond0"
  # --- NVTransformer Engine ---
export NVTE_UB_SOCKET_IFNAME="bond0"
  # --- Gloo ---
export GLOO_SOCKET_IFNAME="bond0"
  # --- Slurm ---
export SLURM_CPU_BIND="none"
############### added by ms - end


# ============================================================================
# NOTE CHANGE BELOW NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

RUN_SCRIPT="recipe_nemotron_3_nano.py"
RESULTS_DIR_ON_HOST=/data/results/nemotron-3-nano_ft_launcher
HF_HOME_ON_HOST=/data/cache/hf_home
DATA_DIR_ON_HOST=/data/otc-prod-bucket/preprocessing/preprocessed/Nemotron-CC/tokenized/megatron
DATA_CACHE_ON_HOST=/data/cache/dataset_indices
ROOT_HOME_ON_HOST=/data/cache/root_homes_for_containers/01

NEMO_CONTAINER_IMAGE="/data/enroot/images/nemo-26.02.sqsh"
NCCL_CONTAINER_IMAGE="/data/enroot/images/hpc-benchmarks-25.09.sqsh"

# --- Feature Toggles ---
ENABLE_NCCL_TESTS=false        # Set to false to skip NCCL performance tests

# --- Fault Tolerance Settings ---
FT_MAX_RESTARTS=5

# ============================================================================
# NOTE CHANGE ABOVE NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

EXPERIMENT_DIR="${RESULTS_DIR_ON_HOST}/nemotron-3-nano-3T-train-experiments-${SLURM_JOB_ID}"
# EXPERIMENT_DIR="${RESULTS_DIR_ON_HOST}/nemotron-3-nano-3T-train-for-real"

mkdir -p "${EXPERIMENT_DIR}/checkpoints"
mkdir -p "${EXPERIMENT_DIR}/logs"

install --mode=666 "${RUN_SCRIPT}" "${EXPERIMENT_DIR}/"
install --mode=666 "$0" "${EXPERIMENT_DIR}/slurm_script.sh"

# NCCL test configuration
NCCL_TESTS_CONTAINER_EXPERIMENT_ROOT="${EXPERIMENT_DIR}/nccl_tests/container"
NCCL_TESTS_CONTAINER_TIME_LIMIT="00:10:00"
NUM_RANKS=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))

# NCCL environment variables
# export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH

# NeMo environment variables
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
# export WANDB_MODE=online
# export WANDB_API_KEY="$(cat /home/timm.ruland/dev/SoofiTraining/pretraining/wand_api_key)"
export UB_SKIPMC=0
export HF_HOME="/hf_home"

# Proxy setup
export HTTP_PROXY='http://10.130.0.8:3128/'
export HTTPS_PROXY='http://10.130.0.8:3128/'
export http_proxy='http://10.130.0.8:3128/'
export https_proxy='http://10.130.0.8:3128/'

# environment variables for telekom cluster (from Nvidia)
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TOKENIZERS_PARALLELISM=False
############### changed by ms temporary export NCCL_NVLS_ENABLE=0
export TORCH_NCCL_HIGH_PRIORITY=1
export CUDA_DEVICE_MAX_CONNECTIONS=32 #(up from 1 if deepep/hybridep are used, else 8)
export NVTE_FWD_LAYERNORM_SM_MARGIN=20
export NVTE_BWD_LAYERNORM_SM_MARGIN=20
export NVLINK_DOMAIN_SIZE=8
export USE_MNNVL=0
export NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8


export TORCH_NCCL_RETHROW_CUDA_ERRORS=0
export NCCL_NVLS_ENABLE=0 # TEST THIS FLAG

# ==========================================================================
# NCCL TESTS (Pyxis container override)
# ==========================================================================

if [ "$ENABLE_NCCL_TESTS" = true ]; then
    echo "=========================================="
    echo "Starting NCCL Tests (Pyxis)"
    echo "=========================================="

    # TEST_NAME="all_reduce_perf"
    TEST_NAME="all_reduce_perf_mpi"
    TEST_CMD="/workspace/microbenchmarks/nccl_tests/${TEST_NAME}"
    TEST_ARGS="-b 8 -e 8G -f 2 -g 1 -d float"

    NCCL_TEST_LOG_FOLDER="${NCCL_TESTS_CONTAINER_EXPERIMENT_ROOT}/${NUM_RANKS}/${SLURM_JOB_ID}"
    NCCL_TEST_OUT_LOG_FILE_PATH="${NCCL_TEST_LOG_FOLDER}/${TEST_NAME}_N${SLURM_JOB_NUM_NODES}n${NUM_RANKS}_pyxis.out.log"
    NCCL_TEST_ERR_LOG_FILE_PATH="${NCCL_TEST_LOG_FOLDER}/${TEST_NAME}_N${SLURM_JOB_NUM_NODES}n${NUM_RANKS}_pyxis.err.log"

    mkdir -p "${NCCL_TEST_LOG_FOLDER}"

    srun --time=$NCCL_TESTS_CONTAINER_TIME_LIMIT \
        --output="${NCCL_TEST_OUT_LOG_FILE_PATH}" \
        --error="${NCCL_TEST_ERR_LOG_FILE_PATH}" \
        --mpi=pmix \
        --container-image=${NCCL_CONTAINER_IMAGE} \
        ${TEST_CMD} ${TEST_ARGS}

    echo "✅ COMPLETED NCCL Container TEST ${TEST_NAME}"
fi

# ==========================================================================
# PRETRAINING (ft_launcher instead of torchrun)
# ==========================================================================

echo "=========================================="
echo "Starting Megatron Bridge Training (ft_launcher)"
echo "=========================================="

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$(( 15000 + SLURM_JOB_ID % 20000 ))
WORLD_SIZE=$(( SLURM_NNODES * SLURM_NTASKS_PER_NODE ))

# Keep these explicit for readability (matches your torchrun settings)
NNODES="${SLURM_JOB_NUM_NODES}"
GPUS_PER_NODE="${SLURM_NTASKS_PER_NODE}"

srun --mpi=pmix \
    --ntasks=$SLURM_JOB_NUM_NODES \
    --ntasks-per-node=1 \
    --output="$EXPERIMENT_DIR/logs/slurm-srun-%j.out.log" \
    --error="$EXPERIMENT_DIR/logs/slurm-srun-%j.err.log" \
    --container-image=${NEMO_CONTAINER_IMAGE} \
    --container-mounts=${EXPERIMENT_DIR}:/results,${HF_HOME_ON_HOST}:/hf_home,${DATA_DIR_ON_HOST}:${DATA_DIR_ON_HOST},${ROOT_HOME_ON_HOST}:/root,${DATA_CACHE_ON_HOST}:/cache/dataset_indices \
    bash -lc "cd /results && \
      ft_launcher \
        --rdzv_backend=c10d \
        --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
        --nproc_per_node=${SLURM_NTASKS_PER_NODE} \
        --nnodes=${SLURM_JOB_NUM_NODES} \
        --max-restarts=${FT_MAX_RESTARTS} \
        --ft-param-rank_out_of_section_timeout=300 \
        --ft-param-initial_rank_heartbeat_timeout=1800 \
        --ft-param-rank_heartbeat_timeout=300 \
        --rdzv_id=${SLURM_JOB_ID} \
        ${RUN_SCRIPT}" \
    || { echo "Training failed, check logs"; exit 1; }
    # --cpu-bind=none \

echo "=========================================="
echo "Job completed at: $(date)"
echo "=========================================="