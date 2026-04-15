#!/bin/bash

# ============================================================================
# Run Megatron Bridge Training of Nemotron 3 Nano architecture
# ============================================================================

#SBATCH --job-name=all2all-pretrain-nemotron-3-nano-20T
#SBATCH --partition=all
##SBATCH --partition=pretraining-512
#SBATCH --qos=critical
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=8
##SBATCH --cpus-per-task=27
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --open-mode=append
#SBATCH --output=/data/results/logs/%x-%j.out.log
##SBATCH --error=/data/results/logs/%x-%j.err.log
#SBATCH --exclusive
#SBATCH --array=0-2%1
##SBATCH --nodelist=dgx-3nb-02-[04,14,24,34],dgx-3nb-03-[04,14,24,34],dgx-3nb-04-[04,14,24,34],dgx-3nb-05-[04,14,24,34],dgx-3nb-06-[04,14,24,34],dgx-3nb-07-[04,14,24,34],dgx-3nb-08-[04,14,24,34],dgx-3nb-09-[04,14,24,34],dgx-3nb-14-[04,14,24],dgx-3nb-15-[04,14,24,34],dgx-3nb-16-[04,14,24,34],dgx-3nb-17-[04,14,24,34],dgx-3nb-18-[04,14,24,34],dgx-3nb-19-[04,14,24,34],dgx-3nb-20-[04,14,24,34],dgx-3nb-21-[04,14,24,34],dgx-3nc-04-24
##SBATCH --exclude=dgx-3nc-04-34,dgx-3nd-02-[04,14,24,34],dgx-3nd-03-[04,14,24,34],dgx-3nd-04-[04,14,24,34],dgx-3nd-05-[04,14,24,34],dgx-3nd-06-[04,14,34],dgx-3nd-07-[04,14,24,34],dgx-3nd-08-[04,14,24,34],dgx-3nd-09-[04,14,24,34],dgx-3nd-14-[04,14,24,34],dgx-3nd-15-[04,14,24,34],dgx-3nd-16-[04,14,24,34],dgx-3nd-17-[04,14,24,34],dgx-3nd-18-[04,14,24,34],dgx-3nd-19-[04,14,24,34],dgx-3nd-20-[04,14,34],dgx-3nd-21-[04,14,24,34],dgx-3nb-14-34
#SBATCH --nodelist=dgx-3nb-02-[04,14,24,34],dgx-3nb-03-[04,14,24,34],dgx-3nb-04-[04,14,24,34],dgx-3nb-05-[04,14,24,34],dgx-3nb-06-[04,14,24,34],dgx-3nb-07-[04,14,24,34],dgx-3nb-08-[04,14,34],dgx-3nb-09-[04,24,34],dgx-3nb-14-[04,14,24],dgx-3nb-15-[04,14,24,34],dgx-3nb-16-[04,14,24,34],dgx-3nb-17-[04,14,24,34],dgx-3nb-18-[04,14,24,34],dgx-3nb-19-[04,14,24,34],dgx-3nb-20-[04,14,24,34],dgx-3nb-21-[04,14,24,34],dgx-3nc-04-24,dgx-3nd-06-24,dgx-3nd-20-34,dgx-3nd-14-24

set -Eeuxo pipefail
echo "Script parameters: $@"
sinfo

export ALERT_SCRIPT_DIR=$PWD
trap 'bash "${ALERT_SCRIPT_DIR}/teams_alert.sh" "${SLURM_JOB_ID:-}" "${OUTPUT_LOG_FILE_PATH:-}" "${ERROR_LOG_FILE_PATH:-}"' ERR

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

export TORCH_NCCL_TRACE_BUFFER_SIZE=10485760  # 10MB
export TORCH_NCCL_DUMP_ON_TIMEOUT=1

# New ones 
export NCCL_IB_QPS_PER_CONNECTION=8
export NCCL_IB_SPLIT_DATA_ON_QPS=0
#Change those cvariables if the the RDMA intrefaces have different names!!!!!
export NCCL_NVLS_ENABLE=0
export NCCL_SHARP_DISABLE=1

# ============================================================================
# NOTE CHANGE BELOW NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

RUN_SCRIPT="recipe_nemotron_3_nano.py"
RUN_SCRIPT_STORE="recipe_nemotron_3_nano_${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_${SLURM_ARRAY_TASK_ID}}.py"
RESULTS_DIR_ON_HOST=/data/results/nemotron-3-nano_on_20T_tokens
HF_HOME_ON_HOST=/data/cache/hf_home
DATA_DIR_ON_HOST=/data/pretraining/20T_ende/megatron
DATA_CACHE_ON_HOST=/data/cache/dataset_indices/nemotron-3-nano_on_20T
ROOT_HOME_ON_HOST=/data/cache/root_homes_for_containers/01
USER_HOME_ON_HOST=/data/cache/user_homes_for_containers/$USER/m-bridge_trainings

NEMO_CONTAINER_IMAGE="/data/enroot/images/nemo-26.02.sqsh"
NCCL_CONTAINER_IMAGE="/data/enroot/images/hpc-benchmarks-25.09.sqsh"

# --- Feature Toggles ---
ENABLE_NCCL_TESTS=true        # Set to false to skip NCCL performance tests

# ============================================================================
# NOTE CHANGE ABOVE NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

# EXPERIMENT_DIR="${RESULTS_DIR_ON_HOST}/nemotron-3-nano-20T-experiments-${SLURM_JOB_ID}"
# EXPERIMENT_DIR="${RESULTS_DIR_ON_HOST}/the-big-run-2"
EXPERIMENT_DIR="${RESULTS_DIR_ON_HOST}/the-big-run-4"

echo "Results under ${EXPERIMENT_DIR}"

mkdir -p "${EXPERIMENT_DIR}/checkpoints"
mkdir -p "${EXPERIMENT_DIR}/logs"

install --mode=666 "${RUN_SCRIPT}" "${EXPERIMENT_DIR}/${RUN_SCRIPT_STORE}"
install --mode=666 "$0" "${EXPERIMENT_DIR}/slurm_script_${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_${SLURM_ARRAY_TASK_ID}}.sh"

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
# export WANDB_MODE=offline
export WANDB_MODE=online
export UB_SKIPMC=0
export HF_HOME="/hf_home"

# If W&B is used in online mode, check if the API key is set, otherwise exit with an error.
if [ "$WANDB_MODE" = "online" ] && [ -z "$WANDB_API_KEY" ]; then
    echo "Error: WANDB_MODE is set to online but WANDB_API_KEY is not set."
    echo "Please set the WANDB_API_KEY environment variable to use W&B in online mode."
    exit 1
fi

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

# ==========================================================================
# NCCL TESTS
# ==========================================================================

if [ "$ENABLE_NCCL_TESTS" = true ]; then
    echo "=========================================="
    echo "Starting NCCL Tests"
    echo "=========================================="

    # TEST_NAME="all_reduce_perf"
    TEST_NAME="all_reduce_perf_mpi"
    TEST_ARGS="-b 8 -f 2 -g 1 -d float -e 16GB"

    NCCL_TEST_LOG_FOLDER="${NCCL_TESTS_CONTAINER_EXPERIMENT_ROOT}/${NUM_RANKS}/${SLURM_JOB_ID}"
    NCCL_TEST_OUT_LOG_FILE_PATH="${NCCL_TEST_LOG_FOLDER}/${TEST_NAME}_N${SLURM_JOB_NUM_NODES}n${NUM_RANKS}.out.log"
    NCCL_TEST_ERR_LOG_FILE_PATH="${NCCL_TEST_LOG_FOLDER}/${TEST_NAME}_N${SLURM_JOB_NUM_NODES}n${NUM_RANKS}.err.log"

    mkdir -p "${NCCL_TEST_LOG_FOLDER}"

    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH srun --time=$NCCL_TESTS_CONTAINER_TIME_LIMIT \
        --output="${NCCL_TEST_OUT_LOG_FILE_PATH}" \
        --error="${NCCL_TEST_ERR_LOG_FILE_PATH}" \
        --mpi=pmix \
        --container-image=${NCCL_CONTAINER_IMAGE} \
        bash -c "\
          numactl --cpunodebind=\$((SLURM_LOCALID/4)) --membind=\$((SLURM_LOCALID/4)) \
          ${TEST_NAME} ${TEST_ARGS} \
        "

    echo "✅ COMPLETED NCCL Container TEST ${TEST_NAME}"
fi

# ==========================================================================
# PRETRAINING
# ==========================================================================

echo "=========================================="
echo "Starting Megatron Bridge Training"
echo "=========================================="

# If USER is root mount the ROOT_HOME_ON_HOST as /root, else mount the USER_HOME_ON_HOST as /home/$USER
if [ "$USER" = "root" ]; then
    HOME_MOUNT_SOURCE="${ROOT_HOME_ON_HOST}"
    HOME_MOUNT_TARGET="/root"
else
    HOME_MOUNT_SOURCE="${USER_HOME_ON_HOST}"
    HOME_MOUNT_TARGET="/home/${USER}"
fi

mkdir -p "${HOME_MOUNT_SOURCE}"
export OUTPUT_LOG_FILE_PATH="${EXPERIMENT_DIR}/logs/slurm-srun-${SLURM_JOB_ID}.out.log"
export ERROR_LOG_FILE_PATH="${EXPERIMENT_DIR}/logs/slurm-srun-${SLURM_JOB_ID}.err.log"
# --error="$ERROR_LOG_FILE_PATH" \

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$(( 15000 + SLURM_JOB_ID % 20000 ))
WORLD_SIZE=$(( SLURM_NNODES * SLURM_NTASKS_PER_NODE ))

CONTAINER_MOUNTS="${EXPERIMENT_DIR}:/results,${HF_HOME_ON_HOST}:/hf_home,${DATA_DIR_ON_HOST}:${DATA_DIR_ON_HOST},${HOME_MOUNT_SOURCE}:${HOME_MOUNT_TARGET},${DATA_CACHE_ON_HOST}:/cache/dataset_indices"

# Fix for int32 overflow in consumed_train_samples in state.py
SCRIPT_DIR="${PWD}"
FIXED_STATE_FILE_ON_HOST="${SCRIPT_DIR}/fixed_state.py"

if [ ! -f "${FIXED_STATE_FILE_ON_HOST}" ]; then
  echo "Error: ${FIXED_STATE_FILE_ON_HOST} not found."
  exit 1
fi


CONTAINER_MOUNTS="${CONTAINER_MOUNTS},${FIXED_STATE_FILE_ON_HOST}:/opt/Megatron-Bridge/src/megatron/bridge/training/state.py"
# Alternative fix for int32 overflow issue
      # sed -i 's/int32/int64/g' /opt/Megatron-Bridge/src/megatron/bridge/training/state.py && \
    # --container-writable \

# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

srun --mpi=pmix \
    --output="$OUTPUT_LOG_FILE_PATH" \
    --container-image=${NEMO_CONTAINER_IMAGE} \
    --container-mounts=${CONTAINER_MOUNTS} \
    bash -lc "\
      export RANK=\$SLURM_PROCID
      export LOCAL_RANK=\$SLURM_LOCALID
      export WORLD_SIZE=$SLURM_NTASKS
      export MASTER_ADDR=${MASTER_ADDR}
      export MASTER_PORT=${MASTER_PORT}
      cd /results && \
      numactl --cpunodebind=\$((SLURM_LOCALID/4)) --membind=\$((SLURM_LOCALID/4)) \
      python ${RUN_SCRIPT_STORE}"

echo "=========================================="
echo "Job completed at: $(date)"
echo "=========================================="
