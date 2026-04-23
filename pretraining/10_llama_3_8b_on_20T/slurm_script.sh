#!/bin/bash

# ============================================================================
# Run Modalities Training
# ============================================================================

#SBATCH --job-name=modalities-dense-8b-nemotron-cc
#SBATCH --partition=all
##SBATCH --partition=pretraining-256
#SBATCH --qos=critical
#SBATCH --nodes=32
#SBATCH --ntasks-per-node=8
##SBATCH --cpus-per-task=27
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --open-mode=append
#SBATCH --output=/data/results/logs/modalities/8B/%x-%j.out.log
#SBATCH --error=/data/results/logs/modalities/8B/%x-%j.err.log
#SBATCH --exclusive
#SBATCH --array=0-4%1
##SBATCH --nodelist=dgx-3nb-02-[04,14,24,34],dgx-3nb-03-[04,14,24,34],dgx-3nb-04-[04,14,24,34],dgx-3nb-05-[04,14,24],dgx-3nb-08-34,dgx-3nb-09-[04,14],dgx-3nb-14-[14,24,34],dgx-3nb-15-[04,14,24,34],dgx-3nb-16-[04,14,24,34],dgx-3nb-17-[04,14,24] 
##SBATCH --nodelist=dgx-3nc-04-34,dgx-3nd-06-24,dgx-3nd-14-[04,14,24,34],dgx-3nd-15-[04,14,24,34],dgx-3nd-16-[04,14,24,34],dgx-3nd-17-[04,14,24,34],dgx-3nd-18-[04,14,24,34],dgx-3nd-19-[04,14,24,34],dgx-3nd-20-[04,14,34],dgx-3nd-21-[04,14,24,34]
##SBATCH --exclude=dgx-3nb-14-34,dgx-3nb-05-14,dgx-3nb-08-14
##SBATCH --nodelist=dgx-3nb-02-[04,14,24,34],dgx-3nb-03-[04,14,24,34],dgx-3nb-04-[04,14,24,34],dgx-3nb-05-[04,14,24,34],dgx-3nb-06-[04,14,24,34],dgx-3nb-07-[04,14,24,34],dgx-3nb-08-[04,14,34],dgx-3nb-09-[04,24],dgx-3nb-14-[04,14,24],dgx-3nb-15-[04,14,24,34],dgx-3nb-16-[04,14,24,34],dgx-3nb-17-[04,14,24,34],dgx-3nb-18-[04,14,24,34],dgx-3nb-19-[04,14,24,34],dgx-3nb-20-[04,14,24,34],dgx-3nb-21-[04,14,24,34],dgx-3nc-04-24,dgx-3nd-06-24,dgx-3nd-14-24,dgx-3nd-20-34
#SBATCH --nodelist=dgx-3nd-02-[04,14,24,34],dgx-3nd-03-[04,14,24,34],dgx-3nd-04-[04,14,24,34],dgx-3nd-05-[04,14,24,34],dgx-3nd-06-[04,14,34],dgx-3nd-07-[04,14,24,34],dgx-3nd-08-[04,14,24,34],dgx-3nd-09-[04,14,24,34],dgx-4nb-03-04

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

# environment variables for telekom cluster (from Nvidia)
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TOKENIZERS_PARALLELISM=False
############### changed by ms temporary export NCCL_NVLS_ENABLE=0
export TORCH_NCCL_HIGH_PRIORITY=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 #(up from 1 if deepep/hybridep are used, else 8)
export NVTE_FWD_LAYERNORM_SM_MARGIN=20
export NVTE_BWD_LAYERNORM_SM_MARGIN=20
export NVLINK_DOMAIN_SIZE=8
export USE_MNNVL=0
export NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8

# New ones 
export NCCL_IB_QPS_PER_CONNECTION=8
export NCCL_IB_SPLIT_DATA_ON_QPS=0
#Change those cvariables if the the RDMA intrefaces have different names!!!!!
export NCCL_NVLS_ENABLE=0
export NCCL_SHARP_DISABLE=1

# ============================================================================
# NOTE CHANGE BELOW NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

DATA_ROOT_ON_HOST=/data
COLD_CONFIG_PATH_ON_HOST=soofi_llama3_8b_32nodes.yaml
WARMSTART_CONFIG_PATH_ON_HOST=soofi_llama3_8b_${SLURM_NNODES}nodes_warmstart.yaml
OUTPUT_ROOT_ON_HOST=/data/results/modalities
HF_HOME_ON_HOST=/data/cache/hf_home
ROOT_HOME_ON_HOST=/data/cache/root_homes_for_containers/02
USER_HOME_ON_HOST=/data/cache/user_homes_for_containers/$USER/modalities_trainings

MODALITIES_CONTAINER_IMAGE="/data/enroot/images/nemo-custom+modalities.sqsh"
NCCL_CONTAINER_IMAGE="/data/enroot/images/hpc-benchmarks-25.09.sqsh"

# --- Feature Toggles ---
ENABLE_NCCL_TESTS=true        # Set to false to skip NCCL performance tests

# ============================================================================
# NOTE CHANGE ABOVE NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

# EXPERIMENT_DIR="${OUTPUT_ROOT_ON_HOST}/modalities-run-${SLURM_JOB_ID}"
EXPERIMENT_DIR="${OUTPUT_ROOT_ON_HOST}/modalities-8B-run-on-20T"

mkdir -p "${EXPERIMENT_DIR}/logs"
mkdir -p "${EXPERIMENT_DIR}/errors"

if [[ ! -f "${COLD_CONFIG_PATH_ON_HOST}" ]]; then
  echo "Cold-start config not found: ${COLD_CONFIG_PATH_ON_HOST}" >&2
  exit 1
fi

if [[ ! -f "${WARMSTART_CONFIG_PATH_ON_HOST}" ]]; then
  echo "Warmstart config not found: ${WARMSTART_CONFIG_PATH_ON_HOST}" >&2
  exit 1
fi

install --mode=666 "$0" "${EXPERIMENT_DIR}/slurm_script.sh"

GPUS_PER_NODE=${SLURM_GPUS_ON_NODE:-8}

# NCCL test configuration
NCCL_TESTS_CONTAINER_EXPERIMENT_ROOT="${EXPERIMENT_DIR}/nccl_tests/container"
NCCL_TESTS_CONTAINER_TIME_LIMIT="00:10:00"
NCCL_NUM_RANKS=$((SLURM_NNODES * GPUS_PER_NODE))

# Proxy setup
export HTTP_PROXY='http://10.130.0.8:3128/'
export HTTPS_PROXY='http://10.130.0.8:3128/'
export http_proxy='http://10.130.0.8:3128/'
export https_proxy='http://10.130.0.8:3128/'

# NCCL environment variables
# export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH
NCCL_DEBUG_LOG_DIR1="${EXPERIMENT_DIR}/logs/nccl_debug_${SLURM_JOB_ID}"
mkdir -p "${NCCL_DEBUG_LOG_DIR1}"
export NCCL_DEBUG_FILE="${NCCL_DEBUG_LOG_DIR1}/nccl_debug.%h.%p.log"

# ============================================================================
# NCCL TESTS
# ============================================================================

if [ "$ENABLE_NCCL_TESTS" = true ]; then
    echo "=========================================="
    echo "Starting NCCL Tests"
    echo "=========================================="

    TEST_NAME="all_reduce_perf_mpi"
    TEST_ARGS="-b 8 -f 2 -g 1 -d float -e 16G"

    NCCL_TEST_LOG_FOLDER="${NCCL_TESTS_CONTAINER_EXPERIMENT_ROOT}/${NCCL_NUM_RANKS}/${SLURM_JOB_ID}"
    NCCL_TEST_OUT_LOG_FILE_PATH="${NCCL_TEST_LOG_FOLDER}/${TEST_NAME}_N${SLURM_JOB_NUM_NODES}n${NCCL_NUM_RANKS}_pyxis.out.log"
    NCCL_TEST_ERR_LOG_FILE_PATH="${NCCL_TEST_LOG_FOLDER}/${TEST_NAME}_N${SLURM_JOB_NUM_NODES}n${NCCL_NUM_RANKS}_pyxis.err.log"
    NCCL_DEBUG_LOG_DIR2="${NCCL_TEST_LOG_FOLDER}/${TEST_NAME}_N${SLURM_JOB_NUM_NODES}n${NCCL_NUM_RANKS}"
    mkdir -p "$NCCL_DEBUG_LOG_DIR2"
    NCCL_DEBUG_LOG_FILE="${NCCL_DEBUG_LOG_DIR2}/nccl_debug.%h.%p.log"

    mkdir -p "${NCCL_TEST_LOG_FOLDER}"

    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH NCCL_DEBUG_FILE="${NCCL_DEBUG_LOG_FILE}" \
      srun --time=$NCCL_TESTS_CONTAINER_TIME_LIMIT \
        --output="${NCCL_TEST_OUT_LOG_FILE_PATH}" \
        --error="${NCCL_TEST_ERR_LOG_FILE_PATH}" \
        --ntasks-per-node=8 \
        --cpus-per-task=27 \
        --mpi=pmix \
        --container-image=${NCCL_CONTAINER_IMAGE} \
        bash -c "\
          echo \"SLURM_PROCID=\$SLURM_PROCID SLURM_LOCALID=\$SLURM_LOCALID SLURM_NODEID=\$SLURM_NODEID HOST=\$(hostname)\" && \
          numactl --cpunodebind=\$((SLURM_LOCALID/4)) --membind=\$((SLURM_LOCALID/4)) \
          ${TEST_NAME} ${TEST_ARGS} \
        "

    echo "✅ COMPLETED NCCL Container TEST ${TEST_NAME}"
fi

# ============================================================================
# PRETRAINING
# ============================================================================

echo "=========================================="
echo "Starting Modalities Training"
echo "=========================================="


# If USER is root mount the ROOT_HOME_ON_HOST as /root, 
# else mount the USER_HOME_ON_HOST as /home/$USER
if [ "$USER" = "root" ]; then
    HOME_MOUNT_SOURCE="${ROOT_HOME_ON_HOST}"
    HOME_MOUNT_TARGET="/root"
else
    HOME_MOUNT_SOURCE="${USER_HOME_ON_HOST}"
    HOME_MOUNT_TARGET="/home/${USER}"
fi

mkdir -p "${HOME_MOUNT_SOURCE}"

# Warmstart stuff
LATEST_CHECKPOINT_INFO_ON_HOST=$(find "${EXPERIMENT_DIR}" -type f -path "*/checkpoints/last_checkpoint_info.json" -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 1 | awk '{print $2}')

MODALITIES_SUBCOMMAND="run"
MODALITIES_CONFIG_ON_HOST="${EXPERIMENT_DIR}/config_cold.yaml"
MODALITIES_CONFIG_IN_CONTAINER="/results/config_cold.yaml"
LAST_CHECKPOINT_INFO_IN_CONTAINER=""

if [[ -n "${LATEST_CHECKPOINT_INFO_ON_HOST}" && -f "${LATEST_CHECKPOINT_INFO_ON_HOST}" ]]; then
  MODALITIES_SUBCOMMAND="warmstart"
  MODALITIES_CONFIG_ON_HOST="${EXPERIMENT_DIR}/config_warmstart.yaml"
  MODALITIES_CONFIG_IN_CONTAINER="/results/config_warmstart.yaml"
  LAST_CHECKPOINT_INFO_IN_CONTAINER="/workspace/last_checkpoint_info.json"
  echo "Warmstart enabled. Using checkpoint info: ${LATEST_CHECKPOINT_INFO_ON_HOST}"
else
  echo "Warmstart not enabled. No checkpoint info found under ${EXPERIMENT_DIR}."
fi

if [[ "${MODALITIES_SUBCOMMAND}" == "run" ]]; then
  install --mode=666 "${COLD_CONFIG_PATH_ON_HOST}" "${MODALITIES_CONFIG_ON_HOST}"
else
  if [[ -f "${EXPERIMENT_DIR}/config_warmstart.yaml" ]]; then
    NEXT_WARMSTART_INDEX=$(ls -1 "${EXPERIMENT_DIR}"/config_warmstart_*.yaml 2>/dev/null | sed -E 's/.*config_warmstart_([0-9]+)\.yaml/\1/' | sort -n | tail -n 1 || true)
    if [[ -z "${NEXT_WARMSTART_INDEX}" ]]; then
      NEXT_WARMSTART_INDEX=0
    else
      NEXT_WARMSTART_INDEX=$((NEXT_WARMSTART_INDEX + 1))
    fi
    mv "${EXPERIMENT_DIR}/config_warmstart.yaml" "${EXPERIMENT_DIR}/config_warmstart_${NEXT_WARMSTART_INDEX}.yaml"
  fi
  install --mode=666 "${WARMSTART_CONFIG_PATH_ON_HOST}" "${MODALITIES_CONFIG_ON_HOST}"
fi

if grep -E '^\s*mode:\s*ONLINE\s*$' "${MODALITIES_CONFIG_ON_HOST}" >/dev/null; then
    if [ -z "$WANDB_API_KEY" ]; then
        echo "Error: WANDB_MODE is set to online in the config file but WANDB_API_KEY is not set."
        echo "Please set the WANDB_API_KEY environment variable to use W&B in online mode."
        exit 1
    fi
fi

CONTAINER_MOUNTS="${DATA_ROOT_ON_HOST}:/data:ro,${EXPERIMENT_DIR}:/results,${HF_HOME_ON_HOST}:/hf_home,${HOME_MOUNT_SOURCE}:${HOME_MOUNT_TARGET}"
if [[ -n "${LATEST_CHECKPOINT_INFO_ON_HOST}" && -f "${LATEST_CHECKPOINT_INFO_ON_HOST}" ]]; then
  CONTAINER_MOUNTS+=",${LATEST_CHECKPOINT_INFO_ON_HOST}:/workspace/last_checkpoint_info.json:ro"
fi

export OUTPUT_LOG_FILE_PATH="${EXPERIMENT_DIR}/logs/slurm-srun-${SLURM_JOB_ID}.out.log"
export ERROR_LOG_FILE_PATH="${EXPERIMENT_DIR}/logs/slurm-srun-${SLURM_JOB_ID}.err.log"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$(( 15000 + SLURM_JOB_ID % 20000 ))


srun --mpi=pmix \
    --output="${OUTPUT_LOG_FILE_PATH}" \
    --error="${ERROR_LOG_FILE_PATH}" \
    --container-image=${MODALITIES_CONTAINER_IMAGE} \
    --container-mounts="${CONTAINER_MOUNTS}" \
    bash -lc "\
        export RANK=\$SLURM_PROCID
        export LOCAL_RANK=\$SLURM_LOCALID
        export WORLD_SIZE=$SLURM_NTASKS
        export MASTER_ADDR=${MASTER_ADDR}
        export MASTER_PORT=${MASTER_PORT}
        numactl --cpunodebind=\$((SLURM_LOCALID/4)) --membind=\$((SLURM_LOCALID/4)) \
        python /opt/modalities/src/modalities/__main__.py ${MODALITIES_SUBCOMMAND} \
            --config_file_path ${MODALITIES_CONFIG_IN_CONTAINER} \
            --experiments_root_path /results \
            --error_log_folder /results/errors/${SLURM_JOB_ID} \
            ${LAST_CHECKPOINT_INFO_IN_CONTAINER:+--last_checkpoint_info_file_path ${LAST_CHECKPOINT_INFO_IN_CONTAINER}} \
    "

echo "=========================================="
echo "Job completed at: $(date)"
echo "=========================================="
