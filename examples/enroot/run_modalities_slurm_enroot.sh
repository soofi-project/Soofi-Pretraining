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

# ============================================================================
# NOTE CHANGE ABOVE NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

mkdir -p "${OUTPUT_ROOT}"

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
