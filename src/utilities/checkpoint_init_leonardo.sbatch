#!/bin/bash

# ============================================================================
# Leonardo SLURM Job Script
# Purpose: Run NCCL tests followed by Megatron Bridge Training
# ============================================================================

#SBATCH --job-name=hf_checkpoint_init
#SBATCH --account=euhpc_e05_119
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal #boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out.log
#SBATCH --error=%x-%j.err.log
#SBATCH --exclusive

set -eux
module purge


# ============================================================================
# NOTE CHANGE BELOW NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

PROJECT_ROOT="/leonardo/home/userexternal/truland0/dev/megatron/SoofiTraining"

OUTPUT_DIR="/leonardo_work/EUHPC_D21_101/truland/models/initial_hf_checkpoints/qwen3-65b-with-gpt-oss-tokenizer"

HF_CONFIG="${PROJECT_ROOT}/examples/qwen3_65b_hf_config.json"
TOKENIZER="openai/gpt-oss-120b"

# NOTE: Download the HF tokenizer before hand via (on the login node):

# SINGULARITYENV_HF_HOME="$HF_HOME$" singularity exec \
#     --bind "${HF_HOME}:${HF_HOME}" \
#     /leonardo_work/EUHPC_D21_101/deployment/singularity/images/nemo_25_11_nccl_2_29_2.sif \
#     python -c "from transformers import AutoTokenizer; tokenizer = AutoTokenizer.from_pretrained('openai/gpt-oss-120b')"

# ============================================================================
# NOTE CHANGE ABOVE NEEDED FOR YOUR SYSTEM !!!
# ============================================================================

NEMO_IMAGE="/leonardo_work/EUHPC_D21_101/deployment/singularity/images/nemo_25_11_nccl_2_29_2.sif"

LOG_DIR="${PROJECT_ROOT}/logs"

cd "${PROJECT_ROOT}"

mkdir -p "${LOG_DIR}"
mkdir -p "${OUTPUT_DIR}"

# NCCL environment variables
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH

# Huggignface environment variables
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export SINGULARITYENV_HF_HOME=$HF_HOME


# ============================================================================
# Checkpoint Creation
# ============================================================================

echo "=========================================="
echo "Starting Checkpoint Creation"
echo "=========================================="

srun --mpi=pmix_v3 \
    --ntasks=$SLURM_JOB_NUM_NODES \
    --ntasks-per-node=1 \
    --cpu-bind=none \
    --output="$LOG_DIR/slurm-srun-%j.out.log" \
    --error="$LOG_DIR/slurm-srun-%j.err.log" \
    singularity exec --nv \
    --bind "${PROJECT_ROOT}:${PROJECT_ROOT}" \
    --bind "${OUTPUT_DIR}/..:${OUTPUT_DIR}/..:rw" \
    --bind "${HF_HOME}:${HF_HOME}" \
    --pwd "$PROJECT_ROOT" \
    "$NEMO_IMAGE" \
    python src/utilities/checkpoint_init.py \
        --config $HF_CONFIG \
        --tokenizer $TOKENIZER \
        --output-dir $OUTPUT_DIR \
        --model-class causal-lm \
        --torch-dtype float32 \
        --device cuda \
        --device-map auto \
        --max-shard-size 78GB \
        --overwrite \
    || echo "Conversion failed, check logs"

echo "=========================================="
echo "Job completed at: $(date)"
echo "=========================================="
