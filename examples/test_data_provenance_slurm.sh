#!/bin/bash

# ============================================================================
# Test Data Provenance: Per-Sample Loss + Datapoint Tracing
# Target: Julia2 standard partition, 1 node, 2x L40 GPUs, 1 hour
# ============================================================================

#SBATCH --job-name=test-data-provenance
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=/home/jap86cx/data/test-data-provenance-%j.out
#SBATCH --error=/home/jap86cx/data/test-data-provenance-%j.err

set -eux

# ============================================================================
# PATHS
# ============================================================================

PROJECT_ROOT="/home/jap86cx/projects/soofillm"
BRIDGE_ROOT="${PROJECT_ROOT}/Megatron-Bridge"
VENV="${BRIDGE_ROOT}/.venv"
PYTHON="${VENV}/bin/python"
RECIPE="${PROJECT_ROOT}/SoofiTraining/examples/test_data_provenance_recipe.py"
EXPERIMENT_DIR="/home/jap86cx/data/experiments/test_data_provenance_${SLURM_JOB_ID}"
TOKENIZER_DIR="${PROJECT_ROOT}/tokenizer/Qwen_Qwen3-1.7B"

mkdir -p "${EXPERIMENT_DIR}"
cp "${RECIPE}" "${EXPERIMENT_DIR}/"

# ============================================================================
# ENVIRONMENT
# ============================================================================

source "${VENV}/bin/activate"

# CUDA toolkit (for any JIT compilation)
for cuda_dir in /usr/local/cuda /usr/local/cuda-12.6 /usr/local/cuda-12; do
    if [ -x "${cuda_dir}/bin/nvcc" ]; then
        export CUDA_HOME="${cuda_dir}"
        export PATH="${CUDA_HOME}/bin:${PATH}"
        break
    fi
done

# TE fused attention crashes with "Multiple libcudart libraries found" (torch cu124 vs system CUDA 13.1)
# Use FlashAttention backend instead (memory-efficient, doesn't trigger the multi-cudart check)
export NVTE_FUSED_ATTN=0
export NVTE_FLASH_ATTN=1

export CUDA_DEVICE_MAX_CONNECTIONS=1
# Internet works on Julia2 compute nodes — allow HF config download
# (AutoBridge.from_hf_pretrained needs model config.json from HF Hub)
# export HF_DATASETS_OFFLINE=1
# export HF_HUB_OFFLINE=1
# export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled
export EXPERIMENT_DIR="${EXPERIMENT_DIR}"

# ============================================================================
# FIX: Rebuild causal_conv1d with correct torch ABI (if needed)
# ============================================================================

# Fix causal_conv1d: replace the ABI-incompatible .so with a Python stub.
# Qwen3 (non-Next) doesn't use causal_conv1d — it's only imported because
# megatron.bridge.__init__ loads all model bridges including Qwen3Next.
# We can't rebuild from source: compute nodes have CUDA 13.1 but torch needs CUDA 12.x.
echo "=== Stubbing causal_conv1d_cuda ==="
SITE="${VENV}/lib/python3.12/site-packages"
rm -f "${SITE}/causal_conv1d_cuda.cpython-312-x86_64-linux-gnu.so"
cat > "${SITE}/causal_conv1d_cuda.py" << 'STUB'
"""Stub for causal_conv1d_cuda — real CUDA ops not available (ABI mismatch).
Only needed so that `from causal_conv1d import ...` doesn't crash at import time.
Actual calls will raise RuntimeError.
"""
def causal_conv1d_fwd(*a, **kw):
    raise RuntimeError("causal_conv1d_cuda stub: CUDA ops not available")
def causal_conv1d_bwd(*a, **kw):
    raise RuntimeError("causal_conv1d_cuda stub: CUDA ops not available")
def causal_conv1d_update(*a, **kw):
    raise RuntimeError("causal_conv1d_cuda stub: CUDA ops not available")
STUB
echo "causal_conv1d_cuda stubbed."

# ============================================================================
# PREPROCESSING (if not already done)
# ============================================================================

DATA_BIN="${PROJECT_ROOT}/data/fineweb_sample_text_document.bin"
if [ ! -f "${DATA_BIN}" ]; then
    echo "=== Preprocessing dataset ==="
    ${PYTHON} "${BRIDGE_ROOT}/3rdparty/Megatron-LM/tools/preprocess_data.py" \
        --input "${PROJECT_ROOT}/data/fineweb_sample.jsonl" \
        --output-prefix "${PROJECT_ROOT}/data/fineweb_sample" \
        --tokenizer-type HuggingFaceTokenizer \
        --tokenizer-model "${TOKENIZER_DIR}" \
        --append-eod \
        --workers 8
    echo "Preprocessing done."
else
    echo "Preprocessed data already exists, skipping."
fi

# ============================================================================
# TRAINING
# ============================================================================

echo "=========================================="
echo "Starting Data Provenance Test"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Experiment Dir: ${EXPERIMENT_DIR}"
echo "=========================================="

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$(( 15000 + SLURM_JOB_ID % 20000 ))

torchrun \
    --nproc_per_node=2 \
    --nnodes=1 \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    "${RECIPE}"

echo "=========================================="
echo "Training complete. Verifying outputs..."
echo "=========================================="

# ============================================================================
# POST-TRAINING VERIFICATION
# ============================================================================

echo "--- Per-sample loss files ---"
ls -la "${EXPERIMENT_DIR}"/per_sample_loss/ 2>/dev/null || echo "WARNING: per_sample_loss dir not found"

echo "--- Checkpoint dirs ---"
ls -la "${EXPERIMENT_DIR}"/checkpoints/ 2>/dev/null || echo "WARNING: checkpoints dir not found"

echo "--- .npy index files ---"
ls -la "${PROJECT_ROOT}"/data/*_doc_idx.npy 2>/dev/null || echo "WARNING: .npy index files not found"

echo "--- Verifying step numbering starts at 0 ---"
FIRST_STEP=$(head -1 "${EXPERIMENT_DIR}/per_sample_loss/per_sample_loss_dp0.jsonl" | ${PYTHON} -c "import json,sys; print(json.loads(sys.stdin.read())['step'])")
if [ "$FIRST_STEP" = "0" ]; then
    echo "PASS: First step is 0 (off-by-one fix verified)"
else
    echo "FAIL: First step is $FIRST_STEP (expected 0)"
fi

echo "--- Running trace_datapoints.py for step 0 ---"
${PYTHON} "${PROJECT_ROOT}/SoofiTraining/scripts/trace_datapoints.py" \
    --index-prefix "${PROJECT_ROOT}/data/fineweb_sample" \
    --step 0 --gbs 4 --mbs 1 --dp-size 2 --compact \
    2>&1 || echo "WARNING: trace_datapoints.py failed"

echo "--- Running verify_data_provenance.py ---"
${PYTHON} "${PROJECT_ROOT}/SoofiTraining/scripts/verify_data_provenance.py" \
    --experiment-dir "${EXPERIMENT_DIR}" \
    --index-prefix "${PROJECT_ROOT}/data/fineweb_sample" \
    --gbs 4 --mbs 1 --dp-size 2 \
    2>&1 || echo "WARNING: verify_data_provenance.py failed"

echo "=========================================="
echo "Job completed at: $(date)"
echo "=========================================="
