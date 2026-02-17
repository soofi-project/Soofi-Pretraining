#!/bin/bash

# ============================================================================
# Test Per-Sample Loss with TP=2 (Bug 1 regression test)
# Target: Julia2 standard partition, 1 node, 2x L40 GPUs, 1 hour
# Validates: only TP rank 0 writes losses (no duplicates in the JSONL)
# ============================================================================

#SBATCH --job-name=test-psl-tp2
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/home/jap86cx/data/test-psl-tp2-%j.out
#SBATCH --error=/home/jap86cx/data/test-psl-tp2-%j.err

set -eux

# ============================================================================
# PATHS
# ============================================================================

PROJECT_ROOT="/home/jap86cx/projects/soofillm"
BRIDGE_ROOT="${PROJECT_ROOT}/Megatron-Bridge"
VENV="${BRIDGE_ROOT}/.venv"
PYTHON="${VENV}/bin/python"
RECIPE="${PROJECT_ROOT}/SoofiTraining/examples/test_data_provenance_tp2_recipe.py"
EXPERIMENT_DIR="/home/jap86cx/data/experiments/test_psl_tp2_${SLURM_JOB_ID}"
TOKENIZER_DIR="${PROJECT_ROOT}/tokenizer/Qwen_Qwen3-1.7B"

mkdir -p "${EXPERIMENT_DIR}"
cp "${RECIPE}" "${EXPERIMENT_DIR}/"

# ============================================================================
# ENVIRONMENT
# ============================================================================

source "${VENV}/bin/activate"

for cuda_dir in /usr/local/cuda /usr/local/cuda-12.6 /usr/local/cuda-12; do
    if [ -x "${cuda_dir}/bin/nvcc" ]; then
        export CUDA_HOME="${cuda_dir}"
        export PATH="${CUDA_HOME}/bin:${PATH}"
        break
    fi
done

export NVTE_FUSED_ATTN=0
export NVTE_FLASH_ATTN=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export WANDB_MODE=disabled
export EXPERIMENT_DIR="${EXPERIMENT_DIR}"

# ============================================================================
# FIX: causal_conv1d stub (same as baseline test)
# ============================================================================

SITE="${VENV}/lib/python3.12/site-packages"
rm -f "${SITE}/causal_conv1d_cuda.cpython-312-x86_64-linux-gnu.so"
cat > "${SITE}/causal_conv1d_cuda.py" << 'STUB'
"""Stub for causal_conv1d_cuda — real CUDA ops not available (ABI mismatch)."""
def causal_conv1d_fwd(*a, **kw):
    raise RuntimeError("causal_conv1d_cuda stub: CUDA ops not available")
def causal_conv1d_bwd(*a, **kw):
    raise RuntimeError("causal_conv1d_cuda stub: CUDA ops not available")
def causal_conv1d_update(*a, **kw):
    raise RuntimeError("causal_conv1d_cuda stub: CUDA ops not available")
STUB

# ============================================================================
# PREPROCESSING (reuse existing preprocessed data)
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
else
    echo "Preprocessed data already exists, skipping."
fi

# ============================================================================
# TRAINING
# ============================================================================

echo "=========================================="
echo "Starting TP=2 Per-Sample Loss Test"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Experiment Dir: ${EXPERIMENT_DIR}"
echo "Config: TP=2, PP=1, DP=1, GBS=4, MBS=1"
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

echo "--- Verifying step numbering starts at 0 ---"
FIRST_STEP=$(head -1 "${EXPERIMENT_DIR}/per_sample_loss/per_sample_loss_dp0.jsonl" | ${PYTHON} -c "import json,sys; print(json.loads(sys.stdin.read())['step'])")
if [ "$FIRST_STEP" = "0" ]; then
    echo "PASS: First step is 0 (off-by-one fix verified)"
else
    echo "FAIL: First step is $FIRST_STEP (expected 0)"
fi

echo "--- Verifying no duplicate entries (TP=2 bug fix) ---"
# With TP=2 and DP=1, there should be exactly one file (dp0) with exactly 20 lines.
# Before the fix, TP rank 1 would also write, producing 40 entries (duplicates).
LINE_COUNT=$(wc -l < "${EXPERIMENT_DIR}/per_sample_loss/per_sample_loss_dp0.jsonl")
if [ "$LINE_COUNT" = "20" ]; then
    echo "PASS: dp0 has $LINE_COUNT lines (no TP duplicate writes)"
else
    echo "FAIL: dp0 has $LINE_COUNT lines (expected 20 — possible TP duplicate bug)"
fi

# With TP=2 DP=1: each step should have GBS/MBS = 4 samples per DP rank
echo "--- Verifying sample count per step ---"
${PYTHON} -c "
import json
with open('${EXPERIMENT_DIR}/per_sample_loss/per_sample_loss_dp0.jsonl') as f:
    for line in f:
        r = json.loads(line)
        n = len(r['losses'])
        if n != 4:
            print(f'FAIL: step {r[\"step\"]} has {n} losses (expected 4)')
            break
    else:
        print('PASS: All steps have 4 losses per DP rank')
"

echo "=========================================="
echo "Job completed at: $(date)"
echo "=========================================="
