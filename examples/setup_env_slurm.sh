#!/bin/bash

# ============================================================================
# Setup Environment on GPU Node
# Installs torch, CUDA-dependent packages, downloads tokenizer & data,
# and preprocesses the dataset.
# ============================================================================

#SBATCH --job-name=setup-data-provenance
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=setup-data-provenance-%j.out
#SBATCH --error=setup-data-provenance-%j.err

set -eux

PROJECT_ROOT="/home/jap86cx/projects/soofillm"
BRIDGE_ROOT="${PROJECT_ROOT}/Megatron-Bridge"
VENV="${BRIDGE_ROOT}/.venv"
PYTHON="${VENV}/bin/python"
UV="/home/jap86cx/.local/bin/uv"

# ============================================================================
# 1. Install torch (excluded by pyproject.toml override — container assumption)
# ============================================================================

echo "=== Step 0: Setting up CUDA toolkit ==="
# Find CUDA toolkit on this node
for cuda_dir in /usr/local/cuda /usr/local/cuda-12.6 /usr/local/cuda-12 /usr/local/cuda-13.1 /usr/local/cuda-13; do
    if [ -x "${cuda_dir}/bin/nvcc" ]; then
        export CUDA_HOME="${cuda_dir}"
        break
    fi
done
if [ -z "${CUDA_HOME:-}" ]; then
    echo "WARNING: No CUDA toolkit found, trying to find nvcc..."
    NVCC_PATH=$(find /usr/local -name nvcc -type f 2>/dev/null | head -1)
    if [ -n "${NVCC_PATH}" ]; then
        export CUDA_HOME=$(dirname $(dirname "${NVCC_PATH}"))
    else
        echo "ERROR: nvcc not found anywhere"
        ls /usr/local/ 2>/dev/null
        exit 1
    fi
fi
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
echo "CUDA_HOME=${CUDA_HOME}"
nvcc --version

echo "=== Step 1: Installing PyTorch with CUDA support ==="
nvidia-smi
# pyproject.toml overrides exclude torch (designed for container use on Leonardo).
# Install pip into the venv first, then use it to install torch (bypasses uv overrides).
${UV} pip install --python "${PYTHON}" pip
${VENV}/bin/pip install torch torchvision triton --index-url https://download.pytorch.org/whl/cu124
${PYTHON} -c "import torch; print(f'torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"

# ============================================================================
# 2. Finish uv sync (builds mamba-ssm, causal-conv1d, transformer-engine)
# ============================================================================

echo "=== Step 2: Finishing uv sync (CUDA-dependent packages) ==="
cd "${BRIDGE_ROOT}"
# Fix Ninja RPATH issue for transformer-engine build
export CMAKE_BUILD_WITH_INSTALL_RPATH=ON
${UV} sync --all-extras --all-groups 2>&1 || {
    echo "WARNING: uv sync had errors, attempting individual installs..."
    ${UV} pip install --python "${PYTHON}" --no-build-isolation mamba-ssm causal-conv1d 2>&1 || echo "WARNING: mamba-ssm/causal-conv1d install failed (non-fatal for this test)"
    # Try TE with cuDNN headers from torch and RPATH fix
    # Install cuDNN dev headers (needed for TE compilation)
    ${VENV}/bin/pip install nvidia-cudnn-cu12 2>&1 || true
    CUDNN_H_DIR=$(find "${VENV}/lib" -name "cudnn.h" -printf "%h\n" 2>/dev/null | head -1)
    if [ -z "${CUDNN_H_DIR}" ]; then
        # Download cudnn header directly from the nvidia-cudnn-frontend package include
        CUDNN_PKG_DIR=$(${PYTHON} -c "import nvidia.cudnn; import os; print(os.path.dirname(nvidia.cudnn.__file__))" 2>/dev/null || echo "")
        if [ -n "${CUDNN_PKG_DIR}" ]; then
            CUDNN_H_DIR=$(find "${CUDNN_PKG_DIR}" -name "cudnn.h" -printf "%h\n" 2>/dev/null | head -1)
        fi
    fi
    if [ -n "${CUDNN_H_DIR}" ]; then
        echo "Found cudnn.h at: ${CUDNN_H_DIR}"
        export CPLUS_INCLUDE_PATH="${CUDNN_H_DIR}:${CPLUS_INCLUDE_PATH:-}"
        export C_INCLUDE_PATH="${CUDNN_H_DIR}:${C_INCLUDE_PATH:-}"
    else
        echo "WARNING: Could not find cudnn.h, TE build will likely fail"
    fi
    ${VENV}/bin/pip install --no-build-isolation "transformer-engine[pytorch]" 2>&1 || echo "WARNING: transformer-engine[pytorch] install failed"
}

# Verify key imports
${PYTHON} -c "
import torch; print(f'torch {torch.__version__}')
import megatron.core; print('megatron-core OK')
import megatron.bridge; print('megatron-bridge OK')
import transformers; print(f'transformers {transformers.__version__}')
"

# ============================================================================
# 3. Download tokenizer (needs internet)
# ============================================================================

echo "=== Step 3: Downloading Qwen3-1.7B tokenizer ==="
TOKENIZER_DIR="${PROJECT_ROOT}/tokenizer/Qwen_Qwen3-1.7B"
if [ -d "${TOKENIZER_DIR}" ] && [ -f "${TOKENIZER_DIR}/tokenizer_config.json" ]; then
    echo "Tokenizer already exists, skipping download"
else
    mkdir -p "${PROJECT_ROOT}/tokenizer"
    ${PYTHON} -c "
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-1.7B')
tok.save_pretrained('${TOKENIZER_DIR}')
print('Tokenizer saved to ${TOKENIZER_DIR}')
"
fi

# ============================================================================
# 4. Download FineWeb-edu sample (needs internet)
# ============================================================================

echo "=== Step 4: Downloading FineWeb-edu sample ==="
DATA_JSONL="${PROJECT_ROOT}/data/fineweb_sample.jsonl"
if [ -f "${DATA_JSONL}" ]; then
    echo "FineWeb sample already exists, skipping download"
else
    ${PYTHON} "${PROJECT_ROOT}/SoofiTraining/scripts/download_fineweb_sample.py" \
        --num-docs 5000 \
        --output "${DATA_JSONL}"
fi

# ============================================================================
# 5. Preprocess to Megatron binary format
# ============================================================================

echo "=== Step 5: Preprocessing dataset ==="
DATA_BIN="${PROJECT_ROOT}/data/fineweb_sample_text_document.bin"
if [ -f "${DATA_BIN}" ]; then
    echo "Preprocessed data already exists, skipping"
else
    ${PYTHON} "${BRIDGE_ROOT}/3rdparty/Megatron-LM/tools/preprocess_data.py" \
        --input "${DATA_JSONL}" \
        --output-prefix "${PROJECT_ROOT}/data/fineweb_sample" \
        --tokenizer-type HuggingFaceTokenizer \
        --tokenizer-model "${TOKENIZER_DIR}" \
        --append-eod \
        --workers 8
fi

ls -la "${PROJECT_ROOT}/data/"

echo "=========================================="
echo "Setup complete at: $(date)"
echo "=========================================="
