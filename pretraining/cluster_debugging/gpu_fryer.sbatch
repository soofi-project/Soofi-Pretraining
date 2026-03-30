#!/bin/bash

#SBATCH --job-name=gpu-test-64-nodes
#SBATCH --partition=all
#SBATCH --qos=small
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=216
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out.log
#SBATCH --error=%x-%j.err.log
#SBATCH --nodelist=dgx-3nb-02-[04,14,24,34],dgx-3nb-03-[04,14,24,34],dgx-3nb-04-[04,14,24,34],dgx-3nb-05-[04,14,24],dgx-3nb-06-[04,14,24,34],dgx-3nb-07-[04,14,24,34],dgx-3nb-08-[04,14,24,34],dgx-3nb-09-[04,14,24,34],dgx-3nb-14-[04,14,24,34],dgx-3nb-15-[04,14,24,34],dgx-3nb-16-[04,14,24,34],dgx-3nb-17-[04,14,24,34],dgx-3nb-18-[04,14,24,34],dgx-3nb-19-[04,14,24,34],dgx-3nb-20-[04,14,24,34],dgx-3nb-21-[04,14,24,34],dgx-3nd-17-04
#SBATCH --exclusive

set -euo pipefail

sinfo
env | grep SLURM

######################################################
# begin environment variables
######################################################

export MELLANOX_VISIBLE_DEVICES="all"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export SLURM_CPU_BIND="none"

######################################################
# end environment variables
######################################################

DURATION_SECS="${DURATION_SECS:-600}"
TFLOPS_TOLERANCE="${TFLOPS_TOLERANCE:-10}"
NVML_LIB_PATH="${NVML_LIB_PATH:-/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1}"
GPU_FRYER_EXTRA_ARGS="${GPU_FRYER_EXTRA_ARGS:-}"

if [[ "${TOLERATE_SOFTWARE_THROTTLING:-0}" == "1" ]]; then
  GPU_FRYER_EXTRA_ARGS="--tolerate-software-throttling ${GPU_FRYER_EXTRA_ARGS}"
fi

echo "Job started at $(date)"
echo "Running on nodes: $SLURM_NODELIST"
echo "GPU fryer duration: ${DURATION_SECS}s"
echo "TFLOPS tolerance: ${TFLOPS_TOLERANCE}%"

srun \
    --label \
    --container-image=/data/enroot/images/huggingface-gpu-fryer-1.1.0.sqsh \
    bash -lc '
      set -euo pipefail
      export PATH="/usr/local/cuda/bin:/usr/local/bin:${PATH}"
      export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

      echo "[$(hostname)] Visible GPUs"
      nvidia-smi -L
      echo "[$(hostname)] gpu-fryer version: $(gpu-fryer --version)"

      gpu-fryer \
        --nvml-lib-path "${NVML_LIB_PATH}" \
        --tflops-tolerance "${TFLOPS_TOLERANCE}" \
        ${GPU_FRYER_EXTRA_ARGS} \
        "${DURATION_SECS}"
    '

echo "Job finished at $(date)"
