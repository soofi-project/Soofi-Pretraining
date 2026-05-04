#!/usr/bin/env bash

GPUS_PER_NODE=8
NUM_NODES="${1:-8}"
NUM_GPUS=$((NUM_NODES * GPUS_PER_NODE))

export CONTAINER="/data/enroot/images/nemo-26.02.nemotron_3_super.sqsh"
export MBRIDGE_PATH="/home/david.fitzek/repos/dev/Megatron-Bridge_superv3"
export NEMORUN_HOME="/home/david.fitzek/repos/dev/Megatron-Bridge_superv3/results/nemotron_3_nano_26_02/default"
export ENV_VARS_FILE="${MBRIDGE_PATH}/env_vars.sh"

JOB_NAME="nemotron_3_nano_benchmark_26.02.00_${NUM_NODES}n"
RESULTS_DIR="${NEMORUN_HOME}/${JOB_NAME}"

source /home/david.fitzek/repos/dev/Megatron-Bridge_superv3/.venv/bin/activate

cd $MBRIDGE_PATH
python3 scripts/performance/setup_experiment.py \
  --account all \
  -i ${CONTAINER} \
  --partition all \
  -m nemotronh \
  -mr nemotron_3_nano \
  --log_dir ${RESULTS_DIR} \
  --num_gpus "${NUM_GPUS}" \
  --gpus_per_node "${GPUS_PER_NODE}" \
  --additional_slurm_params "gpus-per-node=${GPUS_PER_NODE}" \
  --global_batch_size $((NUM_NODES * 64)) \
  --moe_flex_dispatcher_backend hybridep \
  -t "00:15:00" \
  -g b200 \
  -hf $HF_TOKEN \
  -wdk $WANDB_API_KEY \
  -wdp nemotron_3_nano_benchmark_profile_${NUM_NODES}n \
  -wdj nemotron_3_nano_benchmark_26.02.00_profile_${NUM_NODES}n \
  # -E NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128 \
  # -c nvfp4 \
  # --enable_nsys \
  # --profiling_start_step 10 \
  # --profiling_stop_step 11 \
