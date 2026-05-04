#!/usr/bin/env bash
# Usage: nemotron_super_3_perf_26_04_profile.sh [NUM_NODES]
# NUM_NODES defaults to 8 (64 GPUs at 8 GPUs/node) if omitted.

GPUS_PER_NODE=8
NUM_NODES="${1:-8}"
NUM_GPUS=$((NUM_NODES * GPUS_PER_NODE))

export CONTAINER="/data/enroot/images/nemo-26.04.sqsh"
export MBRIDGE_PATH="/home/david.fitzek/repos/dev/Megatron-Bridge"
export NEMORUN_HOME="/home/david.fitzek/repos/dev/Megatron-Bridge/results/nemotron_3_nano_26_04/ep_64"
export ENV_VARS_FILE="${MBRIDGE_PATH}/env_vars.sh"

JOB_NAME="nemotron_3_nano_benchmark_26.04.00_${NUM_NODES}n"
RESULTS_DIR="${NEMORUN_HOME}/${JOB_NAME}"

source "${ENV_VARS_FILE}"
ENV_ARGS=()
while IFS= read -r ENV_NAME; do
  ENV_ARGS+=(-E "${ENV_NAME}=${!ENV_NAME}")
done < <(sed -nE 's/^[[:space:]]*export[[:space:]]+([A-Za-z_][A-Za-z0-9_]*)=.*/\1/p' "${ENV_VARS_FILE}")

source /home/david.fitzek/repos/dev/Megatron-Bridge/.venv/bin/activate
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
  -t "00:15:00" \
  -g b200 \
  -hf $HF_TOKEN \
  -wdk $WANDB_API_KEY \
  -wdp nemotron_3_nano_benchmark_profile_${NUM_NODES}n \
  -wdj nemotron_3_nano_benchmark_26.04.00_profile_${NUM_NODES}n \
  --moe_flex_dispatcher_backend hybridep \
  "${ENV_ARGS[@]}" \
  -ep 64 \
  -ng 64 \
  # -E NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128 \
  # -c nvfp4 \
  # --enable_nsys \
  # --profiling_start_step 10 \
  # --profiling_stop_step 11 \
