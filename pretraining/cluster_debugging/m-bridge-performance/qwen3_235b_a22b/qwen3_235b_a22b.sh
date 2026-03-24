CONTAINER="/data/enroot/images/nemo-26.02.sqsh"
MBRIDGE_PATH="/home/timm.ruland/dev/SoofiTraining/performance/Megatron-Bridge"

JOB_NAME="qwen3_235b_a22b"
RESULTS_DIR="${MBRIDGE_PATH}/results/${JOB_NAME}"

python scripts/performance/setup_experiment.py \
  --account none \
  -i ${CONTAINER} \
  --partition all \
  -m qwen \
  -mr qwen3_235b_a22b \
  --log_dir ${RESULTS_DIR} \
  --num_gpus 64 \
  --gpus_per_node 8 \
  -t "00:15:00" \
  -g b200 \
  -c fp8_mx \
  -hf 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
