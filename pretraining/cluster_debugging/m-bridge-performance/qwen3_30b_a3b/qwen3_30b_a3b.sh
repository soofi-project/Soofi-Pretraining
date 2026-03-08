CONTAINER="/data/enroot/images/nemo-26.02.sqsh"
MBRIDGE_PATH="/home/timm.ruland/dev/SoofiTraining/performance/Megatron-Bridge"

JOB_NAME="qwen3_30b_a3b"
RESULTS_DIR="${MBRIDGE_PATH}/results/${JOB_NAME}"

python scripts/performance/setup_experiment.py \
  --account none \
  -i ${CONTAINER} \
  --partition all \
  -m qwen \
  -mr qwen3_30b_a3b \
  --log_dir ${RESULTS_DIR} \
  --num_gpus 64 \
  --gpus_per_node 8 \
  --global_batch_size 4096 \
  -t "00:25:00" \
  -g b200 \
  -c bf16 \
  -hf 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
