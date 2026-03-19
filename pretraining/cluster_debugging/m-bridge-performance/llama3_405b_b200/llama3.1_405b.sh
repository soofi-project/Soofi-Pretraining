CONTAINER="/data/enroot/images/nemo-25.11.nemotron_3_nano.sqsh"
MBRIDGE_PATH="/home/timm.ruland/dev/SoofiTraining/performance/Megatron-Bridge"

JOB_NAME="llama3_405b_b200"
RESULTS_DIR="${MBRIDGE_PATH}/results/${JOB_NAME}"

python scripts/performance/setup_experiment.py \
  --account none \
  -i ${CONTAINER} \
  --partition all \
  -m llama \
  -mr llama31_405b \
  --log_dir ${RESULTS_DIR} \
  --num_gpus 128 \
  --gpus_per_node 8 \
  -t "00:15:00" \
  -g b200 \
  -c fp8_cs \
  -hf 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
