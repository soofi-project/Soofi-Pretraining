#!/usr/bin/bash

#!/usr/bin/env bash
set -euo pipefail

# NOTE: DO NOT change the single quotes to double quotes.
bash -c 'numactl --cpunodebind=$((SLURM_LOCALID/4)) --membind=$((SLURM_LOCALID/4)) python /home/timm.ruland/dev/SoofiTraining/performance/Megatron-Bridge/scripts/performance/run_script.py --account none -i /data/enroot/images/nemo-25.11.nemotron_3_nano.sqsh --partition all -m llama -mr llama31_405b --log_dir /home/timm.ruland/dev/SoofiTraining/performance/Megatron-Bridge/results/llama3_405b_b200 --num_gpus 128 --gpus_per_node 8 -t 00:15:00 -g b200 -c fp8_cs -hf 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 train.manual_gc=true train.manual_gc_interval=100'