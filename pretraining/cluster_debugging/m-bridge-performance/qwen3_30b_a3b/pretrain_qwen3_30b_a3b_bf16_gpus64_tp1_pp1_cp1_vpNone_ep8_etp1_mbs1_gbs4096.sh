#!/usr/bin/bash

#!/usr/bin/env bash
set -euo pipefail

# NOTE: DO NOT change the single quotes to double quotes.
bash -c 'numactl --cpunodebind=$((SLURM_LOCALID/4)) --membind=$((SLURM_LOCALID/4)) python /home/timm.ruland/dev/SoofiTraining/performance/Megatron-Bridge/scripts/performance/run_script.py --account none -i /data/enroot/images/nemo-26.02.sqsh --partition all -m qwen -mr qwen3_30b_a3b --log_dir /home/timm.ruland/dev/SoofiTraining/performance/Megatron-Bridge/results/qwen3_30b_a3b --num_gpus 64 --gpus_per_node 8 --global_batch_size 4096 -t 00:25:00 -g b200 -c bf16 -hf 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 train.manual_gc=true train.manual_gc_interval=100'