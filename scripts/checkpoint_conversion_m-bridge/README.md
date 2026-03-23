# Running checkpoint conversions for M-Bridge models

## Converting a single checkpoint iteration to Hugging Face format:

```bash
sbatch convert_iteration_to_hf.sh \
  /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
  /data/results/hf_exports/nemotron-3-nano/20T-training/22404 \
  3000 \
  nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16
```

## Scheduling regular conversions with cron:

```bash
# Run every 2 hours with cron.
crontab -e
# Add this entry. Absolute paths are recommended for cron.
```bash
0 */2 * * * cd /home/timm.ruland/dev/SoofiTraining/scripts/checkpoint_conversion_m-bridge && /usr/bin/bash ./schedule_hf_conversions.sh \
  /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
  /data/results/hf_exports/nemotron-3-nano/20T-training \
  nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16 \
  >> /data/results/hf_exports/logs/cron/schedule_nemotron_3_nano_20T_conversion.log 2>&1
```
