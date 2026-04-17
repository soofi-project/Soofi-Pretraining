# Running checkpoint conversions for Llama 3 8B M-Bridge checkpoints

This workflow mirrors the existing scheduled conversion services, but it uses
`AutoBridge.export_ckpt()` via the shared `scripts/checkpoint_conversion_m-bridge/convert_to_hf.py` helper.
Unlike the Nemotron 3 Nano export, the Llama 3 8B conversion does not need a
multi-rank Megatron Bridge load/save path and should fit on a single GPU.

`schedule_hf_conversions.sh` accepts an optional `iteration_divisor` argument
or `ITERATION_DIVISOR` environment variable so only iterations divisible by the
selected value are scheduled.

## Converting a single checkpoint iteration to Hugging Face format

```bash
sbatch convert_iteration_to_hf.sh \
  /data/results/llama3_8b_on_20T_tokens/llama3_8b-3T-train-experiments/checkpoints \
  /data/results/hf_exports/llama3_8b/20T-training \
  32000 \
  meta-llama/Llama-3.1-8B
```

This writes the export to:

```text
/data/results/hf_exports/llama3_8b/20T-training/iter_0001000
```

## Scheduling regular conversions with cron

```bash
# Run every 2 hours with cron.
crontab -e

# Schedule every newly finished iteration.
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/llama/schedule_hf_conversions.sh" \
  /data/results/llama3_8b_on_20T_tokens/llama3_8b-3T-train-experiments/checkpoints \
  /data/results/hf_exports/llama3_8b/20T-training \
  meta-llama/Llama-3.1-8B

# Only convert iterations divisible by 4000.
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/llama/schedule_hf_conversions.sh" \
  /data/results/llama3_8b_on_20T_tokens/llama3_8b-3T-train-experiments/checkpoints \
  /data/results/hf_exports/llama3_8b/20T-training \
  meta-llama/Llama-3.1-8B \
  4000

# If `HF_MODEL_ID` is already exported, argument 3 can be the divisor.
HF_MODEL_ID=meta-llama/Llama-3.1-8B \
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/llama/schedule_hf_conversions.sh" \
  /data/results/llama3_8b_on_20T_tokens/llama3_8b-3T-train-experiments/checkpoints \
  /data/results/hf_exports/llama3_8b/20T-training \
  4000

# Example cron entry with absolute paths.
0 */2 * * * /usr/bin/bash -c 'source "$HOME/.bashrc" && SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/llama/schedule_hf_conversions.sh" /data/results/llama3_8b_on_20T_tokens/llama3_8b-3T-train-experiments/checkpoints /data/results/hf_exports/llama3_8b/20T-training meta-llama/Llama-3.1-8B' >> /data/results/hf_exports/logs/cron/schedule_llama3_8b_conversion.log 2>&1
```

## `systemd --user` alternative

If `systemctl --user status` works on your system, the repository also includes
a user service and timer that avoid cron's minimal environment issues.

Install the units:

```bash
mkdir -p ~/.config/systemd/user
cp "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/llama/checkpoint-conversion-llama-m-bridge.service" ~/.config/systemd/user/
cp "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/llama/checkpoint-conversion-llama-m-bridge.timer" ~/.config/systemd/user/
systemctl --user daemon-reload
```

Enable and start the timer:

```bash
systemctl --user enable --now checkpoint-conversion-llama-m-bridge.timer
systemctl --user list-timers checkpoint-conversion-llama-m-bridge.timer
```

Example: only convert iterations divisible by `4000` via a user override:

```bash
mkdir -p ~/.config/systemd/user/checkpoint-conversion-llama-m-bridge.service.d
cat > ~/.config/systemd/user/checkpoint-conversion-llama-m-bridge.service.d/override.conf <<'EOF'
[Service]
Environment=ITERATION_DIVISOR=4000
EOF
systemctl --user daemon-reload
systemctl --user restart checkpoint-conversion-llama-m-bridge.timer
```

Inspect runs and logs:

```bash
systemctl --user status checkpoint-conversion-llama-m-bridge.service
systemctl --user status checkpoint-conversion-llama-m-bridge.timer
journalctl --user -u checkpoint-conversion-llama-m-bridge.service -f
```

Notes:

- The service calls `run_schedule_hf_conversions_with_systemd.sh`, which sources `~/.bashrc` and defaults `SBATCH_BIN` to `/cm/local/apps/slurm/current/bin/sbatch`.
- The wrapper also sets `SLURM_CONF` and `SLURMDBD_CONF` from common cluster paths when those variables are missing under `systemd --user`.
- The batch script `convert_iteration_to_hf.sh` performs the same Slurm bootstrap for `srun`, so the submitted job does not depend on the compute node's default `PATH`. Override with `SRUN_BIN=/path/to/srun` if needed.
- The conversion mounts the shared `scripts/checkpoint_conversion_m-bridge` directory and runs the official `convert_to_hf.py` helper inside the NeMo container.
- The shipped unit assumes the repo is at `$HOME/dev/SoofiTraining` and uses the current llama 3 8B checkpoint path shown above. Edit `ExecStart=` in `checkpoint-conversion-llama-m-bridge.service` if your paths differ.
- If your cluster uses a different Slurm config location, export `SLURM_CONF` explicitly before enabling the timer.
- The default HF export layout is `<output_root>/iter_<iteration>` for easier alignment with the Megatron checkpoint directories.

Disable or uninstall the user units:

```bash
systemctl --user disable --now checkpoint-conversion-llama-m-bridge.timer
rm -f ~/.config/systemd/user/checkpoint-conversion-llama-m-bridge.timer
rm -f ~/.config/systemd/user/checkpoint-conversion-llama-m-bridge.service
systemctl --user daemon-reload
systemctl --user reset-failed
```
