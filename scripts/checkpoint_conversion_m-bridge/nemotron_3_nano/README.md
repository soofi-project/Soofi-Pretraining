# Running checkpoint conversions for M-Bridge models

`schedule_hf_conversions.sh` accepts an optional `iteration_divisor` argument
or `ITERATION_DIVISOR` environment variable so only iterations divisible by the
selected value are scheduled.

For merged checkpoints that live directly under a merges directory, use
`schedule_merged_hf_conversions.sh`. It submits each merge directory at most
once by default and writes per-checkpoint scheduling markers under
the output root.

## Converting a single checkpoint iteration to Hugging Face format:

```bash
sbatch convert_iteration_to_hf.sh \
  /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-4/checkpoints \
  /data/results/hf_exports/nemotron-3-nano/20T-training_4 \
  794728 \
  nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16

sbatch convert_iteration_to_hf.sh \
  /data/results/nemotron-3-nano_annealing_on_5T/the-big-run-4/checkpoints \
  /data/results/hf_exports/nemotron-3-nano/5T-annealing \
  993410 \
  nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16

sbatch convert_iteration_to_hf.sh \
  /data/results/nemotron-3-nano_annealing_on_5T/final/checkpoints \
  /data/results/hf_exports/nemotron-3-nano/5T-annealing \
  1067920 \
  nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16
```

## Scheduling regular conversions with cron:

```bash
# Run every 2 hours with cron.
crontab -e

# Optional for minimal environments such as cron.
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_nano/schedule_hf_conversions.sh" \
  /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
  /data/results/hf_exports/nemotron-3-nano/20T-training \
  nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16

# Only convert iterations divisible by 4000.
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_nano/schedule_hf_conversions.sh" \
  /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
  /data/results/hf_exports/nemotron-3-nano/20T-training \
  nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16 \
  4000

# If `HF_MODEL_ID` is already exported, argument 3 can be the divisor.
HF_MODEL_ID=nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16 \
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_nano/schedule_hf_conversions.sh" \
  /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
  /data/results/hf_exports/nemotron-3-nano/20T-training \
  4000

# Add this entry. Absolute paths are recommended for cron.
0 */2 * * * /usr/bin/bash -c 'source "$HOME/.bashrc" && SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_nano/schedule_hf_conversions.sh" /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints /data/results/hf_exports/nemotron-3-nano/20T-training nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16' >> /data/results/hf_exports/logs/cron/schedule_nemotron_3_nano_20T_conversion.log 2>&1

# Example cron entry with divisor filtering.
0 */2 * * * /usr/bin/bash -c 'source "$HOME/.bashrc" && SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_nano/schedule_hf_conversions.sh" /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints /data/results/hf_exports/nemotron-3-nano/20T-training nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16 4000' >> /data/results/hf_exports/logs/cron/schedule_nemotron_3_nano_20T_conversion.log 2>&1
```

## Scheduling merged checkpoint conversions manually:

```bash
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_nano/schedule_merged_hf_conversions.sh" \
  /data/results/nemotron-3-nano_annealing_on_5T/merges \
  /data/results/hf_exports/nemotron-3-nano/merges \
  nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16

# Preview submissions without scheduling them.
DRY_RUN=true \
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_nano/schedule_merged_hf_conversions.sh" \
  /data/results/nemotron-3-nano_annealing_on_5T/merges \
  /data/results/hf_exports/nemotron-3-nano/merges \
  nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16
```

Notes:

- The merge scheduler skips checkpoints that already have `${output_root}/<checkpoint_name>/.conversion_finished`.
- It also skips checkpoints that already have a submission marker under `${output_root}/.scheduled`.
- `START_FROM_LATEST=true` initializes those markers for all currently visible merge checkpoints without submitting them.

## `systemd --user` alternative

If `systemctl --user status` works on your system, the repository also includes
a user service and timer that avoid cron's minimal environment issues.

Install the units:

```bash
mkdir -p ~/.config/systemd/user
cp "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_nano/checkpoint-conversion-m-bridge.service" ~/.config/systemd/user/
cp "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_nano/checkpoint-conversion-m-bridge.timer" ~/.config/systemd/user/
systemctl --user daemon-reload
```

Enable and start the timer:

```bash
systemctl --user enable --now checkpoint-conversion-m-bridge.timer
systemctl --user list-timers checkpoint-conversion-m-bridge.timer
```

Run without waiting for the first timer trigger:

```bash
systemctl --user start checkpoint-conversion-m-bridge.service
```

Example: only convert iterations divisible by `4000` via a user override:

```bash
mkdir -p ~/.config/systemd/user/checkpoint-conversion-m-bridge.service.d
cat > ~/.config/systemd/user/checkpoint-conversion-m-bridge.service.d/override.conf <<'EOF'
[Service]
Environment=ITERATION_DIVISOR=4000
EOF
systemctl --user daemon-reload
systemctl --user restart checkpoint-conversion-m-bridge.timer
```

Inspect runs and logs:

```bash
systemctl --user status checkpoint-conversion-m-bridge.service
systemctl --user status checkpoint-conversion-m-bridge.timer
journalctl --user -u checkpoint-conversion-m-bridge.service -f
```

Notes:

- The service calls `run_schedule_hf_conversions_with_systemd.sh`, which sources `~/.bashrc` and defaults `SBATCH_BIN` to `/cm/local/apps/slurm/current/bin/sbatch`.
- The wrapper also sets `SLURM_CONF` and `SLURMDBD_CONF` from common cluster paths when those variables are missing under `systemd --user`.
- The batch script `convert_iteration_to_hf.sh` now performs the same Slurm bootstrap for `srun`, so the submitted job does not depend on the compute node's default `PATH`. Override with `SRUN_BIN=/path/to/srun` if needed.
- The shipped unit assumes the repo is at `$HOME/dev/SoofiTraining` and uses the current M-Bridge conversion paths shown above. Edit `ExecStart=` in `checkpoint-conversion-m-bridge.service` if your paths differ.
- To add divisor filtering under `systemd --user`, set `Environment=ITERATION_DIVISOR=...` in a user override or directly in the service file.
- If your cluster uses a different Slurm config location, export `SLURM_CONF` explicitly before enabling the timer.
- With a divisor such as `4000`, the scheduler only submits conversions for `iter_4000`, `iter_8000`, `iter_12000`, and so on.

Disable or uninstall the user units:

```bash
systemctl --user disable --now checkpoint-conversion-m-bridge.timer
rm -f ~/.config/systemd/user/checkpoint-conversion-m-bridge.timer
rm -f ~/.config/systemd/user/checkpoint-conversion-m-bridge.service
systemctl --user daemon-reload
systemctl --user reset-failed
```
