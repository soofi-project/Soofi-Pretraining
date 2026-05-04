# Running checkpoint conversions for Nemotron 3 Super with M-Bridge

`schedule_hf_conversions.sh` accepts an optional `iteration_divisor` argument
or `ITERATION_DIVISOR` environment variable so only iterations divisible by the
selected value are scheduled.

The current Super checkpoint examples under
`/data/results/nemotron-3-super_on_3t_tokens/nemotron-3-super-3T-train-experiments-32071/checkpoints`
use `Nemotron3SuperProvider` with `TP=4`, `PP=1`, `CP=1`, `EP=8`, `ETP=1`, and
`moe_flex_dispatcher_backend=hybridep`. The converter reads `run_config.yaml`
from each `iter_*` directory and infers a valid single-node runtime layout for
`torchrun` automatically unless you pass explicit overrides.

For the attached 3T Super checkpoints, the saved training layout includes
`PP=4`, `TP=1`, `EP=8`, `ETP=1`, `sequence_parallel=false`, and
`moe_token_dispatcher_type=flex`. The wrapper now leaves `PP_SIZE` unset by
default so the converter can infer a compatible single-node layout such as
`PP=4`, `EP=2`, `TP=1` on an 8-GPU node.

## Converting a single checkpoint iteration to Hugging Face format

```bash
sbatch convert_iteration_to_hf.sh \
  /data/results/nemotron-3-super_on_3t_tokens/nemotron-3-super-3T-train-experiments-32071/checkpoints \
  /data/results/hf_exports/nemotron-3-super/test \
  5 \
  nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16
```

## Scheduling regular conversions with cron

```bash
# Run every 2 hours with cron.
crontab -e

# Optional for minimal environments such as cron.
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_super/schedule_hf_conversions.sh" \
  /data/results/nemotron-3-super_on_3t_tokens/nemotron-3-super-3T-train-experiments-32071/checkpoints \
  /data/results/hf_exports/nemotron-3-super/3T-training \
  nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16

# Only convert iterations divisible by 4000.
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_super/schedule_hf_conversions.sh" \
  /data/results/nemotron-3-super_on_3t_tokens/nemotron-3-super-3T-train-experiments-32071/checkpoints \
  /data/results/hf_exports/nemotron-3-super/3T-training \
  nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 \
  4000

# If `HF_MODEL_ID` is already exported, argument 3 can be the divisor.
HF_MODEL_ID=nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 \
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_super/schedule_hf_conversions.sh" \
  /data/results/nemotron-3-super_on_3t_tokens/nemotron-3-super-3T-train-experiments-32071/checkpoints \
  /data/results/hf_exports/nemotron-3-super/3T-training \
  4000

# Add this entry. Absolute paths are recommended for cron.
0 */2 * * * /usr/bin/bash -c 'source "$HOME/.bashrc" && SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_super/schedule_hf_conversions.sh" /data/results/nemotron-3-super_on_3t_tokens/nemotron-3-super-3T-train-experiments-32071/checkpoints /data/results/hf_exports/nemotron-3-super/3T-training nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16' >> /data/results/hf_exports/logs/cron/schedule_nemotron_3_super_conversion.log 2>&1

# Example cron entry with divisor filtering.
0 */2 * * * /usr/bin/bash -c 'source "$HOME/.bashrc" && SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_super/schedule_hf_conversions.sh" /data/results/nemotron-3-super_on_3t_tokens/nemotron-3-super-3T-train-experiments-32071/checkpoints /data/results/hf_exports/nemotron-3-super/3T-training nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 4000' >> /data/results/hf_exports/logs/cron/schedule_nemotron_3_super_conversion.log 2>&1
```

## `systemd --user` alternative

If `systemctl --user status` works on your system, the repository also includes
a user service and timer that avoid cron's minimal environment issues.

Install the units:

```bash
mkdir -p ~/.config/systemd/user
cp "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_super/checkpoint-conversion-m-bridge.service" ~/.config/systemd/user/
cp "$SOOFI_REPO/scripts/checkpoint_conversion_m-bridge/nemotron_3_super/checkpoint-conversion-m-bridge.timer" ~/.config/systemd/user/
systemctl --user daemon-reload
```

Enable and start the timer:

```bash
systemctl --user enable --now checkpoint-conversion-m-bridge.timer
systemctl --user list-timers checkpoint-conversion-m-bridge.timer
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
- The batch script `convert_iteration_to_hf.sh` performs the same Slurm bootstrap for `srun`, so the submitted job does not depend on the compute node's default `PATH`. Override with `SRUN_BIN=/path/to/srun` if needed.
- The shipped unit assumes the repo is at `$HOME/dev/SoofiTraining` and uses the current Nemotron 3 Super conversion paths shown above. Edit `ExecStart=` in `checkpoint-conversion-m-bridge.service` if your paths differ.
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
