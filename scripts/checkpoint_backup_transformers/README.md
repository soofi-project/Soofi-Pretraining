# Backing up Hugging Face transformers checkpoints to S3

## Overview

- `schedule_checkpoint_backups.sh` scans `iter_*` directories and only queues iterations that have a matching `.finished_<iter>` marker in the source directory.
- Repeated scheduler runs avoid duplicate submissions by checking `squeue` for an active job name per iteration.
- A checkpoint is skipped when a remote `.backup_complete` marker is already present in `iter_<iter>/`.
- `.latest_hf_submission` is copied to the destination root on every scheduler run when present.
- Each missing finished checkpoint is uploaded by a separate SLURM job via `backup_iteration_to_s3.sh`.
- The per-iteration upload copies both the `iter_<iter>/` directory and the matching `.finished_<iter>` marker to the destination.

This avoids backing up a checkpoint that is still being written, because only iterations with a completed `.finished_<iter>` marker are ever queued.

## Back up one checkpoint

```bash
sbatch backup_iteration_to_s3.sh \
  /data/results/hf_exports/nemotron-3-nano/20T-training_4 \
  otc-s3:soofi/checkpoints/transformers/nano_on_20T_4 \
  292000
```

## Schedule regular backups

```bash
bash "$SOOFI_REPO/scripts/checkpoint_backup_transformers/schedule_checkpoint_backups.sh" \
  /data/results/hf_exports/nemotron-3-nano/20T-training_4 \
  otc-s3:soofi/checkpoints/transformers/nano_on_20T_4

# Only back up iterations divisible by 4000.
bash "$SOOFI_REPO/scripts/checkpoint_backup_transformers/schedule_checkpoint_backups.sh" \
  /data/results/hf_exports/nemotron-3-nano/20T-training_4 \
  otc-s3:soofi/checkpoints/transformers/nano_on_20T_4 \
  4000
```

With explicit Slurm binaries, for cron or other minimal environments:

```bash
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
SQUEUE_BIN=/cm/local/apps/slurm/current/bin/squeue \
bash "$SOOFI_REPO/scripts/checkpoint_backup_transformers/schedule_checkpoint_backups.sh" \
  /data/results/hf_exports/nemotron-3-nano/20T-training_4 \
  otc-s3:soofi/checkpoints/transformers/nano_on_20T_4

# Equivalent environment-based filter.
ITERATION_DIVISOR=4000 \
bash "$SOOFI_REPO/scripts/checkpoint_backup_transformers/schedule_checkpoint_backups.sh" \
  /data/results/hf_exports/nemotron-3-nano/20T-training_4 \
  otc-s3:soofi/checkpoints/transformers/nano_on_20T_4
```

## `systemd --user` alternative

If `systemctl --user status` works on your system, the repository includes a
user service and timer that avoid cron's minimal environment issues.

Install the units:

```bash
mkdir -p ~/.config/systemd/user
cp "$SOOFI_REPO/scripts/checkpoint_backup_transformers/checkpoint-backup-transformers.service" ~/.config/systemd/user/
cp "$SOOFI_REPO/scripts/checkpoint_backup_transformers/checkpoint-backup-transformers.timer" ~/.config/systemd/user/
systemctl --user daemon-reload
```

Enable and start the timer:

```bash
systemctl --user enable --now checkpoint-backup-transformers.timer
systemctl --user list-timers checkpoint-backup-transformers.timer
```

Example: only back up iterations divisible by `4000` via a user override:

```bash
mkdir -p ~/.config/systemd/user/checkpoint-backup-transformers.service.d
cat > ~/.config/systemd/user/checkpoint-backup-transformers.service.d/override.conf <<'EOF'
[Service]
Environment=ITERATION_DIVISOR=4000
EOF
systemctl --user daemon-reload
systemctl --user restart checkpoint-backup-transformers.timer
```

Inspect runs and logs:

```bash
systemctl --user status checkpoint-backup-transformers.service
systemctl --user status checkpoint-backup-transformers.timer
journalctl --user -u checkpoint-backup-transformers.service -f
```

Notes:

- The service calls `run_schedule_checkpoint_backups_with_systemd.sh`, which sources `~/.bashrc` and defaults `SBATCH_BIN` and `SQUEUE_BIN` to `/cm/local/apps/slurm/current/bin`.
- The wrapper also sets `SLURM_CONF` and `SLURMDBD_CONF` from common cluster paths when those variables are missing under `systemd --user`.
- The shipped unit assumes the repo is at `$HOME/dev/SoofiTraining` and uses the sample HF export path shown above. Edit `ExecStart=` in `checkpoint-backup-transformers.service` if your paths differ.
- To add divisor filtering under `systemd --user`, set `Environment=ITERATION_DIVISOR=...` in a user override or directly in the service file.
- If your cluster uses a different Slurm config location, export `SLURM_CONF` explicitly before enabling the timer.

Disable or uninstall the user units:

```bash
systemctl --user disable --now checkpoint-backup-transformers.timer
rm -f ~/.config/systemd/user/checkpoint-backup-transformers.timer
rm -f ~/.config/systemd/user/checkpoint-backup-transformers.service
systemctl --user daemon-reload
systemctl --user reset-failed
```

## Cron example

```bash
crontab -e
```

```cron
0 */2 * * * /usr/bin/bash -c 'source "$HOME/.bashrc" && SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch SQUEUE_BIN=/cm/local/apps/slurm/current/bin/squeue "$SOOFI_REPO/scripts/checkpoint_backup_transformers/schedule_checkpoint_backups.sh" /data/results/hf_exports/nemotron-3-nano/20T-training_4 otc-s3:soofi/checkpoints/transformers/nemotron-3-nano/20T-training_4' >> /data/results/backup_logs/schedule_transformers_checkpoint_backups.log 2>&1
```

## Notes

- The scripts expect `rclone` with a configured S3 remote such as `otc-s3`.
- In non-interactive environments like cron, set `SBATCH_BIN` and `SQUEUE_BIN` explicitly if Slurm is not on the default `PATH`.
- Use `DRY_RUN=true` with the scheduler to inspect what would be submitted.
- With a divisor such as `4000`, the scheduler only considers finished markers for `iter_4000`, `iter_8000`, `iter_12000`, and so on.
- The backup job writes a `.backup_complete` marker only after the checkpoint directory and the matching `.finished_<iter>` marker are uploaded successfully, which lets later runs retry incomplete uploads safely.
