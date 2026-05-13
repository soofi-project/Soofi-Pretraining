# Backing up checkpoints to S3

## Overview

- `schedule_checkpoint_backups.sh` uploads `progress.txt`, current `latest_*` metadata, and stores `latest_train_state.pt` as `latest_train_state_<iter>.pt`.
- It then scans `iter_*` directories and only considers iterations up to `latest_checkpointed_iteration.txt`.
- You can optionally pass an `iteration_divisor` (or set `ITERATION_DIVISOR`) so only iterations divisible by that value are handled.
- It reads `latest_checkpointed_iteration.txt` from the S3 destination before syncing metadata, only queues later iterations, and then advances the remote file only when it sees contiguous completed checkpoint markers.
- A checkpoint is skipped when a remote `.backup_complete` marker is already present.
- Repeated scheduler runs avoid duplicate submissions by checking `squeue` for an active job name per iteration.
- Each missing checkpoint is uploaded by a separate SLURM job via `backup_iteration_to_s3.sh`.

This avoids backing up a checkpoint that is still being written, because iterations newer than `latest_checkpointed_iteration.txt` are never queued.

## Back up one checkpoint

```bash
sbatch backup_iteration_to_s3.sh \
  /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-4/checkpoints \
  otc-s3:soofi/checkpoints/bridge/nano_on_20T_4 \
  794728

sbatch backup_iteration_to_s3.sh \
  /data/results/nemotron-3-nano_annealing_on_5T/the-big-run-4/checkpoints \
  otc-s3:soofi/checkpoints/bridge/nano_on_5t_annealing \
  993410

sbatch backup_iteration_to_s3.sh \
  /data/results/nemotron-3-nano_annealing_on_5T/final/checkpoints \
  otc-s3:soofi/checkpoints/bridge/nano_on_5t_annealing \
  1067920
```

## Schedule regular backups

```bash
bash "$SOOFI_REPO/scripts/checkpoint_backup_m-bridge/schedule_checkpoint_backups.sh" \
  /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
  otc-s3:soofi/checkpoints/bridge/nano_on_20T

# Only back up iterations divisible by 4000.
bash "$SOOFI_REPO/scripts/checkpoint_backup_m-bridge/schedule_checkpoint_backups.sh" \
  /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
  otc-s3:soofi/checkpoints/bridge/nano_on_20T \
  4000
```

With explicit Slurm binaries, for cron or other minimal environments:

```bash
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
SQUEUE_BIN=/cm/local/apps/slurm/current/bin/squeue \
bash "$SOOFI_REPO/scripts/checkpoint_backup_m-bridge/schedule_checkpoint_backups.sh" \
  /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
  otc-s3:soofi/checkpoints/bridge/nano_on_20T

# Equivalent environment-based filter.
ITERATION_DIVISOR=4000 \
bash "$SOOFI_REPO/scripts/checkpoint_backup_m-bridge/schedule_checkpoint_backups.sh" \
  /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints \
  otc-s3:soofi/checkpoints/bridge/nano_on_20T
```

## `systemd --user` alternative

If `systemctl --user status` works on your system, the repository includes a
user service and timer that avoid cron's minimal environment issues.

Install the units:

```bash
mkdir -p ~/.config/systemd/user
cp "$SOOFI_REPO/scripts/checkpoint_backup_m-bridge/checkpoint-backup-m-bridge.service" ~/.config/systemd/user/
cp "$SOOFI_REPO/scripts/checkpoint_backup_m-bridge/checkpoint-backup-m-bridge.timer" ~/.config/systemd/user/
systemctl --user daemon-reload
```

Enable and start the timer:

```bash
systemctl --user enable --now checkpoint-backup-m-bridge.timer
systemctl --user list-timers checkpoint-backup-m-bridge.timer
```

Run without waiting for the first timer trigger:

```bash
systemctl --user start checkpoint-backup-m-bridge.service
```

Example: only back up iterations divisible by `4000` via a user override:

```bash
mkdir -p ~/.config/systemd/user/checkpoint-backup-m-bridge.service.d
cat > ~/.config/systemd/user/checkpoint-backup-m-bridge.service.d/override.conf <<'EOF'
[Service]
Environment=ITERATION_DIVISOR=4000
EOF
systemctl --user daemon-reload
systemctl --user restart checkpoint-backup-m-bridge.timer
```

Inspect runs and logs:

```bash
systemctl --user status checkpoint-backup-m-bridge.service
systemctl --user status checkpoint-backup-m-bridge.timer
journalctl --user -u checkpoint-backup-m-bridge.service -f
```

Notes:

- The service calls `run_schedule_checkpoint_backups_with_systemd.sh`, which sources `~/.bashrc` and defaults `SBATCH_BIN` and `SQUEUE_BIN` to `/cm/local/apps/slurm/current/bin`.
- The wrapper also sets `SLURM_CONF` and `SLURMDBD_CONF` from common cluster paths when those variables are missing under `systemd --user`.
- The shipped unit assumes the repo is at `$HOME/dev/SoofiTraining` and uses the current M-Bridge checkpoint and S3 paths shown above. Edit `ExecStart=` in `checkpoint-backup-m-bridge.service` if your paths differ.
- To add divisor filtering under `systemd --user`, set `Environment=ITERATION_DIVISOR=...` in a user override or directly in the service file.
- If your cluster uses a different Slurm config location, export `SLURM_CONF` explicitly before enabling the timer.

Disable or uninstall the user units:

```bash
systemctl --user disable --now checkpoint-backup-m-bridge.timer
rm -f ~/.config/systemd/user/checkpoint-backup-m-bridge.timer
rm -f ~/.config/systemd/user/checkpoint-backup-m-bridge.service
systemctl --user daemon-reload
systemctl --user reset-failed
```

## Cron example

```bash
crontab -e
```

```cron
0 */2 * * * /usr/bin/bash -c 'source "$HOME/.bashrc" && SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch SQUEUE_BIN=/cm/local/apps/slurm/current/bin/squeue "$SOOFI_REPO/scripts/checkpoint_backup_m-bridge/schedule_checkpoint_backups.sh" /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints otc-s3:soofi/checkpoints/bridge/nano_on_20T' >> /data/results/backup_logs/schedule_m-bridge_checkpoint_backups.log 2>&1
```
Note: For the source bashrc above to work, the rellevant variables should be exported before the "case $- in" block of the bashrc file.

## Notes

- The scripts expect `rclone` with a configured S3 remote such as `otc-s3`.
- In non-interactive environments like cron, set `SBATCH_BIN` and `SQUEUE_BIN` explicitly if Slurm is not on the default `PATH`.
- `progress.txt` and the `latest_*` metadata files except `latest_checkpointed_iteration.txt` are uploaded on every scheduler run so the remote reflects the current training state without advancing the backup watermark early.
- `latest_train_state.pt` is uploaded as `latest_train_state_<iter>.pt`, where `<iter>` is the current local `latest_checkpointed_iteration.txt` value; it is skipped when that latest local iteration does not match the configured divisor filter.
- The per-iteration upload writes a `.backup_complete` marker only after `rclone copy` succeeds, which lets later runs retry incomplete uploads safely.
- The scheduler, not the per-iteration SLURM job, refreshes the remote `latest_checkpointed_iteration.txt`; it only advances that file across a gap-free run of completed markers, which avoids out-of-order job completion races.
- While a SLURM backup job is still active, the scheduler skips resubmission by checking `squeue` for the per-iteration job name.
- Use `DRY_RUN=true` with the scheduler to inspect what would be submitted.
- With a divisor such as `4000`, the scheduler only considers `iter_4000`, `iter_8000`, `iter_12000`, and so on.
- Create marker files for manually uploaded checkpoints:
```bash
for iter in 0004000 0008000 0012000 0016000 0020000 0024000 0028000 0032000 0036000; do
  printf 'manual_backup_marker_for=iter_%s\ncreated_at=%s\n' "$iter" "$(date --iso-8601=seconds)" \
    | rclone rcat "otc-s3:soofi/checkpoints/bridge/nano_on_20T/iter_${iter}/.backup_complete"
done
```