# Backing up Modalities checkpoints to S3

## Overview

- `schedule_checkpoint_backups.sh` scans a Modalities run root, experiment directory, or `checkpoints` directory for finished `eid_*` checkpoints.
- `discover_checkpoints.py` contains the checkpoint discovery and warmstart-dedup logic used by the scheduler.
- The scheduler only considers checkpoints up to the checkpoint referenced by each root's `last_checkpoint_info.json`.
- Warmstart-copied checkpoints are deduplicated by the existing checkpoint ID pattern, and only the earliest surviving copy is backed up.
- A checkpoint is skipped when a remote `.backup_complete` marker is already present.
- Repeated scheduler runs avoid duplicate submissions by checking `squeue` for an active job name per checkpoint.
- Each missing checkpoint is uploaded by a separate Slurm job via `backup_checkpoint_to_s3.sh`.
- Only the `eid_*` directory itself is backed up; sibling metadata files are not uploaded.

## Back up one checkpoint

```bash
sbatch scripts/checkpoint_backup_modalities/backup_checkpoint_to_s3.sh \
  /data/results/modalities/modalities-8B-run-on-1T/2026-03-22__13-17-54_ba424592d8124518/checkpoints/eid_2026-03-22__13-17-54_ba424592d8124518-seen_steps_250000-seen_tokens_1048576000000-target_steps_262144-target_tokens_1099511627776 \
  otc-s3:soofi/checkpoints/modalities/modalities-8B-run-on-1T
```

## Schedule regular backups

```bash
bash scripts/checkpoint_backup_modalities/schedule_checkpoint_backups.sh \
  /data/results/modalities/modalities-run-on-3T \
  otc-s3:soofi/checkpoints/modalities/modalities-run-on-3T
```

With explicit Slurm binaries, for cron or other minimal environments:

```bash
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
SQUEUE_BIN=/cm/local/apps/slurm/current/bin/squeue \
bash scripts/checkpoint_backup_modalities/schedule_checkpoint_backups.sh \
  /data/results/modalities/modalities-run-on-3T \
  otc-s3:soofi/checkpoints/modalities/modalities-run-on-3T
```

Dry-run the scheduler without submitting jobs:

```bash
DRY_RUN=true \
bash schedule_checkpoint_backups.sh \
  /data/results/modalities/modalities-8B-run-on-20T \
  otc-s3:soofi/checkpoints/modalities/8B_on_20T
```

## `systemd --user` alternative

If `systemctl --user status` works on your system, the repository includes a
user service and timer that avoid cron's minimal environment issues.

Install the units:

```bash
mkdir -p ~/.config/systemd/user
cp "$SOOFI_REPO/scripts/checkpoint_backup_modalities/checkpoint-backup-modalities.service" ~/.config/systemd/user/
cp "$SOOFI_REPO/scripts/checkpoint_backup_modalities/checkpoint-backup-modalities.timer" ~/.config/systemd/user/
systemctl --user daemon-reload
```

Enable and start the timer:

```bash
systemctl --user enable --now checkpoint-backup-modalities.timer
systemctl --user list-timers checkpoint-backup-modalities.timer
```

Run without waiting for the first timer trigger:

```bash
systemctl --user start checkpoint-backup-modalities.service
```

Inspect runs and logs:

```bash
systemctl --user status checkpoint-backup-modalities.service
systemctl --user status checkpoint-backup-modalities.timer
journalctl --user -u checkpoint-backup-modalities.service -f
```

Notes:

- The service calls `run_schedule_checkpoint_backups_with_systemd.sh`, which sources `~/.bashrc` and defaults `SBATCH_BIN` and `SQUEUE_BIN` to `/cm/local/apps/slurm/current/bin`.
- The wrapper also sets `SLURM_CONF` and `SLURMDBD_CONF` from common cluster paths when those variables are missing under `systemd --user`.
- The shipped unit assumes the repo is at `$HOME/dev/SoofiTraining` and uses example Modalities paths. Edit `ExecStart=` in `checkpoint-backup-modalities.service` if your paths differ.
- If your cluster uses a different Slurm config location, export `SLURM_CONF` explicitly before enabling the timer.

Disable or uninstall the user units:

```bash
systemctl --user disable --now checkpoint-backup-modalities.timer
rm -f ~/.config/systemd/user/checkpoint-backup-modalities.timer
rm -f ~/.config/systemd/user/checkpoint-backup-modalities.service
systemctl --user daemon-reload
systemctl --user reset-failed
```

## Cron example

```bash
crontab -e
```

```cron
0 */2 * * * /usr/bin/bash -c 'source "$HOME/.bashrc" && SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch SQUEUE_BIN=/cm/local/apps/slurm/current/bin/squeue /home/timm.ruland/dev/SoofiTraining/scripts/checkpoint_backup_modalities/schedule_checkpoint_backups.sh /data/results/modalities/modalities-run-on-3T otc-s3:soofi/checkpoints/modalities/modalities-run-on-3T' >> /data/results/backup_logs/schedule_modalities_checkpoint_backups.log 2>&1
```

## Notes

- The scripts expect `rclone` with a configured S3 remote such as `otc-s3`.
- In non-interactive environments like cron, set `SBATCH_BIN` and `SQUEUE_BIN` explicitly if Slurm is not on the default `PATH`.
- The per-checkpoint upload writes a `.backup_complete` marker only after `rclone copy` succeeds, which lets later runs retry incomplete uploads safely.
- The scheduler deduplicates by the existing checkpoint ID pattern and chooses the lexicographically earliest surviving path when a warmstarted checkpoint exists in multiple run directories.
- Use `DISCOVERY_SCRIPT=/path/to/discover_checkpoints.py` to override the default helper path if needed.
- The remote backup layout is `<s3_destination>/<checkpoint_dir_name>/...` with a marker file at `<s3_destination>/<checkpoint_dir_name>/.backup_complete`.
- Use `DRY_RUN=true` with the scheduler to inspect what would be submitted.
