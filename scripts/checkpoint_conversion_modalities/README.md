# Modalities Checkpoint Conversion

## Files

- `convert_checkpoint_to_hf.py` resolves one Modalities checkpoint directory,
  auto-detects the matching YAML config, stages both into a temporary layout,
  and calls the upstream Modalities GPT-2 converter.
- `convert_checkpoint_to_hf.sh` submits a single conversion job with the
  Modalities code override mounted to `/opt/modalities` inside
  `/data/enroot/images/nemo-custom+modalities.sqsh`.
- `schedule_hf_conversions.sh` scans one or more finished checkpoint roots and
  submits each unseen checkpoint up to the one referenced by each root's
  `last_checkpoint_info.json`.

## Typical Inputs

- `input_path`: one of
  `/data/results/modalities/<run>/<timestamp>/checkpoints`,
  `/data/results/modalities/<run>/<timestamp>`, or
  `/data/results/modalities/<run>`
- `output_root`: a directory where each converted checkpoint is written under
  `<output_root>/<checkpoint_dir_name>`
- `checkpoint`: either an exact `eid_*` directory name, a numeric
  `seen_steps` value like `13000`, or `latest`

## Examples

Single checkpoint conversion:

```bash
sbatch scripts/checkpoint_conversion_modalities/convert_checkpoint_to_hf.sh \
  /data/results/modalities/modalities-8B-run-on-1T/2026-03-16__23-29-50_8acf0ce34841558a/checkpoints \
  /data/results/hf_exports/modalities-8B-run-on-1T \
  latest
```

Single checkpoint conversion with an explicit config path:

```bash
sbatch scripts/checkpoint_conversion_modalities/convert_checkpoint_to_hf.sh \
  /data/results/modalities/modalities-8B-run-on-1T/2026-03-16__23-29-50_8acf0ce34841558a/checkpoints \
  /data/results/hf_exports/modalities-8B-run-on-1T \
  13000 \
  /data/results/modalities/modalities-8B-run-on-1T/2026-03-16__23-29-50_8acf0ce34841558a/config_cold.yaml
```

Schedule all newly finished checkpoints:

```bash
bash scripts/checkpoint_conversion_modalities/schedule_hf_conversions.sh \
  /data/results/modalities/modalities-run-on-3T \
  /data/results/hf_exports/modalities-8B-run-on-1T

bash schedule_hf_conversions.sh \
  /data/results/modalities/modalities-8B-run-on-20T_chunk_reorder \
  /data/results/hf_exports/modalities-8B-run-on-20T_reordered_data \
  $SOOFI_REPO/pretraining/10_llama_3_8b_on_20T/soofi_llama3_8b_32nodes.yaml
```

Schedule all newly finished checkpoints with an explicit Slurm binary path:

```bash
SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch \
bash scripts/checkpoint_conversion_modalities/schedule_hf_conversions.sh \
  /data/results/modalities/modalities-run-on-3T \
  /data/results/hf_exports/modalities-8B-run-on-1T
```

Cron example:

```cron
0 */2 * * * cd /home/timm.ruland/dev/SoofiTraining && /usr/bin/bash -lc 'SBATCH_BIN=/cm/local/apps/slurm/current/bin/sbatch scripts/checkpoint_conversion_modalities/schedule_hf_conversions.sh /data/results/modalities/modalities-run-on-3T /data/results/hf_exports/modalities-8B-run-on-1T >> /data/results/hf_exports/logs/cron/modalities_conversion.log 2>&1'
```

## `systemd --user` alternative

If `systemctl --user status` works on your system, the repository also includes
a user service and timer that avoid cron's minimal environment issues.

Install the units:

```bash
mkdir -p ~/.config/systemd/user
cp "$SOOFI_REPO/scripts/checkpoint_conversion_modalities/checkpoint-conversion-modalities.service" ~/.config/systemd/user/
cp "$SOOFI_REPO/scripts/checkpoint_conversion_modalities/checkpoint-conversion-modalities.timer" ~/.config/systemd/user/
systemctl --user daemon-reload
```

Enable and start the timer:

```bash
systemctl --user enable --now checkpoint-conversion-modalities.timer
systemctl --user list-timers checkpoint-conversion-modalities.timer
```

Run without waiting for the first timer trigger:

```bash
systemctl --user start checkpoint-conversion-modalities.service
```

Inspect runs and logs:

```bash
systemctl --user status checkpoint-conversion-modalities.service
systemctl --user status checkpoint-conversion-modalities.timer
journalctl --user -u checkpoint-conversion-modalities.service -f
```

Notes:

- The service calls `run_schedule_hf_conversions_with_systemd.sh`, which sources `~/.bashrc` and defaults `SBATCH_BIN` to `/cm/local/apps/slurm/current/bin/sbatch`.
- The wrapper also sets `SLURM_CONF` and `SLURMDBD_CONF` from common cluster paths when those variables are missing under `systemd --user`.
- The batch script `convert_checkpoint_to_hf.sh` now performs the same Slurm bootstrap for `srun`, so submitted jobs do not depend on the compute node's default `PATH`. Override with `SRUN_BIN=/path/to/srun` if needed.
- The shipped unit assumes the repo is at `$HOME/dev/SoofiTraining` and uses the example Modalities paths shown above. Edit `ExecStart=` in `checkpoint-conversion-modalities.service` if your paths differ.
- If your cluster uses a different Slurm config location, export `SLURM_CONF` explicitly before enabling the timer.

Disable or uninstall the user units:

```bash
systemctl --user disable --now checkpoint-conversion-modalities.timer
rm -f ~/.config/systemd/user/checkpoint-conversion-modalities.timer
rm -f ~/.config/systemd/user/checkpoint-conversion-modalities.service
systemctl --user daemon-reload
systemctl --user reset-failed
```

## Notes

- The wrapper mounts `/data/cache/modalities_mounts/modalities_for_checkpoint_conversion`
  to `/opt/modalities` so the container uses the patched conversion code.
- `NUM_TESTRUNS=0` is the default because conversion is CPU-oriented and the
  verification path is optional.
- Modalities-side verification uses a CUDA device index, not a generic device
  string. Use `DEVICE_ID_MODALITIES=0` or pass `--device-id-modalities 0`.
- If auto-detection sees multiple YAML configs, pass `config_path` or
  `--config-path` explicitly.
- The scheduler deduplicates by `seen_steps`, so warmstart-copied checkpoints
  that reappear in later experiment subdirectories are converted only once.
- In non-interactive environments like cron, set `SBATCH_BIN` explicitly if
  Slurm is not on the default `PATH`.
- Likewise, set `SRUN_BIN` explicitly if compute nodes do not expose `srun` on the default `PATH` inside submitted jobs.