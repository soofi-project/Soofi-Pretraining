# One-time HF conversion for Qwen 3 1.7B data ablations

This folder mirrors the Llama M-Bridge conversion flow, but it is intended for
one-time conversion of finished Qwen 3 1.7B data-ablation checkpoints. It does
not include cron or `systemd` units.

The default input/output mapping is:

```text
/data/data-ablations/results/qwen-3-1p7b-data-ablations-sampling_outputs_<id>/checkpoints
  -> /data/results/hf_exports/data-ablations/<id>/iter_<iteration>
```

For example:

```text
/data/data-ablations/results/qwen-3-1p7b-data-ablations-sampling_outputs_a01/checkpoints
  -> /data/results/hf_exports/data-ablations/a01
```

Directories with Slurm job-number suffixes such as
`qwen-3-1p7b-data-ablations-sampling_outputs_a01-41142` are ignored. The
script only processes canonical experiment names ending directly in the
sampling output id.

## Submit all currently available ablation checkpoints

Run these commands from this directory:

```bash
cd scripts/checkpoint_conversion_m-bridge/qwen3_1p7b_data_ablations
```

Run a dry run first:

```bash
DRY_RUN=true \
bash submit_existing_hf_conversions.sh
```

Submit the conversion jobs:

```bash
bash submit_existing_hf_conversions.sh
```

The script scans all directories matching:

```text
/data/data-ablations/results/qwen-3-1p7b-data-ablations-sampling_outputs_*/checkpoints/iter_*
```

and submits one Slurm conversion job per iteration directory. Existing exports
are skipped by default when either the export directory or `.finished_iter_*`
marker already exists. Set `SKIP_EXISTING=false` to resubmit.

## Convert one iteration manually

```bash
sbatch convert_iteration_to_hf.sh \
  /data/data-ablations/results/qwen-3-1p7b-data-ablations-sampling_outputs_a01/checkpoints \
  /data/results/hf_exports/data-ablations/a01 \
  10000 \
  Qwen/Qwen3-1.7B
```

This writes the export to:

```text
/data/results/hf_exports/data-ablations/a01/iter_0010000
```

Useful overrides:

- `HF_MODEL_ID`: HF model id or local HF config/tokenizer path. Default: `Qwen/Qwen3-1.7B`.
- `NEMO_CONTAINER_IMAGE`: conversion image. Default: `/data/enroot/images/nemo-26.02.nemotron_3_super.sqsh`.
- `SBATCH_BIN` and `SRUN_BIN`: Slurm binaries if they are not on `PATH`.
- `STRICT_EXPORT=true`: pass `--strict` to `AutoBridge.export_ckpt()`.