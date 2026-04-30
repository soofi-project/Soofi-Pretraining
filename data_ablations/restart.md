# Resume strategy for data-ablation runs

## Context

You launched per-mix Qwen3-1.7B pretraining jobs from `data_ablations/<mix>/slurm_script.sh` (rendered by `generate_ablations.py`). Each is a long pretrain (190,738 iterations × 4 nodes × 8 GPUs). Things that will kill them: node faults, NCCL hangs, SLURM time-outs, OOMs, the srun process tripping `set -Eeuxo pipefail`. We need a clean way to resume.

Separately: a colleague warned that some nodes in your `NODELIST` may currently be `drain`. He gave you a one-shot `scontrol` to RESUME them — handle that **before** worrying about resubmits, since a freshly-submitted job will sit `PD` waiting for those nodes otherwise.

## What's already in place (good news)

- **Megatron-Bridge auto-resumes**: `recipe_qwen3_1p7b.py:57-59` sets both `config.checkpoint.save` and `config.checkpoint.load` to `/results/checkpoints` (inside the container). On `pretrain()` startup, Megatron-Bridge will pick up the latest checkpoint in that dir and continue. **No code change needed in the recipe.**
- **Save interval = 10000 iters** (`recipe_qwen3_1p7b.py:61`). At ~2M tokens/step that's ~20B tokens between saves — a death right before iter 10000 loses up to ~20B tokens of compute. Acceptable for now, but worth knowing.
- Templates copied into per-mix dirs by `generate_ablations.py` so each mix has its own isolated `slurm_script.sh`.

## What's broken about resuming (the real problem)

`slurm_script.sh:78`:

```bash
EXPERIMENT_DIR="${RESULTS_DIR_ON_HOST}/qwen-3-1p7b-data-ablations-${ABLATION_MIX}-${SLURM_JOB_ID}"
```

The `${SLURM_JOB_ID}` suffix means **every resubmission creates a fresh experiment dir with an empty `checkpoints/`**. The old job's checkpoint at `…-<old_jobid>/checkpoints/` is orphaned and never loaded. Auto-resume silently does nothing — training restarts from scratch.

There is also no `#SBATCH --requeue`, so node failures don't auto-resubmit. `check_runs.py` is read-only — it monitors, it doesn't restart.

## Recommended fix: drop the JOB_ID, add --requeue

Two small edits to `data_ablations/slurm_script.sh` (the template), then re-render with `python generate_ablations.py`:

### 1. Deterministic per-mix experiment dir

Change line 78 from:
```bash
EXPERIMENT_DIR="${RESULTS_DIR_ON_HOST}/qwen-3-1p7b-data-ablations-${ABLATION_MIX}-${SLURM_JOB_ID}"
```
to:
```bash
EXPERIMENT_DIR="${RESULTS_DIR_ON_HOST}/qwen-3-1p7b-data-ablations-${ABLATION_MIX}"
```

Now `sbatch data_ablations/<mix>/slurm_script.sh` always points at the same checkpoint dir for that mix, and Megatron-Bridge picks up where the last run left off.

Side effects to be aware of:
- `install --mode=666 "$0" "${EXPERIMENT_DIR}/slurm_script.sh"` (line 87) will overwrite the snapshot on each resume. Fine — it's the same script.
- `wandb_exp_name=f"{SLURM_JOB_ID}_{ablation_mix}"` (`recipe_qwen3_1p7b.py:52`) still uses the new job id, so each resume is a new W&B run. If you want continuity, switch to `wandb_exp_name=ablation_mix` and set `resume="allow"` on the wandb side — but that's a follow-up, not blocking.
- NCCL test logs (line 149) keyed by `SLURM_JOB_ID` — fine, harmless accumulation.

### 2. Auto-requeue on node failure

Add to the `#SBATCH` block (top of `slurm_script.sh`):
```bash
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
```

`--requeue` lets SLURM resubmit the job on node failure / preemption. `--signal=B:TERM@120` gives the script 2 minutes warning before kill so an in-progress checkpoint write isn't truncated (Megatron-Bridge's checkpoint writes are atomic via tempfile-rename, but the warning is cheap insurance).

### 3. Re-render and resubmit

```bash
cd /home/jan.pfister/SoofiTraining/data_ablations
python generate_ablations.py     # propagates template changes to all <mix>/ dirs
```

For runs **already dead** under the old `…-<JOBID>` paths: easiest is to `cp` the latest checkpoint dir into the new deterministic location, then sbatch:
```bash
# Per dead mix, e.g. sampling_outputs_a01:
cp -r /data/data-ablations/results/qwen-3-1p7b-data-ablations-sampling_outputs_a01-<OLD_JOBID> \
   /data/data-ablations/results/qwen-3-1p7b-data-ablations-sampling_outputs_a01
sbatch /home/jan.pfister/SoofiTraining/data_ablations/sampling_outputs_a01/slurm_script.sh
```
(If multiple `…-<JOBID>` dirs exist for one mix because you'd already restarted manually, `cp` the one with the most recent checkpoint inside `checkpoints/`.)

For runs **still alive**: leave them; they'll keep saving to their old `…-<JOBID>` path. When they die, do the `cp` above before resubmitting.

## Drained nodes (your friend's heads-up)

Run **before** any resubmit, otherwise the new job will hang in `PD` waiting for these nodes:

```bash
sudo scontrol update NodeName=dgx-3nd-03-14,dgx-3nd-06-04,dgx-3nd-09-24,dgx-3nd-16-[24,34],dgx-4nb-03-24 state=RESUME
```

Note: ofc adapt this to the actually relevant nodelist, that are down..

## Files to change

- `/home/jan.pfister/SoofiTraining/data_ablations/slurm_script.sh` — line 78 (drop `-${SLURM_JOB_ID}`), add `#SBATCH --requeue` + `#SBATCH --signal=B:TERM@120` near other SBATCH directives (lines 7-19).

Then run `python generate_ablations.py` to propagate to every `data_ablations/<mix>/`.

## Verification

1. `python generate_ablations.py` and inspect one rendered file: `grep -E '(EXPERIMENT_DIR|--requeue)' data_ablations/sampling_outputs_a01/slurm_script.sh` — confirm new line 78 has no `${SLURM_JOB_ID}` and `--requeue` is present.
2. Pick one mix that already died, do the `cp` above, `sbatch` it, and confirm in the slurm log that Megatron-Bridge prints something like "Loading checkpoint from /results/checkpoints" and the iter counter starts > 0.
3. `scontrol requeue <jobid>` on a live job is a cheap end-to-end test of `--requeue` semantics if you want to be paranoid (it'll force a requeue and the job should resume from the last checkpoint).
