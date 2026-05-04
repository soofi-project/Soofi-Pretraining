# Qwen3-1.7B Data-Ablation Smoke Tests — 2026-04-30

## What we did

Validated the data-ablation pipeline (`data_ablations/recipe_qwen3_1p7b.py` + `slurm_script.sh`) end-to-end on real cluster hardware before committing the full 400 B-token runs. Two runs against `sampling_outputs_a01`, both 50 iters at production-config shapes (MBS 8, GBS 512, seq 4096), pinned to specific idle nodes via `--nodelist`.

| | Job 41112 | Job 41114 |
|---|---|---|
| Nodes | 2 (`dgx-3nb-09-34, 14-04`) | 4 (`dgx-3nb-09-34, 14-04, 17-34, 18-24`) |
| GPUs | 16 | 32 |
| Wall time | 5:50 | 4:24 |
| Slurm state | FAILED 2:0 (script bug, see below) | COMPLETED 0:0 |
| W&B run | [smoke_a01_41112](https://wandb.ai/soofi-exchange/data-ablations/runs/plps4e2s) | [smoke_a01_41114](https://wandb.ai/soofi-exchange/data-ablations/runs/fqhyx3a2) |

Files added (originals untouched):
- `data_ablations/recipe_qwen3_1p7b_smoke.py` — copy of recipe with `train_iters=50`, `lr_warmup_iters=5`, `eval_interval=25`, `eval_iters=2`, `save_interval=50`, datadir → `/data/data-ablations/sampling_outputs_a01/8_chunked_tokenized`, distinct W&B exp_name.
- `data_ablations/slurm_script_smoke.sh` — copy with `--nodes=4`, `--nodelist=...`, `RESULTS_DIR_ON_HOST=/data/data-ablations/results`, `RUN_SCRIPT=recipe_qwen3_1p7b_smoke.py`, `ENABLE_NCCL_TESTS=false`, extra container mount `/data/data-ablations:/data/data-ablations`, plus the `\` fix on the srun line (see "What we learned" #1).

Artifacts at `/data/data-ablations/results/smoke-{41112,41114}/`.

## What we learned

### 1. Pre-existing bash parse bug in the original `slurm_script.sh` causes spurious FAILED exits

Lines 198–199 of the original:
```bash
      python ${RUN_SCRIPT}"
    || { echo "Training failed, check logs"; exit 1; }
```
The closing `"` of the `srun … bash -lc "…"` block ends the command. Bash then reads the next line, sees a leading `||`, and emits `syntax error near unexpected token '||'`. The error fires **after** srun has already completed, so training succeeds but the script exits 2 and slurm marks the job FAILED.

Fix is one character — backslash continuation:
```bash
      python ${RUN_SCRIPT}" \
    || { echo "Training failed, check logs"; exit 1; }
```
Applied to `slurm_script_smoke.sh`. Job 41112 reproduced the bug; job 41114 (with the fix) shows `COMPLETED 0:0`.

### 2. The recipe doesn't see the ablation data without an extra mount

`recipe_qwen3_1p7b.py` had `datadir = "/data/otc-prod-bucket/.../Nemotron-CC/..."` hardcoded, and `slurm_script.sh` only mounts `/data/pretraining/20T_ende/megatron`. Neither path is `/data/data-ablations/...`, so launching the recipe as-is would have produced an empty `dataset.blend`. The smoke fixed both: pointed `datadir` at the a01 chunks **and** added `/data/data-ablations:/data/data-ablations` to `--container-mounts`. Both need to be in place.

### 3. Filesystem permissions: results dir must be writable

`/data/results/qwen-3-1p7b_data_ablations/` is owned by `david.fitzek` mode `2755`, so `jan.pfister` got `mkdir: Permission denied` on the first submit. Switched `RESULTS_DIR_ON_HOST` to `/data/data-ablations/results` (owned by `jan.pfister`). Worth knowing for any future user spinning up these runs.

### 4. Per-iteration throughput

Each row is the average over the previous 10 iterations (megatron's logging window).

| Iter window | 2-node ms/iter | 2-node TFLOP/s/GPU | 4-node ms/iter | 4-node TFLOP/s/GPU |
|---:|---:|---:|---:|---:|
| 1–10  | 6371.1 | 241.4 | 3784.9 | 203.1 |
| 11–20 | 3261.8 | 471.4 | 2659.6 | 289.1 |
| 21–30 | 2283.2 | 673.5 | 1412.9 | 544.2 |
| 31–40 | 1983.8 | 775.2 | 1359.6 | 565.5 |
| 41–50 | 1997.1 | 770.0 | 1111.8 | 691.5 |

Steady-state (windows 41–50): **1.997 s/iter on 16 GPU, 1.112 s/iter on 32 GPU**. Wall-clock speedup 1.80× against ideal 2.00× — the lost ~10 % is all-reduce overhead growing with DP rank count at fixed GBS 512 (micro-batches/DP halved from 4 → 2). Per-GPU throughput drops 770 → 692 TFLOP/s/GPU for the same reason; this is expected, not pathological. The 1–10 window is warmup-dominated on both runs (compile + optimizer init + dataloader + first all-reduce); ignore it for scaling math.

### 5. Loss curves match across DP topologies

Same data, same seed, different DP shape → losses match within DP-shuffle noise:

| | 2 nodes | 4 nodes |
|---|---|---|
| lm loss @ iter 10 | 11.379 | 11.379 |
| lm loss @ iter 50 | 7.935 | 7.932 |
| Val PPL @ iter 25 | 3337 | 3357 |
| Val PPL @ iter 50 | 2720 | 2655 |

Zero NaN iters, zero skipped iters in both runs. Grad norm decayed monotonically (9.47 → 0.27 / 9.51 → 0.28).

### 6. Checkpoint write works at scale shape

iter_50 checkpoint is `torch_dist` format, ~23 GB, 22 `.distcp` files, header reports `[ t 1/1, p 1/1 ]` → confirms the recipe is running **TP=1, PP=1, DP=world** (16 or 32). Sanity-check this is what we want for the real run; for a 1.7 B model on 64+ GPUs it almost certainly still is, but it's worth confirming the base config's defaults don't flip at higher rank counts.

### 7. Real-run wall-clock projections

Using steady-state ms/iter from window 41–50:

| | Tokens | Iters | Steady ms/iter | Wall-clock (compute only) |
|---|---:|---:|---:|---:|
| 2 nodes (16 GPU) | 400 B | 190 738 | 1997.1 | **~106 h ≈ 4.4 days** |
| 4 nodes (32 GPU) | 400 B | 190 738 | 1111.8 | **~59 h ≈ 2.5 days** |

Caveats not in these numbers:
- The real recipe writes a checkpoint every 100 iters (~1900 writes over the run). If each takes 10–30 s of wall time, add **5–16 h** per run.
- Eval cycles every 100 iters × 4 eval iters add a smaller but non-zero hit.
- The 4-node steady-state was still drifting downward (1360 → 1112 ms across windows); a longer smoke (200–500 iters) would tighten the projection.
- Assumes zero preemption / restart over 2.5–4 days. Budget +10 % for that.

### 8. Operational nit: `WANDB_API_KEY` leaks to slurm log

`set -Eeuxo pipefail` enables xtrace, which echoes the `[ -z "$WANDB_API_KEY" ]` test verbatim — the key now lives in `data_ablations/logs/qwen-3-1p7b-data-ablation-smoke-{41112,41114}.out.log`. Either rotate the key, scrub the logs, or wrap the check in `{ set +x; …; set -x; }` for future runs.

## Open follow-ups

- Port the `\` fix from `slurm_script_smoke.sh` to the original `slurm_script.sh`.
- Parameterize the recipe to take an `ABLATION` env var so all of `a01..e04` can be selected without copy-paste.
- Decide on the real-run scale (2 vs 4 vs more nodes) using the projections above plus your time budget.
