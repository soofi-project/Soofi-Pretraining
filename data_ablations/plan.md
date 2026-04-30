# Data ablations: per-mix slurm runs from templates

## Context

The templates `data_ablations/recipe_qwen3_1p7b.py` and `data_ablations/slurm_script.sh` were authored to train Qwen3 1.7B on a single hardcoded data source (Nemotron-CC). We now want to run the same recipe across multiple data mixes — currently 14 directories under `/data/data-ablations/` (`sampling_outputs_{a01..a04, b01..b04, c01..c02, e01..e04}`), all structured identically (`<mix>/8_chunked_tokenized/*.bin`). Additional mixes may land later; the generator auto-discovers them.

Each mix needs its own slurm run with a dedicated experiment directory and W&B run name so results don't collide. To keep the per-mix files regenerable as the template evolves and as new mixes appear, we'll add a small generator script alongside the templates.

The chosen layout matches the existing Super-experiment convention in this repo (`pretraining/05_nemotron_3_super…/<id>/{recipe,slurm_script}`): one subdirectory per experiment containing fully-resolved, sbatch-ready files.

A 50-iter smoke test on `sampling_outputs_a01` (jobs 41112 + 41114, see `data_ablations/smoke.md`) validated the recipe end-to-end on 2- and 4-node shapes — losses match across DP topologies, checkpoints write at scale shape, steady-state throughput is 1.997 s/iter @ 2 nodes / 1.112 s/iter @ 4 nodes (→ ~4.4 / ~2.5 days for the 400B-token / 190 738-iter real run, +~10 % for ckpt+eval+preemption). The smoke also surfaced two real bugs in the canonical templates that this PR must fix in the same diff (see "Template changes" below). The smoke artifacts (`recipe_qwen3_1p7b_smoke.py`, `slurm_script_smoke.sh`) live alongside the canonical templates and are untouched by the generator (which only reads the canonical filenames).

## Approach

1. Convert the two existing files in `data_ablations/` into true templates by introducing a single sentinel token, `__MIX_NAME__`, at every mix-specific location. The rest of each file references the substituted name via a normal variable, so the rendered files read naturally.
2. Add `data_ablations/generate_ablations.py` — auto-discovers every directory under `/data/data-ablations/`, substitutes `__MIX_NAME__`, and writes `data_ablations/<mix>/{recipe_qwen3_1p7b.py, slurm_script.sh}`. Idempotent (re-run after editing templates or when new mixes land).
3. Per-mix subdirs are committed (mirrors the Super-experiment pattern, gives an auditable paper trail of what was actually launched).

Resulting layout:
```
data_ablations/
├── recipe_qwen3_1p7b.py        # template (contains __MIX_NAME__)
├── slurm_script.sh             # template (contains __MIX_NAME__)
├── generate_ablations.py       # renderer
├── sampling_outputs_a01/
│   ├── recipe_qwen3_1p7b.py    # rendered
│   └── slurm_script.sh         # rendered
├── sampling_outputs_a02/
│   └── …
└── …                           # one dir per mix discovered in /data/data-ablations/
```

## Template changes

### `data_ablations/recipe_qwen3_1p7b.py`

- Add near the top of `main()`:
  ```python
  ablation_mix = "__MIX_NAME__"
  ```
- Line 52 — make the W&B run name include the mix:
  ```python
  wandb_exp_name=f"{os.getenv('SLURM_JOB_ID', '0')}_{ablation_mix}",
  ```
- Line 65 — point `datadir` at the mix:
  ```python
  datadir = f"/data/data-ablations/{ablation_mix}/8_chunked_tokenized"
  ```

### `data_ablations/slurm_script.sh`

- Line 7 — distinguish jobs in the queue:
  ```bash
  #SBATCH --job-name=megatron-bridge-train-qwen-3-1p7b-__MIX_NAME__
  ```
- Bump `--nodes` from 2 to 4 (line 10). Meeting consensus: 4 nodes finishes a full 400B-token run in ~2.5 days (smoke 4-node steady state was 1.112 s/iter); 14 mixes × 4 nodes = 56 nodes total, which is feasible against the pre-training node pool.
  ```bash
  #SBATCH --nodes=4
  ```
- Add a `--nodelist` directive so each mix's job is restricted to the curated B200 pool. The literal list is owned by the generator (one place to update); the template just carries the placeholder:
  ```bash
  #SBATCH --nodelist=__NODELIST__
  ```
  Combined with `--nodes=4`, slurm picks 4 nodes from the list. The list is far larger than 4, so multiple ablations can run concurrently.
- In the system-specific block (around line 58–64), declare the mix, point the data dir at it, and repoint the results dir to live alongside the data:
  ```bash
  ABLATION_MIX="__MIX_NAME__"
  …
  RESULTS_DIR_ON_HOST=/data/data-ablations/results
  …
  DATA_DIR_ON_HOST=/data/data-ablations/${ABLATION_MIX}/8_chunked_tokenized
  ```
  `DATA_DIR_ON_HOST` is bind-mounted into the container at line 189 (`${DATA_DIR_ON_HOST}:${DATA_DIR_ON_HOST}`), so the recipe's `datadir` is visible inside the container at the same path it uses on the host.
- Line 76 — include the mix in the experiment dir so per-mix results live side by side under the new results root:
  ```bash
  EXPERIMENT_DIR="${RESULTS_DIR_ON_HOST}/qwen-3-1p7b-data-ablations-${ABLATION_MIX}-${SLURM_JOB_ID}"
  ```
  Final per-mix output path: `/data/data-ablations/results/qwen-3-1p7b-data-ablations-<mix>-<jobid>/`.
- **Bug fix from smoke #1** — line 198 needs a `\` line continuation so the `||` clause attaches to the `srun` command instead of being parsed as a stray operator after it:
  ```bash
        python ${RUN_SCRIPT}" \
      || { echo "Training failed, check logs"; exit 1; }
  ```
  Without this, every job exits 2 and slurm marks it `FAILED 2:0` even though training succeeded (reproduced in smoke job 41112; fixed in smoke job 41114). Must land in the canonical template before any per-mix render.
- **Security fix from smoke #8** — wrap the `WANDB_API_KEY` check (lines 108–112) so its value isn't echoed by `set -x` into the job log:
  ```bash
  { set +x
    if [ "$WANDB_MODE" = "online" ] && [ -z "$WANDB_API_KEY" ]; then
        echo "Error: WANDB_MODE is set to online but WANDB_API_KEY is not set."
        echo "Please set the WANDB_API_KEY environment variable to use W&B in online mode."
        exit 1
    fi
    set -x; } 2>/dev/null
  ```
  The smoke leaked the key to `data_ablations/logs/qwen-3-1p7b-data-ablation-smoke-{41112,41114}.out.log`; the existing leak should be rotated and the logs scrubbed separately, but fixing the template stops the bleeding for the 9 production runs.

Everything else in both files (parallelism, batch size, schedule, NCCL/UCX env, container image, mounts) stays unchanged. Recipe values currently in place from the smoke iteration (`save_interval=10000`, `eval_interval=5000`, `eval_iters=2`, `dataset.split="99.990,0.010,0"`) are kept as-is — this PR only adds the mix-specific substitutions.

## `data_ablations/generate_ablations.py`

```python
#!/usr/bin/env python3
"""Render per-mix copies of recipe_qwen3_1p7b.py + slurm_script.sh.

Discovers every directory under /data/data-ablations/ and writes
data_ablations/<mix>/{recipe_qwen3_1p7b.py, slurm_script.sh} with
__MIX_NAME__ and __NODELIST__ substituted. Idempotent — re-run
after editing the templates, when new mixes appear, or to push a
new NODELIST through to all rendered slurm scripts.
"""
from pathlib import Path

ABLATIONS_ROOT = Path("/data/data-ablations")
SCRIPT_DIR = Path(__file__).resolve().parent
TEMPLATES = ("recipe_qwen3_1p7b.py", "slurm_script.sh")
# /data/data-ablations/ also hosts the shared results dir — skip it
# so it isn't treated as a mix.
NON_MIX_DIRS = {"results"}

# Curated pool of B200 nodes the ablations are allowed to land on.
# Edit here to change every per-mix slurm script in one shot — re-run
# the generator afterwards to propagate.
NODELIST = (
    "dgx-3nb-02-[04,14,24,34],dgx-3nb-03-[04,14,24,34],"
    "dgx-3nb-04-[04,14,24,34],dgx-3nb-05-[04,14,24,34],"
    "dgx-3nb-06-[04,14,34],dgx-3nb-07-[04,14,24,34],"
    "dgx-3nb-08-[04,24,34],dgx-3nb-09-[04,14,24,34],"
    "dgx-3nb-14-[04,24,34],dgx-3nb-15-[04,14,24,34],"
    "dgx-3nb-16-[04,14,24,34],dgx-3nb-17-[04,14,24,34],"
    "dgx-3nb-18-[04,14,24,34],dgx-3nb-19-[04,14,24,34],"
    "dgx-3nb-20-[04,14,24,34],dgx-3nb-21-[04,14,24,34],"
    "dgx-3nc-04-[24,34],dgx-3nd-02-04"
)


def main() -> None:
    sources = {name: (SCRIPT_DIR / name).read_text() for name in TEMPLATES}
    mixes = sorted(
        p.name
        for p in ABLATIONS_ROOT.iterdir()
        if p.is_dir() and p.name not in NON_MIX_DIRS
    )
    for mix in mixes:
        substitutions = {"__MIX_NAME__": mix, "__NODELIST__": NODELIST}
        out_dir = SCRIPT_DIR / mix
        out_dir.mkdir(exist_ok=True)
        for name, text in sources.items():
            for key, val in substitutions.items():
                text = text.replace(key, val)
            target = out_dir / name
            target.write_text(text)
            if name.endswith(".sh"):
                target.chmod(0o755)
        print(f"rendered {out_dir.relative_to(SCRIPT_DIR)}")


if __name__ == "__main__":
    main()
```

## Files to create / modify

- **Modify** `data_ablations/recipe_qwen3_1p7b.py` — introduce `ablation_mix = "__MIX_NAME__"` and use it in `wandb_exp_name` and `datadir`.
- **Modify** `data_ablations/slurm_script.sh` — introduce `ABLATION_MIX="__MIX_NAME__"`, repoint `RESULTS_DIR_ON_HOST` and `DATA_DIR_ON_HOST`, include the mix in `--job-name` and `EXPERIMENT_DIR`, bump `--nodes` to 4, add `#SBATCH --nodelist=__NODELIST__`, fix the line-198 parse bug (smoke #1), and wrap the W&B key check to stop xtrace leaks (smoke #8).
- **Create** `data_ablations/generate_ablations.py`.
- **Create** `data_ablations/<mix>/{recipe_qwen3_1p7b.py, slurm_script.sh}` for each of the 9 current mixes (output of running the generator).

## Prerequisites (out of scope here)

- **W&B API key.** Confirmed working via smoke (`soofi-exchange/data-ablations` received both runs); needs to remain exported in the shell at `sbatch` time.
- **Existing leaked key** (smoke #8) should be rotated and the smoke `.out.log` files scrubbed — separate hygiene task, not blocking this PR.

Datasets in `/data/data-ablations/<mix>/8_chunked_tokenized/` are confirmed copied. Token horizon is 400B (`train_iters = 190738`). Node count is pinned at 4 per the kickoff (~2.5 days/run from smoke projection). Recipe parameters from the kickoff (`lr_warmup_iters=2000`, `save_interval=10000`, `eval_interval=5000`, `eval_iters=2`, `dataset.split="99.990,0.010,0"`) are already in place in the canonical recipe and are kept as-is.

## Rollout

1. Generate per-mix dirs (`generate_ablations.py`).
2. Submit a single mix (e.g. `sampling_outputs_a01`) and watch the W&B run for one logging interval (10 steps) — confirm step time, loss curve shape, and that the `soofi-exchange/data-ablations` project receives the run with name `<jobid>_sampling_outputs_a01`.
3. Once that looks healthy, submit the remaining mixes. They sit in the queue and run as nodes free up.
4. When new mixes appear in `/data/data-ablations/`, re-run the generator and submit only the new dirs.

## Verification

1. From the repo root, run `python data_ablations/generate_ablations.py`. Expect 14 lines printed (`rendered sampling_outputs_a01`, …) and 14 new subdirectories created.
2. Spot-check one rendered file:
   - `data_ablations/sampling_outputs_a01/recipe_qwen3_1p7b.py` — `ablation_mix == "sampling_outputs_a01"`, `datadir == "/data/data-ablations/sampling_outputs_a01/8_chunked_tokenized"`.
   - `data_ablations/sampling_outputs_a01/slurm_script.sh` — `ABLATION_MIX="sampling_outputs_a01"`, `EXPERIMENT_DIR` contains `…-sampling_outputs_a01-…`, `--job-name` ends in `-sampling_outputs_a01`.
3. `grep -RE '__MIX_NAME__|__NODELIST__' data_ablations/sampling_outputs_*` should return nothing (no unsubstituted placeholders).
4. Confirm the rendered slurm script is syntactically valid: `bash -n data_ablations/sampling_outputs_a01/slurm_script.sh` — and importantly, that the line-198 `\` continuation is present so the job won't repeat the smoke-#1 false-FAILED.
5. Smoke-test one mix end-to-end: `cd data_ablations/sampling_outputs_a01 && sbatch slurm_script.sh`. After the job starts, confirm the W&B run name is `<jobid>_sampling_outputs_a01` under the `data-ablations` project, and that `/data/data-ablations/results/qwen-3-1p7b-data-ablations-sampling_outputs_a01-<jobid>/` is created with `checkpoints/` and `logs/` populated.
6. When new mixes land in `/data/data-ablations/`, re-run the generator — existing subdirs are overwritten in place (templates may have been edited), new subdirs appear.
