# Soofi Training

This repository contains all the scripts and documentation to train a 70B-100B on >12T tokens on the Telekom cloud.

## Structure

*   `scripts/`: Generic execution scripts (caching tokenizer and model configs, synching wandb, etc.).
*   `notebooks/`: Tutorials and interactive walkthroughs.
*   `examples/`: Ready-to-run examples and templates.
*   `pretraining/`: Pretraining scripts.
*   `src/`: Custom recipes and utility code.

## Training

### 1. Installation

**Recommended: NVIDIA NeMo Container**
We strongly suggest using NVIDIA's pre-configured containers, which include optimized versions of `megatron-lm`, `megatron-bridge`, and all necessary CUDA dependencies.

*   **Container Link:** [NVIDIA NeMo (NGC)](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo?version=25.09.nemotron_nano_v2_vl)
*   **Pull Command:**
    ```bash
    docker pull nvcr.io/nvidia/nemo:25.09.nemotron_nano_v2_vl
    ```

**Singularity / Apptainer Setup**
For HPC environments where Docker is not available, you can pull the image as a `.sif` file:

```bash
apptainer pull nemo_25_11.sif docker://nvcr.io/nvidia/nemo:25.11.nemotron_3_nano
```

**VS Code Dev Container Setup**
For a seamless development experience in VS Code, you can use the following `.devcontainer/devcontainer.json` configuration:

```json
{
    "name": "NeMo Dev",
    "image": "nvcr.io/nvidia/nemo:25.11.nemotron_3_nano",
    "runArgs": [
        "--network", "host",
        "--gpus", "all",
        "--ulimit", "memlock=-1",
        "--ulimit", "stack=67108864",
        "--name", "nemo_dev_container"
    ]
}
```

### 2. Prepare Data
Training expects tokenized datasets in Megatron format (`.bin` and `.idx`).

#### Slurm preprocessing pipeline (JSONL  Tokenized Megatron)
We provide a Slurm pipeline that:

1. Creates a file list of all JSONL files
2. Shuffles each JSONL file individually (one job per file, with per-file memory)
3. Chunks the shuffled files into `NUM_CHUNKS` shard files (round-robin over input files)
4. Merges per-task chunk outputs into global `chunk_*.jsonl`
5. Creates a file list for the merged chunk files
6. Shuffles the chunk files
7. Tokenizes each chunk with `/opt/megatron-lm/tools/preprocess_data.py`

Entry point scripts (cluster-specific) live here:

*   `scripts/slurm/preprocessing`

Before running, open the scripts and adapt the host/container paths (e.g. `APPTAINER_IMAGE`, `SOOFI_TRAINING_DIR`, `DATA_DIR`, cache directories). Then submit the pipeline:

```bash
cd scripts/slurm/preprocessing/OTC
bash 0_submit_pipeline.sh
```

For more details on each step (and the non-Slurm equivalents), see `src/preprocessing/README.md`.

Prefixes for the datasets used in examples:
*   `/data/dataset_1/tokenized/train_text_document`
*   `/data/dataset_2/tokenized/train_text_document`

### 3. Run Ablations
Use the standalone example script for a 1B model on 2 GPUs. Modify it to your needs. 

```bash
cd examples/
torchrun --standalone --nproc_per_node=2 template_recipe.py
```

### 4. Run Pretraining 

#### Single node 
```bash
cd pretraining/
torchrun --standalone --nproc_per_node=4 pretrain.py
```

#### HPC-systems 

For slurm-based pretraining runs take a look at the slurm script pretraining/pretrain.sh and adapt it to your needs. 

NOTE: for hpc environments with no internet access on compute nodes, make sure that you 
1) first run the script to download and cache the tokenizer and model config. Ensure that you select the correct MODEL_ID! If you want to work with a member of the qwen family you might want to use `Qwen/Qwen3-1.7B"`.  

```bash
sh scripts/download_tokenizer_and_model_config_container.sh
```

2) set the correct tokenizer name in your recipe via

```python 
config.tokenizer.tokenizer_model = "/tokenizer/Qwen_Qwen3-1.7B/"
```

3) sync your offline experiments with wandb by running `scripts/sync_wandb_container.sh`.

### Checkpointing

Checkpoints are saved to the directory specified in the training recipe. 
*   If this directory contains a checkpoint, training will **automatically resume** from the last step.
*   To restart from scratch, clear the directory or provide a new path.

## Evaluation
