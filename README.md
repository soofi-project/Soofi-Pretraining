# Soofi Training

This repository contains all the scripts and documentation to train a 70B-100B on >12T tokens on the Telekom cloud.

## Structure

*   `scripts/`: Generic execution scripts (training, data processing).
*   `notebooks/`: Tutorials and interactive walkthroughs.
*   `examples/`: Ready-to-run examples (e.g., Quickstarts).
*   `src/`: Custom recipes and utility code.

## Tokenize with Megatron Preprocessing Tool

**Tokenization**: Megatron uses pre-tokenized binary files for efficient data loading during training. The `preprocess_data.py` script converts JSONL text into indexed binary format (`.bin` + `.idx` files).

**Key parameters**:
- `--tokenizer-type HuggingFaceTokenizer` - Use HuggingFace tokenizer
- `--tokenizer-model meta-llama/Llama-3.1-8B` - Llama3 tokenizer
- `--append-eod` - Add end-of-document token to separate samples
- `--workers` - Number of parallel processes for faster tokenization

**Output files**:
- `train_text_document.bin` - Binary tokenized data
- `train_text_document.idx` - Index file for random access
- Same for test set

```bash
# Tokenize text data using Megatron-LM's preprocessing tool

MEGATRON_LM_PATH=/opt/megatron-lm/
INPUT_DIR=/workspaces/distributed_training/data/example/preprocessed
OUTPUT_DIR=/workspaces/distributed_training/data/example/tokenized

# Create output directory
mkdir -p $OUTPUT_DIR

echo "=========================================="
echo "Tokenizing training data..."
echo "=========================================="
python3 $MEGATRON_LM_PATH/tools/preprocess_data.py \
    --input $INPUT_DIR/example.jsonl \
    --output-prefix $OUTPUT_DIR/train_text_document \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model meta-llama/Llama-3.1-8B \
    --log-interval 100 \
    --workers 8 \
    --append-eod
```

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
apptainer pull nemo-25-09.sif docker://nvcr.io/nvidia/nemo:25.09.nemotron_nano_v2_vl
```

**VS Code Dev Container Setup**
For a seamless development experience in VS Code, you can use the following `.devcontainer/devcontainer.json` configuration:

```json
{
    "name": "NeMo Dev",
    "image": "nvcr.io/nvidia/nemo:25.09.nemotron_nano_v2_vl",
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
Ensure your data is tokenized in Megatron format (`.bin` and `.idx`).
Prefixes for the datasets used in examples:
*   `/workspaces/distributed_training/data/fineweb_10B/tokenized/train_text_document`
*   `/workspaces/distributed_training/data/example/tokenized/train_text_document_text_document`

### 3. Run Training (Quickstart Script)
Use the standalone example script for a 1B model on 2 GPUs:

```bash
cd examples/quickstart
torchrun --standalone --nproc_per_node=2 run_llama_1b.py
```

### 4. Run Training (Generic Script)
Use the flexible trainer script to specify your own paths:

```bash
torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --data-paths /path/to/data_1 /path/to/data_2 \
  --blend-weights 0.2 0.8 \
  --checkpoint-dir checkpoints/
  --checkpoint-dir /workspaces/distributed_training/checkpoints/llama3.2-1b \
  --no-eval
```

### Dataset Configuration

We use `BlendedMegatronDataset` to mix multiple data sources. The training script automatically sets the split to `100,0,0` (Train only) to simplify the pipeline.

### Checkpointing

Checkpoints are saved to the directory specified by `--checkpoint-dir`.
*   If this directory contains a checkpoint, training will **automatically resume** from the last step.
*   To restart from scratch, clear the directory or provide a new path.

## Evaluation
