# Pipeline Setup

## Preprocessing
### Merging Files
To avoid dealing with hundreds of files during preprocessing and pretraining, we can optionally merge multiple `.jsonl` files into a single one:
```
python /opt/Megatron-Bridge/tutorials/data/dclm/merge.py \
    --path_to_save /your/output/path/merged.jsonl \
    --source_dir /path/to/your/data/ 
```

### Tokenize with Megatron Preprocessing Tool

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

## Pre-Training

The pretraining script can be found in `pretraining/pretrain.py`.

It can be executed in a single node setup via: 

```bash 
torchrun --standalone --nproc_per_node=4 pretrain.py
```

## Evaluation
