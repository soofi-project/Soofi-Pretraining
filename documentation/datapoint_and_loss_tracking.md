# Datapoint and Per-Sample Loss Tracking

This document describes how to trace which documents entered training at each step and what loss each sample incurred. Together, these tools provide full data provenance: which document had which loss at which step.
The loss tracking per sample requires our megatron bridge fork at https://gitlab.cc-asp.fraunhofer.de/iis-ame-s-nlp/llm/public/soofi/training/Megatron-Bridge.

## Technical Overview

### The problem

During large-scale pretraining you process billions of tokens across thousands of GPUs. Standard training logs give you one scalar loss per step — the average over the entire global batch. If a particular data source is hurting training, or you want to know exactly which documents the model struggled with, that single number tells you nothing. You need two things: (1) which documents were fed to the model at each step, and (2) what loss each individual document incurred.

### How Megatron stores data

Megatron doesn't read raw text at training time. During a preprocessing step, all documents are tokenized and concatenated into a single flat binary file (`.bin`) with an index file (`.idx`) that records where each document starts and ends. This is efficient for sequential I/O but means you can't simply "look at document N" without the index.

On top of this flat token stream, Megatron builds three index arrays the first time a dataset configuration is used:

```
document_index   →  a permutation of document IDs (which documents to use, in which order)
sample_index     →  maps each "sample" to a (document, token_offset) pair
                    (a sample is seq_length consecutive tokens, possibly spanning documents)
shuffle_index    →  a random permutation of sample indices
```

These arrays are built once (by rank 0) and cached as `.npy` files under `{dataset_prefix}/cache/GPTDataset_indices/`. They encode everything about how the dataset will be consumed: which documents, in what order, how they're sliced into fixed-length samples, and how those samples are shuffled.

### How samples reach GPUs

At each training step, the dataloader consumes `global_batch_size` (GBS) consecutive entries from the shuffle index. These are distributed round-robin across data-parallel (DP) ranks in chunks of `micro_batch_size` (MBS):

```
Global batch at step S: shuffle_index[S*GBS], shuffle_index[S*GBS + 1], ..., shuffle_index[(S+1)*GBS - 1]

DP rank 0 gets micro-batches: 0, DP_SIZE, 2*DP_SIZE, ...
DP rank 1 gets micro-batches: 1, DP_SIZE+1, 2*DP_SIZE+1, ...
...
```

Each micro-batch index goes through `shuffle_index → sample_index → document_index` to resolve to actual tokens from the `.bin` file. This chain is entirely deterministic given the dataset config and random seed, which is what makes offline reconstruction possible.

### Per-sample loss capture

Normally, the loss function computes cross-entropy per token, then reduces it to a single scalar (averaged across all tokens in the micro-batch, then across micro-batches, then across DP ranks). We intercept this just before the reduction: for each sample in the micro-batch, we compute `mean(loss * mask) / sum(mask)` to get a per-sample loss, and stash it in an in-memory buffer. The buffer is flushed to a JSONL file whenever a checkpoint is saved, keeping loss data consistent with the training state.

### Putting it together

Since both the dataloader's sample assignment and the per-sample loss ordering are deterministic, we can join them offline:

1. **Replay the sampler**: Given (step, GBS, MBS, DP_SIZE, seed), reconstruct exactly which shuffle indices each DP rank processed.
2. **Resolve through the index chain**: Map each shuffle index through `sample_index` and `document_index` back to the original document in the `.bin` file.
3. **Match with losses**: The i-th loss in `per_sample_loss_dpR.jsonl` at step S corresponds to the i-th sample assigned to DP rank R at that step.

The result is a table: for every training step, for every sample, you know which original document it came from and what loss it produced. No runtime overhead beyond the per-sample loss computation (which is just avoiding one reduction that was already computed).

---

## Datapoint Tracing (`trace_datapoints.py`)

The script `scripts/trace_datapoints.py` reconstructs which datapoints were consumed at each training step **offline**, using the cached `.npy` index files that Megatron Core generates on the first training run.

It replays the sampler logic on CPU (no GPU needed) and maps dataset indices back through the index chain: `dataset_index → shuffle_idx → sample_idx → doc_idx`.

### Prerequisites

The `.npy` index files are created automatically by Megatron Core during the first training run. They are cached at `{dataset_prefix}/cache/GPTDataset_indices/` with filenames like `{hash}-GPTDataset-{split}-{type}.npy`. You need three files per split:
- `*-document_index.npy` — maps internal document IDs to original document positions
- `*-sample_index.npy` — maps sample indices to (document, token_offset) pairs
- `*-shuffle_index.npy` — the shuffle permutation applied to sample indices

The script auto-discovers these files from the `--index-prefix` path. Use `--cache-dir` to point to a non-default location, and `--split` to select a split other than "train".

### Basic Usage

```bash
# Show which documents were consumed at step 500
python scripts/trace_datapoints.py \
    --index-prefix /data/my_dataset \
    --step 500 \
    --gbs 1024 --mbs 1 --dp-size 256

# Trace a range of steps
python scripts/trace_datapoints.py \
    --index-prefix /data/my_dataset \
    --step-range 0-10 \
    --gbs 1024 --mbs 1 --dp-size 256

# Dump all steps to a JSONL file
python scripts/trace_datapoints.py \
    --index-prefix /data/my_dataset \
    --dump --total-steps 24000 \
    --gbs 1024 --mbs 1 --dp-size 256 \
    -o datapoints.jsonl
```

### Deriving DP Size from Parallelism Config

Instead of passing `--dp-size` directly, you can let the script derive it:

```bash
python scripts/trace_datapoints.py \
    --index-prefix /data/my_dataset \
    --step 0 --gbs 1024 --mbs 1 \
    --world-size 256 --tp 4 --pp 1
# Derives dp_size = 256 / (4 * 1) = 64
```

### Optional Token Decoding

Pass a tokenizer and `.bin` file to decode actual text (only for single steps or small ranges):

```bash
python scripts/trace_datapoints.py \
    --index-prefix /data/my_dataset \
    --step 0 --gbs 1024 --mbs 1 --dp-size 256 \
    --tokenizer-path /tokenizer/meta-llama_Meta-Llama-3.1-8B/ \
    --bin-path /data/my_dataset.bin \
    --seq-length 4096
```

### Sampler Types

- `--dataloader-type single` (default): Sequential sampler used for pretraining. Indices are consumed in order: step S processes indices `[S*GBS, (S+1)*GBS)`.
- `--dataloader-type cyclic`: Random sampler used for fine-tuning. Uses `torch.randperm` with epoch-based seeding — the script replays this exactly.

### Output Format

Each line is a JSON object:

```json
{"step": 500, "num_samples": 1024, "samples": [{"dataset_index": 512000, "shuffled_index": 42, "doc_index": 17, "token_offset": 0, "actual_document_id": 8831}, ...]}
```

Use `--compact` to get only document IDs:

```json
{"step": 500, "document_ids": [8831, 12044, ...]}
```

## Per-Sample Loss Logging

Standard Megatron training logs a single scalar loss per step (averaged across the global batch). Per-sample loss logging preserves the individual loss for every sample, enabling analysis of which documents the model finds easy or difficult.

### Enabling

Add to your training config:

```yaml
logger:
  log_per_sample_loss: true
  per_sample_loss_dir: /path/to/output  # optional, defaults to checkpoint.save dir
```

When disabled (the default), the only overhead is a single `bool` check per micro-batch.

### How It Works

1. **During forward pass**: Before the loss tensor is flattened (in `masked_next_token_loss`), per-sample mean loss is computed as `sum(loss * mask, dim=1) / sum(mask, dim=1)` for each sample in the micro-batch.
2. **During training**: Per-sample losses accumulate in a Python list in memory (negligible — a few KB to single-digit MB depending on config).
3. **At checkpoint time**: The buffer is flushed to JSONL and cleared. This happens at every checkpoint save (regular interval, signal-based exit, duration-based exit, etc.).
4. **On crash**: Unflushed buffer is lost — exactly matching the steps lost from the checkpoint, so the data stays consistent.
5. **On resume**: Files are always opened in append mode. Each line includes a UTC timestamp, making it easy to identify and deduplicate overlapping steps from crash/resume cycles.

### Output Format

Each DP rank writes its own file:

```
{per_sample_loss_dir}/per_sample_loss_dp0.jsonl
{per_sample_loss_dir}/per_sample_loss_dp1.jsonl
...
```

Each line:

```json
{"step": 42, "dp_rank": 0, "timestamp": "2026-02-16T14:23:45.123456+00:00", "losses": [3.21, 2.87, 4.12, ...]}
```

When the optimizer step is skipped (e.g. NaN gradients), a `"skipped": true` field is added:

```json
{"step": 43, "dp_rank": 0, "timestamp": "...", "losses": [...], "skipped": true}
```

- `losses` contains `num_microbatches * MBS` entries — all samples this DP rank processed in this step
- Order matches micro-batch processing order within the rank
- The `skipped` field is only present (and `true`) when the optimizer step failed; successful steps omit it

### Memory Budget

The in-memory buffer is always negligible:

| Config | Samples/step/rank | Buffer at save_interval=200 |
|--------|-------------------|-----------------------------|
| GBS=1024, DP=256, MBS=1 | 4 | ~6.4 KB |
| GBS=2048, DP=64, MBS=2 | 32 | ~51 KB |

## Correlating Losses with Documents

The two tools are designed to work together. The per-sample loss files record losses **per DP rank**, and `trace_datapoints.py` can reconstruct which documents each rank processed.

For `dataloader_type=single` (pretraining), the mapping is straightforward:

1. At step S, the global batch covers dataset indices `[S*GBS, (S+1)*GBS)`.
2. These are distributed round-robin across DP ranks in micro-batches of size MBS.
3. DP rank R processes micro-batches R, R+DP_SIZE, R+2*DP_SIZE, ... from the global batch.
4. The `losses` list in `per_sample_loss_dpR.jsonl` at step S corresponds to exactly those samples, in micro-batch processing order.

Example workflow:

```bash
# 1. Get document IDs for step 42
python scripts/trace_datapoints.py \
    --index-prefix /data/my_dataset \
    --step 42 --gbs 1024 --mbs 1 --dp-size 256 --compact

# 2. Read per-sample losses for step 42
# (from per_sample_loss_dp*.jsonl, filter for "step": 42)

# 3. Join by position: losses[i] in dp_rank R's file corresponds to
#    the i-th sample assigned to rank R at that step
```

### Limitations

**Context Parallelism (CP > 1):** When context parallelism is enabled, each CP rank processes a different slice of the sequence. Per-sample losses are logged only from CP rank 0, so the recorded values are partial-sequence losses (not full-sequence losses). Computing the true full-sequence loss would require an all-reduce across the CP group, adding communication overhead. The partial loss is a reasonable approximation and is consistent with how the scalar loss is reported.

**Batch size rampup:** `trace_datapoints.py` currently assumes a fixed global batch size. If `rampup_batch_size` is used, the index-to-step mapping will be incorrect during the rampup phase. A future `--rampup-batch-size` CLI option can address this.

### Sanity Check

To verify correctness, the mean of all per-sample losses across all DP rank files for a given step should approximate the step-level `lm loss` reported in TensorBoard/WandB (the values won't match exactly because the global scalar is token-weighted while per-sample losses are sample-averaged, but they should be in the same ballpark).
