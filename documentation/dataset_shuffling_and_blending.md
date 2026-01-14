# Dataset Shuffling and Blending in Megatron-Bridge

This document explains how `megatron-bridge` (utilizing Megatron Core) handles shuffling and blending when using multiple tokenized datasets.

## Shuffling Overview
The randomization process is a multi-stage operation that ensures a **globally shuffled** distribution across all blended sources while maintaining efficiency for large-scale training.

### 1. Local Dataset Shuffling
When an individual dataset is loaded (as a `GPTDataset`), Megatron Core builds a `shuffle_index` specific to that dataset.
- **Process**: It creates a random permutation of all valid sequence indices within that specific dataset.
- **Result**: Each contributing dataset is treated as a randomized stream of its own samples before any blending occurs.

### 2. The Blending Mechanism (Interleaving)
The `BlendedDataset` class combines multiple `GPTDataset` instances using a deterministic interleaving algorithm (implemented in C++ via `helpers.cpp`).
- **Algorithm**: It uses a "max-error" strategy. At each index of the blended dataset, the algorithm identifies which source dataset is currently most under-represented relative to its assigned weight.
- **Interleaving**: It then pulls the next sample from that dataset's pre-shuffled index.
- **Example**: For a 50/50 blend of Dataset A and Dataset B, the resulting sequence might look like:
  `[DatasetA_Sample_Rand1, DatasetB_Sample_Rand1, DatasetA_Sample_Rand2, DatasetB_Sample_Rand2, ...]`

- **Handling Dataset Size Differences**: The "max-error" strategy ensures that the blending proportions (weights) are maintained in the *output stream* of data. If there is a significant size difference between datasets, the smaller dataset will be *oversampled* (its samples repeated) to meet its assigned weight in the blended output, while the larger dataset will be *undersampled* (not all its unique samples may be seen if training stops before it's exhausted). For instance, with a 50/50 blend of a 100B token dataset and a 1B token dataset, the 1B token dataset's samples will be repeated approximately 100 times more often than the 100B token dataset's samples to maintain the 50/50 ratio in the training stream.

### 3. Global Shuffle Effect
Because the source datasets are already locally randomized, the interleaving process effectively produces a **globally shuffled stream**. The model receives a balanced mix of all datasets in every batch, and the order within those sources is randomized.

## Dataloader Configuration
The `dataloader_type` in the `DatasetConfig` affects how these indices are consumed:

- **`single` (Standard for Pretraining)**: The dataloader consumes the `BlendedDataset` indices sequentially. Since the dataset is already shuffled/interleaved, this provides a randomized global stream with minimal overhead.
- **`cyclic` (Standard for Fine-tuning/Validation)**: The sampler performs an additional `torch.randperm` on the blended indices at the beginning of each epoch, providing another layer of randomization.

## Relevant Code Paths
The implementation logic is distributed across **Megatron Core** (dataset logic) and **Megatron-Bridge** (loaders and samplers).

### Megatron Core (Dataset & Shuffling Logic)
- **Local Shuffling (`shuffle_index`)**:
  `/opt/megatron-lm/megatron/core/datasets/gpt_dataset.py`
- **Blending & Interleaving**:
  `/opt/megatron-lm/megatron/core/datasets/blended_dataset.py`
- **C++ Interleaving Algorithm (`build_blending_indices`)**:
  `/opt/megatron-lm/megatron/core/datasets/helpers.cpp`

### Megatron-Bridge (Integration)
- **Data Loaders**:
  `/opt/Megatron-Bridge/src/megatron/bridge/data/loaders.py`
- **Samplers**:
  `/opt/Megatron-Bridge/src/megatron/bridge/data/samplers.py`
