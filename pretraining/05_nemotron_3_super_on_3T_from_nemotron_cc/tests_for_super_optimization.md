# Scaling tests for super model on 128 nodes

## Current status

- `TP=1 / PP=4` gave the best tokens/sec so far.
- `TP=4 / PP=1` was the slowest.
- `PP=2` currently OOMs.
- Checkpointing breaks on 128 nodes, but not on 64 or 32 nodes.
- Proposed checkpointing fix: retry with Oleg's updated `distrib_optimizer.py`.

## Goal

Make `PP=2` fit with the smallest memory-saving change that preserves throughput as much as possible.

## Planned experiments

### 1. If TP can change

Try:

```python
TP=2, PP=2, SP=True
```

### 2. If TP must stay at 1: selective recompute

Bridge settings:

```python
config.model.recompute_granularity = "selective"
config.model.recompute_modules = ["moe", "moe_act", "layernorm"]
config.model.recompute_method = None
config.model.recompute_num_layers = None
config.model.moe_layer_recompute = True
```

### 3. If that is not enough: fine-grained activation offloading

Start with:

```python
config.model.fine_grained_activation_offloading = True
config.model.offload_modules = ["expert_fc1", "moe_act"]
```

If more headroom is needed:

```python
config.model.offload_modules = ["core_attn", "attn_proj", "expert_fc1", "moe_act"]
```

### 4. Fallback: full recompute

```python
config.model.recompute_granularity = "full"
config.model.recompute_method = "block"
config.model.recompute_num_layers = 1
```

## Hard constraint

Do not use CPU offloading with `PP>1`.

Source:

- `/opt/Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/transformer/transformer_config.py:1162-1165`
