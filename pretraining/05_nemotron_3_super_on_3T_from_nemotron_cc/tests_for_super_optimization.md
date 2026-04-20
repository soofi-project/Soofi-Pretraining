# PP=2 Memory Reduction Notes

## Context

- Topology tests have already been done.
- `TP=4 / PP=1` was the slowest.
- `TP=1 / PP=4` gave the best tokens/sec.
- The current goal is to realize `PP=2`, but the current config OOMs.

This note focuses on how to make `PP=2` fit by reducing memory footprint.

## Main Distinction

There are two separate paths:

1. If `TP` is allowed to change:
   - Try `TP=2, PP=2, SP=True`.
   - This is the cleanest way to cut per-rank memory.

2. If the target is specifically `TP=1, PP=2`:
   - The main remaining lever is activation memory.
   - The recipe already uses `MBS=1` and NVFP4, so there is not much left to save from batch size or precision alone.

## Recommended Path For `TP=1, PP=2`

### 1. Enable selective recompute first

This is the first thing to try. It should save activation memory with a smaller throughput hit than full recompute.

Suggested settings:

```python
config.model.recompute_granularity = "selective"
config.model.recompute_modules = ["moe", "moe_act", "layernorm"]
config.model.recompute_method = None
config.model.recompute_num_layers = None
```

If that is still not enough, also try:

```python
config.model.moe_layer_recompute = True
```

Reasoning:

- Megatron-Core supports `recompute_granularity = "selective"` for activation savings.
- Supported recompute modules include `"moe"` and `"moe_act"`.
- This is the least disruptive memory-saving knob for `PP=2`.

## 2. If recompute is not enough, add fine-grained activation offloading

This is supported with pipeline parallelism and is specifically designed for memory pressure in sparse/MoE models.

Start with MoE-heavy modules:

```python
config.model.fine_grained_activation_offloading = True
config.model.offload_modules = ["expert_fc1", "moe_act"]
```

If more headroom is needed, expand to:

```python
config.model.offload_modules = ["core_attn", "attn_proj", "expert_fc1", "moe_act"]
```

Notes:

- Do not combine fine-grained activation offloading with layer-level `cpu_offloading`.
- If CUDA graphs are enabled, keep graph scope away from offloaded modules.


## 3. Emergency option: full recompute

If selective recompute plus offloading still does not fit, then use full recompute.

Example:

```python
config.model.recompute_granularity = "full"
config.model.recompute_method = "block"
config.model.recompute_num_layers = 1
```

This is the blunt instrument:

- It is likely to make `PP=2` fit if the problem is activation memory.
- It will usually cost noticeably more throughput than selective recompute.

## Things Unlikely To Solve The `PP=2` OOM

- Logging changes
- Async checkpointing
- Manual GC tuning
- `grad_reduce_in_fp32 = False` alone
- CUDA graphs by themselves

These may help throughput, but they are not the main path to fitting `PP=2`.

## Unsupported / Avoid

### CPU offloading with pipeline parallelism

Megatron-Core explicitly rejects CPU offloading when `pipeline_model_parallel_size > 1`.

Source:

- `/opt/Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/transformer/transformer_config.py:1162-1165`
- The relevant check raises:

```python
if self.cpu_offloading and self.pipeline_model_parallel_size > 1:
    raise ValueError(
        "Currently there is no support for Pipeline parallelism with CPU offloading"
    )
```

So this is not a viable route for `PP=2`.

## Suggested Experiment Order

1. `PP=2` + selective recompute
2. `PP=2` + selective recompute + fine-grained activation offloading on `expert_fc1` and `moe_act`
3. If needed, add BF16 optimizer grads/states
4. If still needed, move to full recompute

## Practical Conclusion

If `TP` can change, try:

```python
TP=2, PP=2, SP=True
```

If `TP` must stay at `1`, then the most promising path is:

1. Selective recompute
2. Fine-grained activation offloading
3. Full recompute as last resort
