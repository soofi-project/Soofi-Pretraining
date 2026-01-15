# Mixed Precision Training

This guide explains how to configure and enable different mixed precision modes for training using the Megatron-Bridge, including BF16, FP16, and FP8.

## Enabling Mixed Precision

In your training script (e.g., `pretrain.py`), you can enable a specific precision mode by passing the `precision_config` argument to the model's configuration helper function.

### Example: Enabling FP8 for Llama 3 8B

To enable FP8 training (using Current Scaling/Tensorwise scaling), modify your configuration initialization:

```python
from megatron.bridge.recipes.llama import llama3_8b_pretrain_config

# Initialize config with FP8 precision
config = llama3_8b_pretrain_config(
    precision_config="bf16_with_fp8_current_scaling_mixed"
)
```

## Available Precision Recipes

The following precision recipes are centrally defined and can be passed as strings to most recipe helpers:

| Recipe Name | Description |
| :--- | :--- |
| `bf16_mixed` | Standard BFloat16 mixed precision (Default). |
| `fp16_mixed` | Standard Float16 mixed precision. |
| `bf16_with_fp8_current_scaling_mixed` | BF16 with FP8 current (tensorwise) scaling. |
| `bf16_with_fp8_delayed_scaling_mixed` | BF16 with FP8 delayed scaling (standard Hopper/H100 approach). |
| `bf16_with_mxfp8_mixed` | BF16 with MXFP8 (Microscaling) for Blackwell architecture. |
| `bf16_with_fp8_subchannel_scaling_mixed` | BF16 with FP8 subchannel (blockwise) scaling. |

*Note: FP16 variants are also available for most recipes (e.g., `fp16_with_mxfp8_mixed`).*

## Advanced Configuration

If you need to customize specific FP8 parameters (like `fp8_margin` or `fp8_amax_history_len`), you can manually import and configure the `MixedPrecisionConfig`:

```python
from megatron.bridge.training.mixed_precision import get_mixed_precision_config

# Resolve a base recipe
precision_cfg = get_mixed_precision_config("bf16_with_fp8_delayed_scaling_mixed")

# Customize parameters
precision_cfg.fp8_margin = 1
precision_cfg.fp8_amax_history_len = 512

# Pass the object directly to the recipe
config = llama3_8b_pretrain_config(precision_config=precision_cfg)
```

## Hardware Compatibility

- **BF16**: Requires Ampere (A100) or newer GPUs.
- **FP8 (Delayed/Current Scaling)**: Requires Hopper (H100) or newer GPUs.
- **MXFP8**: Requires Blackwell (B100/B200) or newer GPUs.
