# Mixture-of-Experts (MoE) Training Metrics Guide

This document outlines the critical metrics to track when training MoE models (e.g., OLMoE, GPT-OSS) using Megatron-Bridge. Monitoring these values is essential for identifying "expert collapse," numerical instability, and communication bottlenecks.

## 1. Primary Loss Metrics

| Metric | Significance | Target Behavior |
|--------|--------------|-----------------|
| **Total Loss** | Overall model convergence. | Steady decline. |
| **Auxiliary Loss** (`load_balancing_loss`) | Penalty for uneven expert utilization. | Should stabilize quickly. If it stays high, `moe_aux_loss_coeff` may be too low. |
| **Z-Loss** (`z_loss`) | Penalty for large router logits. | Prevents NaNs and numerical overflow in the router. Essential for stability. |

## 2. Router Health & Expert Utilization

These metrics indicate whether your model is actually using its sparse capacity or if it has collapsed into a "dense" model using only a few experts.

### Expert Load Variance
*   **What it is:** The variance of token counts assigned to each expert.
*   **Why track it:** High variance = **Expert Collapse**. If only 1-2 experts are receiving all tokens, the model's effective parameter count is much lower than its total parameter count.
*   **Correction:** Increase `moe_aux_loss_coeff` or check `moe_router_load_balancing_type`.

### Token Dropping Rate
*   **What it is:** Percentage of tokens discarded because an expert reached its capacity.
*   **Prerequisite:** Only active if `moe_token_dropping = True`.
*   **Why track it:** High dropping rates lead to "information gaps" where the model ignores parts of the input sequence.
*   **Correction:** Increase `moe_expert_capacity_factor`.

## 3. Computational Efficiency

MoE models are sensitive to communication overhead due to the "All-to-All" nature of token dispatching.

| Metric | Significance |
|--------|--------------|
| **Throughput (Tokens/sec)** | Sparse models *should* be faster than dense models of the same total size. If throughput is lower than expected, check `EP` (Expert Parallelism) settings. |
| **Iter Time (ms)** | Spikes in iteration time often correlate with communication hangs or "straggling experts" (where one GPU handles too many tokens). |

## 4. Advanced Statistical Metrics (Implementation Status)

While these metrics are the "gold standard" in research papers, their availability in Megatron-Bridge depends on the underlying Megatron-Core version.

| Metric | Natively Supported? | Megatron Log Name |
|--------|:----------:|-------------------|
| **Tokens per Expert** | **YES** | `tokens_per_expert` |
| **Auxiliary Loss** | **YES** | `load_balancing_loss` |
| **Z-Loss** | **YES** | `z_loss` |
| **Expert Entropy** | **NO** | Requires custom hook |
| **Coefficient of Variation (CV)** | **NO** | Use Aux Loss as proxy |
| **Entropy of Routing Distribution**| **NO** | Requires custom hook |

### Expert Entropy (Conceptual)
*   **Significance:** Measures global utilization. Max entropy ($\log(N)$) means every expert is used equally.
*   **Diagnostic:** A declining trend suggests the model is starting to favor specific experts. A sharp drop indicates **Expert Collapse**.

### Tokens per Expert (Supported)
*   **Significance:** Visualizes the "raw load" per expert.
*   **Diagnostic:** Used to identify "hot" experts that might be causing computational bottlenecks or "cold" experts that are effectively dead weight.

### Coefficient of Variation (CV) (Conceptual)
*   **Significance:** The primary metric for load balance (popularized by Switch Transformer).
*   **Note:** In Megatron-Bridge, the **Auxiliary Loss** is mathematically derived from the CV squared. If Aux Loss is low, CV is low.

### Entropy of Routing Distribution (Conceptual)
*   **Significance:** Measures router "confidence." 
    *   **High Entropy:** Router is spreading weight (less specialized).
    *   **Low Entropy:** Router is "peaky" (highly specialized).

## 5. How to Enable Available Metrics

To activate the metrics supported by the framework, update your `recipe.py` or configuration:

### Enable Z-Loss
```python
# Penalizes large router logits to prevent NaNs
config.model.moe_z_loss_coeff = 0.001
```

### Enable Detailed Per-Layer Logging
By default, metrics are aggregated. Enable this to see `tokens_per_expert` and `aux_loss` for every individual MoE layer:
```python
# WARNING: Creates many charts in WandB
config.model.moe_per_layer_logging = True
```

### Set Balancing Type
Ensure you are using the correct strategy for your model (e.g., OLMoE uses `seq_aux_loss`):
```python
# Options: "aux_loss", "seq_aux_loss", "none"
config.model.moe_router_load_balancing_type = "seq_aux_loss"
```


### Enable Z-Loss
Z-loss is critical for deep MoE models to prevent routing logits from exploding.
```python
# In your recipe.py
config.model.moe_z_loss_coeff = 0.001
```

### Enable Per-Layer Logging
By default, Megatron aggregates MoE metrics across all layers. To see which specific layers are unbalanced:
```python
# In your recipe.py
config.model.moe_per_layer_logging = True
```
*Note: This generates a lot of WandB charts (num_layers * num_experts), so use it mainly for debugging.*

### Recommended WandB Setup
For MoE runs in this workspace, use the dedicated project:
```python
config.logger.wandb_project = "pretrain-moe"
```

## 5. Troubleshooting Common MoE Issues

| Symptom | Probable Cause | Fix |
|---------|----------------|-----|
| **NaNs in Loss** | Router logit explosion. | Enable/Increase `moe_z_loss_coeff` (e.g., 0.001). |
| **Low Expert Use** | Weak balancing penalty. | Increase `moe_aux_loss_coeff`. |
| **Low Throughput** | EP/TP mismatch or slow interconnect. | Ensure `moe_token_dispatcher_type = "alltoall"` on Leonardo. |
| **Validation Spikes** | Router instability. | Use `moe_router_dtype = "fp32"` to ensure routing precision. |
