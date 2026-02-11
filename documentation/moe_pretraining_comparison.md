# Pretraining MoE Performance Analysis

**Target Dataset:** 100B FineWeb Sample

## 1. Architectural Verification

The following specifications are verified against official technical reports.

| Feature | **GPT-OSS 20B** | **Llama 3.2 3B** | **Qwen3 30B A3B** | **Nemotron-3 Nano** |
| --- | --- | --- | --- | --- |
| **Model Type** | Sparse MoE | **Dense Transformer** | Sparse MoE | Hybrid Mamba-MoE |
| **Total Parameters** | 21.0B | 3.21B | 30.5B | 31.6B |
| **Active Parameters** | 3.6B | **3.21B** | 3.3B | 3.2B |
| **Expert Strategy** | Top-4 | **N/A (Dense)** | 128 experts (Top-8) | 128+1 Shared (Top-6) |
| **Sequence Length** | 4,096 | 4,096 | 4,096 | **8,192** |
| **Context Window** | 128K | 128K | 131K (YaRN) | **1M (Native)** |

---

## 2. Current Training Progress (100B FineWeb Sample)

![Loss curves](media/loss_curve.png)

The "Tokens Seen" is calculated as . Progress (%) indicates completion relative to the **100 Billion token** target.

### **Training Metrics Summary**

| Run Name | GBS | Seq Len | Step | **Tokens Seen** | **Progress (%)** | Loss (Smoothed) |
| --- | --- | --- | --- | --- | --- | --- |
| **gpt_oss_20b** | 512 | 4,096 | 34,919 | **~73.23 Billion** | **73.2%** | 2.4196 |
| **llama32_3b** | 512 | 4,096 | 13,870 | **~29.08 Billion** | **29.1%** | 2.5532 |
| **nemotron_3_nano** | 3072 | 8,192 | 915 | **~23.03 Billion** | **23.0%** | 2.6274 |
| **qwen3_30b_a3b** | 512 | 4,096 | 5,176 | **~10.85 Billion** | **10.9%** | 3.2789 |

---

## 4. Official Publication Links

* **GPT-OSS 20B:** [OpenAI Technical Report (arXiv:2508.10925)](https://arxiv.org/abs/2508.10925)
* **Llama 3.2 3B:** [Meta Llama 3.2 Technical Report](https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/)
* **Qwen3 30B A3B:** [Qwen3 Technical Report (arXiv:2505.09388)](https://arxiv.org/abs/2505.09388)
* **Nemotron-3 Nano:** [NVIDIA Technical Report (arXiv:2512.20856)](https://arxiv.org/abs/2512.20856)

