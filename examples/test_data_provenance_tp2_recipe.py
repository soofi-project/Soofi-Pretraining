#!/usr/bin/env python3
"""Test recipe for per-sample loss with TP=2 (Bug 1 regression test).

Short training run: 20 steps, GBS=4, MBS=1, TP=2, DP=1 on 2x L40 GPUs.
Validates that only TP rank 0 writes per-sample losses (no duplicates).
"""

import os

from megatron.bridge.recipes.qwen import qwen3_1p7b_pretrain_config
from megatron.bridge.training.config import LoggerConfig
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain


def main() -> None:
    config = qwen3_1p7b_pretrain_config()

    # ---- Paths ----
    tokenizer_path = "/home/jap86cx/projects/soofillm/tokenizer/Qwen_Qwen3-1.7B"
    dataset_path = "/home/jap86cx/projects/soofillm/data/fineweb_sample_text_document"
    experiment_dir = os.environ.get(
        "EXPERIMENT_DIR",
        "/home/jap86cx/data/experiments/test_data_provenance_tp2",
    )

    # ---- Tokenizer ----
    config.tokenizer.tokenizer_model = tokenizer_path

    # ---- Dataset ----
    config.dataset.blend = [[dataset_path], None]
    config.dataset.seq_length = 128

    # ---- Training: tiny run ----
    config.train.global_batch_size = 4
    config.train.micro_batch_size = 1
    config.train.train_iters = 20

    # LR schedule
    config.scheduler.lr_warmup_iters = 2
    config.scheduler.lr_decay_iters = 20

    # No evaluation
    config.train.eval_iters = 0
    config.train.eval_interval = config.train.train_iters + 1

    # ---- Sequence length: short for testing ----
    config.model.seq_length = 128

    # ---- Parallelism: TP=2, DP=1 ----
    config.model.tensor_model_parallel_size = 2
    config.model.pipeline_model_parallel_size = 1
    # With 2 GPUs and TP=2, DP = world_size / (TP * PP) = 1

    # ---- Mixed precision ----
    config.mixed_precision = "bf16_mixed"

    # ---- Checkpointing: every 10 steps ----
    checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    config.checkpoint.save_interval = 10
    config.checkpoint.async_save = False

    # ---- Logging: enable per-sample loss ----
    per_sample_loss_dir = os.path.join(experiment_dir, "per_sample_loss")
    config.logger = LoggerConfig(
        log_interval=1,
        log_per_sample_loss=True,
        per_sample_loss_dir=per_sample_loss_dir,
        log_progress=True,
    )

    # ---- DDP ----
    # With TP=2 DP=1, distributed optimizer provides no benefit and overlap buffers
    # increase peak memory. Use standard optimizer to avoid OOM on L40 (48 GB).
    config.ddp.use_distributed_optimizer = False
    config.ddp.overlap_grad_reduce = False
    config.ddp.overlap_param_gather = False
    config.ddp.check_for_nan_in_grad = True

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
