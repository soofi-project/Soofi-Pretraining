#!/usr/bin/env python3
import os
from glob import glob

from megatron.bridge.recipes.llama import llama32_3b_pretrain_config
from megatron.bridge.recipes.utils.optimizer_utils import (
    distributed_fused_adam_with_cosine_annealing,
)
from megatron.bridge.training.config import LoggerConfig
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

# https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/config.json
VOCAB_SIZE = 131072


def main() -> None:
    experiment_dir = "/results"

    config = llama32_3b_pretrain_config()

    # ===== Override vocab_size for Nemotron tokenizer compatibility =====
    config.model.vocab_size = VOCAB_SIZE
    config.tokenizer.vocab_size = VOCAB_SIZE

    config.train.micro_batch_size = 4

    config.train.global_batch_size = 512  # default 512
    # With config.model.seq_length=8192;
    # config.train.global_batch_size = 1024 # default 512
    # config.model.seq_length = 4096
    # 8192 * 512 = 4_194_304 tokens/step
    # 8192 * 1024 = 8_388_608 tokens/step

    # 1T tokens in training dataset
    # 1_000_000_000_000 / 4_194_304 ≈ 238_418
    # 1_000_000_000_000 / 8_388_608 ≈ 119_209
    # 1_099_511_627_776 / 4_194_304 = 262_144
    config.train.train_iters = 262_144
    config.train.eval_interval = 400000000000000000
    config.train.eval_iters = 1

    # === LR Schedule ===
    # Default optimizer and scheduler
    # opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
    #     lr_warmup_iters=int(1_099_511_627_776 * 0.0078125),
    #     lr_decay_iters=None,  # Defaults to train_iters during validation
    #     max_lr=3e-4,
    #     min_lr=3e-5,
    # )
    # config.scheduler = scheduler_cfg
    # config.optimizer = opt_cfg

    config.scheduler.lr_warmup_iters = int(config.train.train_iters * 0.0078125)
    # config.scheduler.lr_decay_iters = None
    # assert self.lr_warmup_steps < self.lr_decay_steps

    config.optimizer.lr = 3e-4
    config.optimizer.min_lr = 3e-5

    # === Logging ===
    config.logger = LoggerConfig(
        log_interval=10,
        log_progress=True,
        log_throughput=True,
        log_throughput_to_tensorboard=True,
        log_params_norm=True,
        log_world_size_to_tensorboard=True,
        log_runtime_to_tensorboard=True,
        log_validation_ppl_to_tensorboard=True,
        timing_log_level=0,
        tensorboard_dir=f"{experiment_dir}/logs/tensorboard",
        wandb_entity="soofi-exchange",
        wandb_project="comparison-llama-3-3B",
        wandb_exp_name=f"{os.getenv("SLURM_JOB_ID", "0")}_bridge-on-1T",
        wandb_save_dir=f"{experiment_dir}/logs",
    )

    # === Checkpointing ===
    checkpoint_dir = f"{experiment_dir}/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    config.checkpoint.save_interval = 400000000000000000

    # === Dataset ===
    datadir = "/data/otc-prod-bucket/preprocessing/preprocessed/Nemotron-CC/tokenized/megatron"
    datasets = list(map(lambda x: x[:-4], glob(f"{datadir}/*.bin")))
    config.dataset.blend = [datasets, None]
    config.dataset.split = "1,0,0"

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
