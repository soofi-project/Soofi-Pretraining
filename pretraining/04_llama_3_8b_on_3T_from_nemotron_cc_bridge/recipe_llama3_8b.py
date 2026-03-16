#!/usr/bin/env python3
import os
from glob import glob

from megatron.bridge.recipes.llama import llama31_8b_pretrain_config
from megatron.bridge.training.config import LoggerConfig

from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

# https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/config.json
VOCAB_SIZE = 131072


def main() -> None:
    experiment_dir = "/results"

    config = llama31_8b_pretrain_config()

    # ===== Override vocab_size for Nemotron tokenizer compatibility =====
    config.model.vocab_size = VOCAB_SIZE
    config.tokenizer.vocab_size = VOCAB_SIZE

    config.train.micro_batch_size = 4 

    config.train.global_batch_size = 512 # default 512 
    # With config.model.seq_length=8192;
    # 8192 * 512 = 4_194_304 tokens/step

    # 3T tokens in training dataset
    # 3_000_000_000_000 / 4_194_304 ≈ 715_255
    config.train.train_iters = 715_255
    config.train.eval_interval = 1000
    config.train.eval_iters = 4

    # === LR Schedule ===
    # Default optimizer and scheduler
    # opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
    #     lr_warmup_iters=500,
    #     lr_decay_iters=None,  # Defaults to train_iters during validation
    #     max_lr=3e-4,
    #     min_lr=3e-5,
    # )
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
        wandb_project="pretrain-llama-3-8B",
        wandb_exp_name=f"{os.getenv("SLURM_JOB_ID", "0")}_pretrain-on-3T",
        wandb_save_dir=f"{experiment_dir}/logs",
    )

    # === Checkpointing ===
    checkpoint_dir = f"{experiment_dir}/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    config.checkpoint.save_interval = 500

    # === Dataset ===
    datadir = "/data/otc-prod-bucket/preprocessing/preprocessed/Nemotron-CC/tokenized/megatron"
    datasets = list(map(lambda x: x[:-4], glob(f"{datadir}/*.bin")))
    config.dataset.blend = [datasets, None]
    # Test for a bit more than 100M tokens which is about 0.003333% of 3T tokens
    config.dataset.split = "99.996,0.004,0"

    # Store training configuration 
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        config.to_yaml(f"{experiment_dir}/config.yaml")

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
