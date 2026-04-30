#!/usr/bin/env python3
import os
from glob import glob

from megatron.bridge.recipes.qwen import qwen3_1p7b_pretrain_config
from megatron.bridge.training.config import (
    LoggerConfig,
)
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain


def main() -> None:
    experiment_dir = "/results"

    config = qwen3_1p7b_pretrain_config()

    # TODO set to reasonable value on B200
    config.train.micro_batch_size = 8

    config.train.global_batch_size = 512
    # With config.model.seq_length=4096;
    # seq_len * gbs = tokens/step
    # 4096 * 512 = 2_097_152 tokens/step

    # SMOKE: 50 iters ≈ 100M tokens (real run is 190738 iters / 400B tokens)
    config.train.train_iters = 50

    # === LR Schedule ===
    # SMOKE: tiny warmup so the optimizer state is exercised
    config.scheduler.lr_warmup_iters = 5

    # config.optimizer.lr = 3e-4
    # config.optimizer.min_lr = 3e-5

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
        wandb_project="data-ablations",
        wandb_exp_name=f"smoke_a01_{os.getenv('SLURM_JOB_ID', '0')}",
        wandb_save_dir=f"{experiment_dir}/logs",
    )

    # === Checkpointing ===
    checkpoint_dir = f"{experiment_dir}/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    # SMOKE: save once at the end so we exercise the checkpoint write path.
    config.checkpoint.save_interval = 50

    # === Dataset ===
    # SMOKE: point at one ablation directory (a01) instead of the hardcoded prod path.
    datadir = "/data/data-ablations/sampling_outputs_a01/8_chunked_tokenized"
    datasets = list(map(lambda x: x[:-4], glob(f"{datadir}/*.bin")))
    config.dataset.blend = [datasets, None]

    # === Garbage collection ===
    config.train.manual_gc = True
    config.train.manual_gc_interval = 100

    # SMOKE: one eval cycle at iter 25, 2 iters of eval (real run is 100/4)
    config.train.eval_interval = 25
    config.train.eval_iters = 2
    config.dataset.split = "99.996,0.004,0"

    # Store training configuration
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        config.to_yaml(f"{experiment_dir}/config.yaml")

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
