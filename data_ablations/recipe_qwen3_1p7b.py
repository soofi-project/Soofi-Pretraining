#!/usr/bin/env python3
import os
from glob import glob

from megatron.bridge.recipes.qwen import qwen3_1p7b_pretrain_config
from megatron.bridge.training.config import (
    LoggerConfig,
)
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

# https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/config.json
# Qwen uses by default 151643 vocab size, setting it to 131072 for the Nemotron tokenizer ensures most efficent utilization.
VOCAB_SIZE = 131072


def main() -> None:
    experiment_dir = "/results"

    config = qwen3_1p7b_pretrain_config()    
    
    # Override vocab_size
    config.model.vocab_size = VOCAB_SIZE
    config.tokenizer.vocab_size = VOCAB_SIZE

    # TODO set to reasonable value on B200
    config.train.micro_batch_size = 8

    config.train.global_batch_size = 512
    # With config.model.seq_length=4096;
    # seq_len * gbs = tokens/step 
    # 4096 * 512 = 2_097_152 tokens/step

    # 400B tokens in training dataset
    # 400_000_000_000 / 2_097_152 ≈ 190,738.83
    config.train.train_iters = 190738

    # === LR Schedule ===
    # TODO set reasonable warmup iterations
    # approx 2% warmup
    config.scheduler.lr_warmup_iters = 3814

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
        wandb_exp_name=f"{os.getenv("SLURM_JOB_ID", "0")}_ablation_x",
        wandb_save_dir=f"{experiment_dir}/logs",
    )

    # === Checkpointing ===
    checkpoint_dir = f"{experiment_dir}/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    # NOTE adjust save interval as needed.
    config.checkpoint.save_interval = 100

    # === Dataset ===
    # NOTE add your datasets here. The dataset should be preprocessed and tokenized.
    datadir = "/data/otc-prod-bucket/preprocessing/preprocessed/Nemotron-CC/tokenized/megatron"
    datasets = list(map(lambda x: x[:-4], glob(f"{datadir}/*.bin")))
    config.dataset.blend = [datasets, None]

    # === Garbage collection === 
    config.train.manual_gc = True
    config.train.manual_gc_interval = 100

    # NOTE do we need a val split?
    config.train.eval_interval = 100
    config.train.eval_iters = 4
    config.dataset.split = "99.996,0.004,0"

    # Store training configuration 
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        config.to_yaml(f"{experiment_dir}/config.yaml")

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
