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
    # config.dist.distributed_timeout_minutes = 40
    config.train.micro_batch_size = 4 # otherwise set to 2

    config.train.global_batch_size = 1024 # default 512 
    # With config.model.seq_length=8192;
    # 8192 * 1024 = 8_388_608 tokens/step

    # 20T tokens in training dataset
    # 20_000_000_000_000 / 8_388_608 ≈ 2_384_185
    config.train.train_iters = 2_384_185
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
    config.optimizer.lr_warmup_iters = 2000

    config.scheduler.lr_warmup_init = 3e-6

    # === Garbage collection ===
    config.train.manual_gc = True
    config.train.manual_gc_interval = 101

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
        wandb_project="soofi_modalities_8B_on_20T_from_nemotron_cc",
        wandb_exp_name=f"{os.getenv("SLURM_JOB_ID", "0")}",
        wandb_save_dir=f"{experiment_dir}/logs",
    )

    # === Checkpointing ===
    checkpoint_dir = f"{experiment_dir}/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    config.checkpoint.save_interval = 1000
    # NOTE reshardable checkpointing is buggy! Do not use!
    config.checkpoint.dist_ckpt_optim_fully_reshardable = False

    # === Dataset ===
    # datadir = "/data/otc-prod-bucket/preprocessing/preprocessed/Nemotron-CC/tokenized/megatron"
    datadir = "/data/pretraining/20T_ende/megatron"
    datasets = list(map(lambda x: x[:-4], glob(f"{datadir}/*.bin")))
    config.dataset.blend = [datasets, None]
    config.dataset.split = "99.9995,0.0005,0"

    # NOTE if batchgenerator acts up again disable mmap bin files 
    # config.dataset.mmap_bin_files = False
    config.dataset.num_workers = 4

    dataset_cache_path = "/cache/dataset_indices"
    config.dataset.path_to_cache = dataset_cache_path

    # Store training configuration
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        config.to_yaml(f"{experiment_dir}/config.yaml")

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
