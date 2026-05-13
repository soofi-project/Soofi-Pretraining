#!/usr/bin/env python3
"""
Nemotron-3 Nano 100B Long Context Recipe
"""

import os
from glob import glob

from megatron.bridge.recipes.nemotronh import nemotron_3_nano_pretrain_config
from megatron.bridge.training.config import LoggerConfig
from megatron.bridge.training.flex_dispatcher_backend import (
    apply_flex_dispatcher_backend,
    validate_flex_dispatcher_backend,
)
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain


# Debug targets: 8_192 (8× the base debug 1 024)
# Production targets: 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576
TARGET_SEQ_LEN = 1_048_576

# Pretrained checkpoint to start from.  Set to a real path to do phase-2;
# leave None for a from-scratch smoke-test (no useful model, just checks shapes).
# NOTE Try only to reuse the weights, don't reuse optimizer state.
PRETRAIN_CHECKPOINT_DIR = os.getenv("WARMSTART_CHECKPOINT_DIR", None)

# Phase-2 training budget.
# tokens = TRAIN_ITERS × GBS × TARGET_SEQ_LEN
# Adjust TRAIN_ITERS to match your token budget target.
# 100_000_000_000 tokens / (48 GBS × 1_048_576 seq_len) ≈ 1986 iters
TRAIN_ITERS = 1986

def main() -> None:
    experiment_dir = "/results"

    config = nemotron_3_nano_pretrain_config(enable_deepep=False)
    # TODO should we risk it?
    apply_flex_dispatcher_backend(config.model, "hybridep")
    validate_flex_dispatcher_backend(config.model)

    # =========================================================================
    # Parallelism + batch profile
    # =========================================================================
    # Paper: https://arxiv.org/pdf/2512.20848
    # Sec: 2.5. Long-Context Extension
    # Based on Paper https://arxiv.org/pdf/2603.07685
    # config.model.tensor_model_parallel_size = 8   # default for LC 8
    # config.model.pipeline_model_parallel_size = 4 # default for LC 4
    config.model.context_parallel_size = 16  # default for LC 8
    # config.model.expert_tensor_parallelism=1,     # not mentioned in paper leave as it is.
    # config.model.expert_model_parallel_size = 8   # default for LC 8
    # config.model.sequence_parallel = True
    # config.model.cp_comm_type = "a2a+p2p"
    config.train.global_batch_size = 48

    # Long sequences can exhaust host RAM or /dev/shm in dataloader workers before
    # the model forward starts. Keep loader state minimal until the run is stable.
    # config.dataset.num_workers = 0
    # config.dataset.pin_memory = False
    # config.dataset.persistent_workers = False
    # config.dataset.mmap_bin_files = True

    # GPTDataet creates attention masks in the dataloader by default, but for long sequences this can cause OOMs.
    # Since we do not use them in the model forward, we can disable their creation to save memory.
    config.dataset.create_attention_mask = False
    config.dataset.skip_getting_attention_mask_from_dataset = True

    # =========================================================================
    # Long-context sequence length
    # =========================================================================
    config.model.seq_length = TARGET_SEQ_LEN
    config.dataset.sequence_length = TARGET_SEQ_LEN

    # TODO set to reasonable value on B200
    config.train.micro_batch_size = 1

    config.train.train_iters = TRAIN_ITERS
    config.train.eval_interval = TRAIN_ITERS // 4
    config.train.eval_iters = 4

    # Long sequences can cause dataloader workers to OOM when creating attention masks.
    config.dataset.create_attention_mask = False
    config.dataset.skip_getting_attention_mask_from_dataset = True

    # =========================================================================
    # Phase-2 optimizer — paper long-context CPT setting
    # =========================================================================
    config.scheduler.lr_decay_style = "constant"
    config.scheduler.lr_warmup_iters = 0  # TODO try out 0, 50, 100, 200
    config.scheduler.lr_decay_iters = TRAIN_ITERS
    config.optimizer.lr = 1e-5
    config.optimizer.min_lr = 1e-5  # TODO 1e-7 ?

    # === Logging ===
    config.logger = LoggerConfig(
        log_interval=1,
        log_progress=True,
        log_throughput=True,
        log_throughput_to_tensorboard=True,
        log_params_norm=True,
        log_world_size_to_tensorboard=True,
        log_runtime_to_tensorboard=True,
        log_validation_ppl_to_tensorboard=True,
        timing_log_level=2,
        tensorboard_dir=f"{experiment_dir}/logs/tensorboard",
        wandb_entity="soofi-exchange",
        wandb_project="pretrain-nemotron-3_long_context_test",  # TODO remove _long_context_test suffix for real run
        wandb_exp_name=f"{os.getenv("SLURM_JOB_ID", "0")}_long_context",
        wandb_save_dir=f"{experiment_dir}/logs",
    )

    # =========================================================================
    # Checkpointing
    # =========================================================================
    # Load the pretrained model; disable save for quick smoke-tests.
    # TODO enable checkpoint loading and saving once the recipe is working; adjust the load path to match your setup.
    config.checkpoint.pretrained_checkpoint = PRETRAIN_CHECKPOINT_DIR
    checkpoint_dir = f"{experiment_dir}/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    config.checkpoint.save_interval = 500
    # TODO: We do not want to reuse optimizer state for long context, so do we need to set these when using a pretrained checkpoint?
    # config.checkpoint.load_optim = False
    # config.checkpoint.load_rng = False
    # NOTE reshardable checkpointing is buggy! Do not use!
    config.checkpoint.dist_ckpt_optim_fully_reshardable = False

    # === Dataset ===
    datadir = "/data/pretraining/5T_annealing_ende/megatron"  # TODO
    datasets = list(map(lambda x: x[:-4], glob(f"{datadir}/*.bin")))
    config.dataset.blend = [datasets, None]
    # Test for a bit more than 100M tokens which is about 0.005% of 100B tokens
    config.dataset.split = "99.9998,0.005,0"  # TODO is this correct?
    # config.dataset.dataloader_type = "cyclic"

    dataset_cache_path = "/cache/dataset_indices"
    config.dataset.path_to_cache = dataset_cache_path

    # config.model.cuda_graph_impl = "transformer_engine"
    # config.model.cuda_graph_scope = ["mamba", "attn"]

    # Store training configuration
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        config.to_yaml(f"{experiment_dir}/config.yaml")

    # config.get_data_parallel_size(world_size=1024)
    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
