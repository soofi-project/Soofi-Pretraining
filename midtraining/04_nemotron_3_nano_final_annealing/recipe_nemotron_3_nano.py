#!/usr/bin/env python3
"""
Nemotron-3 Nano 5T Midtraining Recipe
"""

import os
from glob import glob

from megatron.bridge.recipes.nemotronh import nemotron_3_nano_pretrain_config
from megatron.bridge.training.config import (
    FaultToleranceConfig,
    InProcessRestartConfig,
    LoggerConfig,
    NVRxStragglerDetectionConfig,
    StragglerDetectionConfig,
)
from megatron.bridge.training.flex_dispatcher_backend import (
    apply_flex_dispatcher_backend,
    validate_flex_dispatcher_backend,
)
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

# import torch

# torch.cuda.memory.set_per_process_memory_fraction(0.90)

def main() -> None:
    experiment_dir = "/results"

    config = nemotron_3_nano_pretrain_config(
        # tensor_model_parallel_size=4, # default 4
        # pipeline_model_parallel_size=1,
        # context_parallel_size=1, # default
        enable_deepep=False,  # default True
        # expert_tensor_parallelism=1, # default
        # expert_model_parallelism=8, # default 8
    )
    # apply_flex_dispatcher_backend(config.model, "hybridep")
    # validate_flex_dispatcher_backend(config.model)

    # config.dist.distributed_timeout_minutes = 40

    # config.train.micro_batch_size = 8

    config.model.tensor_model_parallel_size = 1
    config.train.micro_batch_size = 2
    config.model.sequence_parallel = False

    config.train.global_batch_size = 3072
    # With config.model.seq_length=8192;
    # 8192 * 3072 = 25_165_824 tokens/step

    # 5_000_000_000_000 / 25_165_824 ≈ 198_682
    # + 20_000_000_000_000 / 25_165_824 ≈ 794_728
    # 300_000_000_000 / 25_165_824 ≈ 11_920
    annealing_iters = 198_682
    last_more_annealing_iter = 1_056_000
    final_annealing_iter = 11_920
    max_iter = annealing_iters + annealing_iters + 794_728
    target_iter = last_more_annealing_iter + final_annealing_iter
    assert 794_728 + annealing_iters < target_iter and target_iter <= max_iter
    config.train.train_iters = target_iter
    config.train.eval_interval = 1000
    config.train.eval_iters = 4

    # config.train.iterations_to_skip = list(range(699001, 1000))

    # NOTE for debugging, run evaluation only
    # config.train.skip_train = True
    # config.train.eval_iters = 4   # or whatever small fixed number you want
    # config.train.eval_interval = 1

    # === LR Schedule ===
    # Paper (arXiv:2512.20848): Trained on 25T tokens.
    # Warmup 8B tokens → stable 80% at 1e-3 → decay 20% to 1e-5
    config.scheduler.lr_decay_style = "WSD" # default in bridge is "cosine" 
    # Nvidia research used below wsd decay style during training. Not mentioned in paper.
    config.scheduler.lr_wsd_decay_style = "minus_sqrt"
    # No warmup
    config.scheduler.lr_warmup_iters = 0
    # WSD decay length
    config.scheduler.lr_wsd_decay_iters = final_annealing_iter  # annealing_iters

    # See paper (arXiv:2512.20848) Sec 2.4. Hyperparameters
    config.optimizer.lr = 1e-5  # default in bridge is 1.6e-3
    config.optimizer.min_lr = 0.0  # default in bridge is 1.6e-5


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
        timing_log_level=2,
        tensorboard_dir=f"{experiment_dir}/logs/tensorboard",
        wandb_entity="soofi-exchange",
        wandb_project="pretrain-nemotron-3-nano-on-20T-4",
        wandb_exp_name=f"{os.getenv("SLURM_JOB_ID", "0")}_final_annealing",
        wandb_save_dir=f"{experiment_dir}/logs",
    )

    # === Checkpointing ===
    checkpoint_dir = f"{experiment_dir}/checkpoints"
    warmstart_checkpoint_dir = os.getenv("WARMSTART_CHECKPOINT_DIR")
    # config.checkpoint.ckpt_step = 880000
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    if warmstart_checkpoint_dir:
        config.checkpoint.pretrained_checkpoint = warmstart_checkpoint_dir
    config.checkpoint.save_interval = 1000
    # config.checkpoint.load_optim = False
    # NOTE reshardable checkpointing is buggy! Do not use!
    config.checkpoint.dist_ckpt_optim_fully_reshardable = False
    # config.checkpoint.load_rng = False

    # === Garbage collection ===
    config.train.manual_gc = True
    config.train.manual_gc_interval = 101

    # === Dataset ===
    datadir = "/data/pretraining/5T_annealing_ende/megatron"
    datasets = list(map(lambda x: x[:-4], glob(f"{datadir}/*.bin")))
    config.dataset.blend = [datasets, None]
    # Test for a bit more than 100M tokens which is about 0.0002% of 5T tokens
    config.dataset.split = "99.9998,0.0002,0"
    config.dataset.dataloader_type = "cyclic"

    dataset_cache_path = "/cache/dataset_indices"
    config.dataset.path_to_cache = dataset_cache_path

    # config.model.moe_router_force_load_balancing = True
    # config.model.moe_expert_capacity_factor = 1.0
    # config.model.moe_pad_expert_input_to_capacity = True
    # config.model.moe_token_drop_policy = "probs"

    # config.model.cuda_graph_impl = "transformer_engine"
    # config.model.cuda_graph_scope = ["mamba", "attn"]

    # Enable rerun validation for NaN / Inf checks.
    # config.rerun_state_machine.rerun_mode = "validate_results"
    # config.rerun_state_machine.check_for_nan_in_loss = True
    # config.rerun_state_machine.check_for_nan_in_loss = False
    # config.rerun_state_machine.check_for_spiky_loss = False
    # config.rerun_state_machine.spiky_loss_factor = 10.0

    # === Resilience Configuration ===
    # config.inprocess_restart = InProcessRestartConfig(
    #     enabled=True,
    #     active_world_size=int(os.getenv("WORLD_SIZE", "128")),
    #     soft_timeout=60.0,
    #     hard_timeout=90.0,
    #     empty_cuda_cache=True,
    #     monitor_process_logdir=f"{experiment_dir}/monitor_logs/",
    # )

    # config.ft = FaultToleranceConfig(
    #     enable_ft_package=True,
    #     calc_ft_timeouts=True,
    # )

    # config.straggler = StragglerDetectionConfig(
    #     log_straggler=True,
    #     straggler_minmax_count=1,
    #     enable_straggler_on_startup=True,
    # )

    # config.nvrx_straggler = NVRxStragglerDetectionConfig(
    #     enabled=True,
    #     calc_relative_gpu_perf=True,
    #     stop_if_detected=False,
    #     enable_logging=True,
    # )

    # Store training configuration
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        config.to_yaml(f"{experiment_dir}/config.yaml")

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
