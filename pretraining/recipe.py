#!/usr/bin/env python3
"""
Nemotron-3 Nano 100B Pretraining Recipe
"""
import os

from megatron.bridge.recipes.nemotronh import nemotron_3_nano_pretrain_config
from megatron.bridge.training.config import (
    FaultToleranceConfig,
    InProcessRestartConfig,
    LoggerConfig,
    NVRxStragglerDetectionConfig,
    StragglerDetectionConfig,
)
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

def main() -> None:
    # --- Environment from SLURM script ---
    experiment_name = os.environ.get("EXPERIMENT_NAME", "nemotron_3_nano-100b-pretrain")
    experiment_dir = os.environ.get(
        "EXPERIMENT_DIR",
        f"/workspaces/distributed_training/experiments/pretraining/{experiment_name}"
    )
    rank = int(os.environ.get("RANK", "0"))

    # Disable DeepEP for Leonardo testing
    config = nemotron_3_nano_pretrain_config(
        enable_deepep=False, 
    )

    config.train.global_batch_size = 3072
    config.train.train_iters = 7944
    config.train.micro_batch_size = 1

    # === LR Schedule ===
    config.scheduler.lr_warmup_iters = 160 # ~2% of training
    config.scheduler.lr_decay_iters = 7944

    # === Logging ===
    config.logger = LoggerConfig(
        log_interval=10,
        log_progress=True,
        tensorboard_dir=f"{experiment_dir}/logs/tensorboard",
        log_throughput_to_tensorboard=True,
        wandb_project="pretrain-nemotron-3",
        wandb_exp_name=experiment_name,
        wandb_save_dir=f"{experiment_dir}/logs",
    )

    # === Checkpointing ===
    checkpoint_dir = "/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    config.checkpoint.save_interval = 100

    # === Dataset ===
    dataset_path = "/data/fineweb_100B/tokenized/train_text_document"
    config.dataset.blend = [[dataset_path], None]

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
    #     report_time_interval=300.0,
    #     calc_relative_gpu_perf=True,
    #     gpu_relative_perf_threshold=0.7,
    #     stop_if_detected=False,
    #     enable_logging=True,
    # )

    # === Save Config ===
    if rank == 0:
        config.to_yaml(f"{experiment_dir}/config.yaml")

    pretrain(config=config, forward_step_func=forward_step)

    if rank == 0:
        from pathlib import Path
        completion_marker = Path(experiment_dir) / "training_complete"
        completion_marker.write_text(f"Completed at iteration {config.train.train_iters}")


if __name__ == "__main__":
    main()
