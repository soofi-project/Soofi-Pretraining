#!/usr/bin/env python3
"""
Long-Running Pretraining Recipe Template

Designed for multi-month training runs with proper resumption:
- Persistent experiment directory (not tied to SLURM job ID)
- WandB run ID persistence for continuous logging (via WANDB_RUN_ID env var)
- Checkpoint auto-resume
- All logs in one place

Usage:
    1. Copy to experiments/{exp_name}/recipe.py
    2. Configure model, dataset, and training params
    3. sbatch experiments/{exp_name}/launch.sh
    4. To resume after timeout: sbatch experiments/{exp_name}/launch.sh (same command)

WandB Resume:
    The SLURM script handles WandB run ID persistence. It sets:
    - WANDB_RUN_ID: Stored in experiments/{exp_name}/wandb_run_id
    - WANDB_RESUME=allow: Automatically resume existing run

    This means all SLURM jobs for the same experiment log to the same WandB run.
"""
from dotenv import load_dotenv

load_dotenv("/workspaces/distributed_training/.env")

import os

from megatron.bridge.recipes.llama import llama31_8b_pretrain_config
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
    experiment_name = os.environ.get("EXPERIMENT_NAME", "llama31_8b-100b-pretrain")
    experiment_dir = os.environ.get(
        "EXPERIMENT_DIR",
        f"/workspaces/distributed_training/experiments/pretraining/{experiment_name}"
    )
    rank = int(os.environ.get("RANK", "0"))

    # Disable NCCL Inspector on non-zero ranks to avoid log explosion
    if rank != 0:
        os.environ["NCCL_INSPECTOR_ENABLE"] = "0"

    # Log WandB run ID (set by SLURM script for persistence)
    wandb_run_id = os.environ.get("WANDB_RUN_ID", "not set")
    if rank == 0:
        print(f"WandB Run ID: {wandb_run_id} (persistent across jobs)")

    # === Model Configuration ===
    config = llama31_8b_pretrain_config(
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=1,
        sequence_parallel=True,
    )

    # === Training Budget ===
    # Tokens: 100B, GBS: 1024, Seq: 4096
    # train_iters = 100e9 / (1024 × 4096) = 23,841
    # always write down batchsize in terms of tokens per iteration
    config.train.global_batch_size = 1024
    config.train.train_iters = 24000
    config.train.micro_batch_size = 1

    # === Optimizer ===
    config.optimizer.lr = 6e-4
    config.optimizer.min_lr = 6e-5
    config.optimizer.weight_decay = 0.1
    config.optimizer.adam_beta1 = 0.9
    config.optimizer.adam_beta2 = 0.95

    # === LR Schedule ===
    config.scheduler.lr_warmup_iters = 500  # ~2% of training
    config.scheduler.lr_decay_iters = 24000

    # === Evaluation ===
    config.train.eval_iters = 0
    config.train.eval_interval = 2000

    # === Logging ===
    # WandB resume handled via WANDB_RUN_ID and WANDB_RESUME env vars (set by SLURM script)
    config.logger = LoggerConfig(
        log_interval=10,
        log_progress=True,
        log_throughput_to_tensorboard=True,
        tensorboard_dir=f"{experiment_dir}/logs/tensorboard",
        wandb_project="pretrain-llama31",
        wandb_exp_name=experiment_name,
        wandb_save_dir=f"{experiment_dir}/logs",
    )

    # === Checkpointing ===
    # Checkpoints are stored in /checkpoints/{exp_name}/ (symlinked to experiment dir)
    checkpoint_dir = "/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir  # Auto-resume from latest
    config.checkpoint.save_interval = 500    # Save every 500 iters

    # === Dataset ===
    dataset_path = "/data/fineweb_100B/tokenized/train_text_document"
    config.dataset.blend = [[dataset_path], None]

    # === Resilience Configuration ===
    # In-Process Restart: Quick recovery from transient GPU errors
    config.inprocess_restart = InProcessRestartConfig(
        enabled=True,
        active_world_size=int(os.getenv("WORLD_SIZE", "16")),
        soft_timeout=60.0,
        hard_timeout=90.0,
        empty_cuda_cache=True,
        monitor_process_logdir="/monitor_logs/",
    )

    # Fault Tolerance: Recovery from catastrophic failures
    config.ft = FaultToleranceConfig(
        enable_ft_package=True,
        calc_ft_timeouts=True,
    )

    # Straggler Detection (optional - helps identify slow nodes)
    config.straggler = StragglerDetectionConfig(
        log_straggler=True,
        straggler_minmax_count=1,
        enable_straggler_on_startup=True,
    )

    config.nvrx_straggler = NVRxStragglerDetectionConfig(
        enabled=True,
        report_time_interval=300.0,
        calc_relative_gpu_perf=True,
        gpu_relative_perf_threshold=0.7,
        stop_if_detected=False,
        enable_logging=True,
    )

    # === Save Config (rank 0 only) ===
    if rank == 0:
        config.to_yaml(f"{experiment_dir}/config.yaml")

    # === Start Training ===
    pretrain(config=config, forward_step_func=forward_step)

    # === Mark Training Complete ===
    # This prevents auto-resubmit when training finishes successfully
    if rank == 0:
        from pathlib import Path
        completion_marker = Path(experiment_dir) / "training_complete"
        completion_marker.write_text(f"Completed at iteration {config.train.train_iters}\n")
        print(f"Training complete. Marker written to {completion_marker}")


if __name__ == "__main__":
    main()
