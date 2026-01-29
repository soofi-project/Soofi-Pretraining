#!/usr/bin/env python3
from dotenv import load_dotenv
load_dotenv("/workspaces/distributed_training/.env")
import os

from megatron.bridge.recipes.llama import llama32_1b_pretrain_config
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.config import (
    LoggerConfig,
    NVRxStragglerDetectionConfig,
    InProcessRestartConfig,
    StragglerDetectionConfig,
    FaultToleranceConfig,
)

def main() -> None:
    # --- OPTIMIZATION: Monitor Only Rank 0 ---
    # To prevent terabytes of logs on large clusters, we only enable
    # the NCCL Inspector on Global Rank 0. Since collectives are synchronous,
    # Rank 0's metrics are a good proxy for the whole job.
    import os
    rank = int(os.environ.get("RANK", "0"))
    if rank != 0:
        os.environ["NCCL_INSPECTOR_ENABLE"] = "0"

    # Configuration
    config = llama32_1b_pretrain_config(
        # precision_config="bf16_with_fp8_current_scaling_mixed"
    )
    
    # Resiliency Configuration
    # Straggler Detection (Standard)
    config.straggler = StragglerDetectionConfig(
        log_straggler=True,
        straggler_minmax_count=1,
        enable_straggler_on_startup=True
    )

    # Straggler Detection (NVRx)
    config.nvrx_straggler = NVRxStragglerDetectionConfig(
        enabled=True,
        report_time_interval=300.0,  # Frequent reporting for testing
        calc_relative_gpu_perf=True, # disable for single node setup 
        calc_individual_gpu_perf=True,
        gpu_relative_perf_threshold=0.7,
        gpu_individual_perf_threshold=0.7,
        stop_if_detected=False,
        enable_logging=True,
    )
    
    # In-Process Restart (for transient failures - quick recovery)
    config.inprocess_restart = InProcessRestartConfig(
        enabled=True,
        granularity="node",  # "rank" or "node"? which one is the best option? 
        active_world_size=int(os.getenv("WORLD_SIZE")),
        heartbeat_interval=10.0,
        heartbeat_timeout=30.0,
        soft_timeout=60.0,
        hard_timeout=90.0,
        empty_cuda_cache=True,
        monitor_process_logdir="/monitor_logs/",
    )

    # Fault Tolerance (for catastrophic failures - restart from checkpoint)
    # Use with ft_launcher instead of torchrun for full fault tolerance
    config.ft = FaultToleranceConfig(
        enable_ft_package=True,
        calc_ft_timeouts=True,  # Auto-calculate optimal timeouts
        simulate_fault=False,   # Set True to test fault handling
        # simulated_fault_base_delay=120,  # Delay before injecting fault (in seconds)
        # simulated_fault_type="rank_killed",  # "rank_hung", "rank_killed", or "random"
    )

    # Logging
    config.logger = LoggerConfig(
        log_interval=1,
        log_progress=True,
        log_throughput_to_tensorboard=True,
        tensorboard_dir="logs/tensorboard",
        wandb_project="megatron-bridge-resiliency",
        wandb_exp_name="llama3.2-1b-resiliency-test",
        wandb_save_dir="logs/",
    )

    # Model Parallelism
    config.model.tensor_model_parallel_size = 1
    config.model.pipeline_model_parallel_size = 1
    config.model.context_parallel_size = 1

    # Training Params
    config.train.train_iters = 500
    config.train.global_batch_size = 32
    config.train.micro_batch_size = 1
    
    # LR Scheduler
    config.scheduler.lr_warmup_iters = 5
    config.scheduler.lr_decay_iters = 50

    # Checkpointing (required for fault tolerance recovery)
    checkpoint_dir = "/checkpoints/llama3.2-1b-resiliency"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir  # Resume from latest checkpoint
    config.checkpoint.save_interval = 10     # Save every 10 iterations for testing

    # Datasets
    weighted_datasets = [
        ("/data/fineweb_10B/tokenized/train_text_document", 1.0),
    ]

    list_datasets, list_blends = zip(*weighted_datasets)
    config.dataset.blend = [list(list_datasets), list(list_blends)]
    
    # Save Config and Start Training
    if int(os.getenv("RANK", "0")) == 0:
        config.to_yaml("resiliency_pretrain_config.yaml")
    
    pretrain(config=config, forward_step_func=forward_step)

if __name__ == "__main__":
    main()
