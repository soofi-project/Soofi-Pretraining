#!/usr/bin/env python3
from dotenv import load_dotenv
load_dotenv("/workspaces/distributed_training/.env")
import os

from megatron.bridge.recipes.llama import llama31_8b_pretrain_config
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
    tokenizer_path = "/tokenizer/meta-llama_Meta-Llama-3.1-8B/"
    model_name = "llama31_8b"
    exp_name = f"{model_name}-resiliency-recipe"

    config = llama31_8b_pretrain_config(
        hf_path=tokenizer_path, 
        tensor_model_parallel_size=4, 
        pipeline_model_parallel_size=1, 
        context_parallel_size=1, 
        seq_length=4096,
        sequence_parallel=True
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
        active_world_size=int(os.getenv("WORLD_SIZE")),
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
        tensorboard_dir=f"logs/tensorboard/{exp_name}",
        wandb_project="pretrain-dryrun",
        # wandb_entity="modalities",
        wandb_exp_name=f"{exp_name}",
        wandb_save_dir="logs/",
    )


    # Training Params for 100B Tokens
    # Seq Len: 4096
    # GBS: 1024 (~4.2M tokens)
    # Total Tokens: 100B
    # Iters: 100e9 / 4.2e6 ~= 23841 -> 24000
    config.train.global_batch_size = 1024
    config.train.train_iters = 24000
    config.train.micro_batch_size = 1 # Keep at 1 for A100 64GB safety with TP=4

    # Optimization
    config.optimizer.lr = 6e-4
    config.optimizer.min_lr = 6e-5
    config.optimizer.weight_decay = 0.1
    config.optimizer.adam_beta1 = 0.9
    config.optimizer.adam_beta2 = 0.95

    # LR Scheduler
    # Warmup ~2% of iters (500 steps)
    config.scheduler.lr_warmup_iters = 500
    config.scheduler.lr_decay_iters = 24000

    # Evaluation (Disabled for pure training throughput, enable if needed)
    config.train.eval_iters = 0
    config.train.eval_interval = 2000

    # Communication Overlap Disabled for Stability on Leonardo    
    config.model.tp_comm_overlap = False
    config.model.tp_comm_overlap_ag = False
    config.model.tp_comm_overlap_rs = False

    # Checkpointing (required for fault tolerance recovery)
    checkpoint_dir = f"/checkpoints/{exp_name}"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir  # Resume from latest checkpoint
    config.checkpoint.save_interval = 200

    # Datasets
    # NOTE: This assumes the dataset is mounted at /data inside the container
    # Please update the specific path to your .bin/.idx files prefix
    dataset_path = "/data/fineweb_100B/tokenized/train_text_document" 
    datasets = [dataset_path]

    config.dataset.blend = [datasets, None]


    # Save Config and Start Training
    if int(os.getenv("RANK", "0")) == 0:
        config.to_yaml("resiliency_pretrain_config.yaml")
    
    pretrain(config=config, forward_step_func=forward_step)

if __name__ == "__main__":
    main()
