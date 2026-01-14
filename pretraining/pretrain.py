import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
from dotenv import load_dotenv
from megatron.bridge.recipes.llama import llama32_1b_pretrain_config
from megatron.bridge.training.config import LoggerConfig
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

load_dotenv("/workspaces/distributed_training/.env")


def environment_setup(seed: int = 42):
    """
    Sets up a robust environment for large-scale training.
    - Sets random seeds for reproducibility.
    - Configures NCCL for fault tolerance (fail fast on hangs).
    - Optimizes CUDA settings.
    """
    # 1. Reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Fault Tolerance (Straggler/Hang Detection)
    # Fail if a collective takes longer than 30 mins (detects silent hangs)
    os.environ["NCCL_TIMEOUT"] = "1800"
    # Crash the process immediately on NCCL errors (vs ignoring/corrupting)
    os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"
    # Performance Optimization
    # Critical for Megatron pipeline parallelism overlap
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"


def validate_data_paths(paths: list[str]):
    """Fail fast if data does not exist."""
    print("Verifying dataset paths...")
    for path in paths:
        # Check prefix/base existence (handling rigid Megatron dataset naming conventions)
        # Megatron often expects 'path' but reads 'path.bin' and 'path.idx'
        if not (os.path.exists(path) or os.path.exists(path + ".bin")):
            print(f"CRITICAL ERROR: Dataset path not found: {path}")
            print(f"Please check your .env or data directory.")
            sys.exit(1)
    print("All data paths verified.")


def main() -> None:
    # 1. Initialize Environment
    environment_setup(seed=1234)

    # Configuration
    config = llama32_1b_pretrain_config()

    # Unique Run ID
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = "llama3.2-1b-pretrain"

    # Logging
    config.logger = LoggerConfig(
        log_interval=1,
        log_progress=True,
        log_throughput_to_tensorboard=True,
        tensorboard_dir=f"logs/tensorboard/{exp_name}/{timestamp}",
        wandb_project="megatron-bridge-quickstart",
        wandb_exp_name=f"{exp_name}-{timestamp}",
        wandb_save_dir="logs/",
    )

    # Model Parallelism
    config.model.tensor_model_parallel_size = 2
    config.model.pipeline_model_parallel_size = 1
    config.model.context_parallel_size = 1

    # Training Params
    config.train.train_iters = 50  # Reduced for quickstart
    config.train.global_batch_size = 4
    config.train.micro_batch_size = 1

    # Enable Evaluation (Critical for research/safety)
    config.train.eval_iters = 10
    config.train.eval_interval = 25  # Check halfway through
    # If no evaluation is desired
    # config.train.eval_iters = 0
    # config.train.eval_interval = config.train.train_iters + 1

    # LR Scheduler
    config.scheduler.lr_warmup_iters = 5
    config.scheduler.lr_decay_iters = 50

    # Checkpointing
    # Save checkpoints to a timestamped subdirectory to isolate runs
    base_checkpoint_dir = "/workspaces/distributed_training/checkpoints/llama3.2-1b"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    config.checkpoint.save = f"{base_checkpoint_dir}/{timestamp}"

    # FOR RESEARCH:
    # To START FRESH: Set load = None
    # To RESUME: Set load = "/path/to/previous/timestamp/folder"
    config.checkpoint.load = None

    # Datasets
    # Use a single dataset path
    dataset_path = "/workspaces/distributed_training/data/fineweb_10B/tokenized/train_text_document"
    datasets = [dataset_path]

    # 2. Pre-flight Validation
    validate_data_paths(datasets)

    config.dataset.blend = [datasets, None]

    # Split: 99% Training, 1% Validation, 0% Test
    # This ensures 'Eval Loss' is calculated on unseen data
    config.dataset.split = "99,1,0"

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
