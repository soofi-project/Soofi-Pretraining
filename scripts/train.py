#!/usr/bin/env python3
import argparse
import os
from dotenv import load_dotenv

# Load env from parent directory if available
load_dotenv(".env")

from megatron.bridge.recipes.llama import llama32_1b_pretrain_config
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.config import LoggerConfig

def main() -> None:
    parser = argparse.ArgumentParser(description="Megatron-Bridge Pretraining Launcher")
    parser.add_argument("--data-paths", nargs="+", required=True, help="List of dataset prefixes (no .bin/.idx)")
    parser.add_argument("--blend-weights", nargs="+", type=float, help="Optional: List of weights for the datasets. Must match length of --data-paths.")
    parser.add_argument("--checkpoint-dir", required=True, help="Directory for saving/loading checkpoints")
    parser.add_argument("--tensor-parallel", type=int, default=2, help="Tensor Parallel size")
    parser.add_argument("--pipeline-parallel", type=int, default=1, help="Pipeline Parallel size")
    parser.add_argument("--train-iters", type=int, default=100, help="Number of training steps")
    parser.add_argument("--no-eval", action="store_true", help="Disable evaluation completely")
    args = parser.parse_args()

    # 1. Load Base Configuration
    config = llama32_1b_pretrain_config()
    config.model.tensor_model_parallel_size = args.tensor_parallel
    config.model.pipeline_model_parallel_size = args.pipeline_parallel
    config.model.seq_length = 128  # Fixed for this quickstart example

    # 2. Setup Training Params
    config.train.train_iters = args.train_iters
    config.scheduler.lr_warmup_iters = 2
    config.train.global_batch_size = 4
    config.train.micro_batch_size = 1

    # Disable Evaluation if requested (Recommended for benchmarks/quickstarts)
    if args.no_eval:
        config.train.eval_iters = 0
        config.train.eval_interval = config.train.train_iters + 1

    # 3. Setup Logging
    config.logger = LoggerConfig(
        log_interval=1,
        log_progress=True,
        tensorboard_dir="logs/tensorboard",
        wandb_project="megatron-bridge-pretrain",
        wandb_exp_name="llama3.2-1b",
        wandb_save_dir="logs/",
    )

    # 4. Setup Checkpoints
    config.checkpoint.save = args.checkpoint_dir
    config.checkpoint.load = args.checkpoint_dir

    # 5. Setup Dataset (Blend)
    # Handle blend weights
    blend_weights = None
    if args.blend_weights:
        if len(args.blend_weights) != len(args.data_paths):
            raise ValueError(f"Number of blend weights ({len(args.blend_weights)}) must match number of data paths ({len(args.data_paths)})")
        blend_weights = args.blend_weights

    # Blend all provided paths with provided or default (None) weights
    config.dataset.blend = [args.data_paths, blend_weights]
    config.dataset.split = "100,0,0"
    config.dataset.blend_per_split = None
    config.dataset.sequence_length = config.model.seq_length

    # 6. Start Training
    print(f"Starting training with datasets: {args.data_paths}")
    if blend_weights:
        print(f"Dataset weights: {blend_weights}")
    else:
        print("Dataset weights: Proportional (inferred from size)")
    print(f"Checkpoints: {args.checkpoint_dir}")
    
    pretrain(config=config, forward_step_func=forward_step)

if __name__ == "__main__":
    main()
