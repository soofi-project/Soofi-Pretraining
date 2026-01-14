from dotenv import load_dotenv
from megatron.bridge.recipes.llama import llama32_1b_pretrain_config
from megatron.bridge.training.config import LoggerConfig
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

load_dotenv("/workspaces/distributed_training/.env")


def main() -> None:
    # Configuration
    config = llama32_1b_pretrain_config()

    # Logging
    config.logger = LoggerConfig(
        log_interval=1,
        log_progress=True,
        log_throughput_to_tensorboard=True,
        tensorboard_dir="logs/tensorboard",
        wandb_project="megatron-bridge-quickstart",
        wandb_exp_name="llama3.2-1b-pretrain",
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
    # If no evaluation is desired
    config.train.eval_iters = 0
    config.train.eval_interval = config.train.train_iters + 1

    # LR Scheduler
    config.scheduler.lr_warmup_iters = 5
    config.scheduler.lr_decay_iters = 50

    # Checkpointing
    config.checkpoint.save = "/workspaces/distributed_training/checkpoints/llama3.2-1b"
    config.checkpoint.load = "/workspaces/distributed_training/checkpoints/llama3.2-1b"

    # Datasets
    # Define datasets as a list of (path, weight) tuples.
    # This format makes it easy to add, remove, or adjust specific datasets for ablation studies.
    # - path (str): Absolute path to the tokenized dataset (without .bin/.idx extensions).
    # - weight (float): Sampling weight for this dataset. Weights are normalized automatically.
    weighted_datasets = [
        (
            "/workspaces/distributed_training/data/fineweb_10B/tokenized/train_text_document",
            1.0,
        ),
        (
            "/workspaces/distributed_training/data/fineweb_10B/tokenized/train_text_document",
            1.0,
        ),
    ]

    # Unpack the list of tuples into separate lists for paths and weights
    list_datasets, list_blends = zip(*weighted_datasets)

    # Configure the dataset blend
    # Format: [[list_of_paths], [list_of_weights]]
    # If weights are None, they would be inferred from the dataset file sizes.
    config.dataset.blend = [list(list_datasets), list(list_blends)]

    # Save Config and Start Training
    config.to_yaml("quickstart_pretrain_config.yaml")
    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
