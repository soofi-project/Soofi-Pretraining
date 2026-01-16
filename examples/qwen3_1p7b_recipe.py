import os
from dotenv import find_dotenv, load_dotenv

from megatron.bridge.recipes.qwen import qwen3_1p7b_pretrain_config
from megatron.bridge.training.config import LoggerConfig
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

load_dotenv(find_dotenv())


def main() -> None:
    # Configuration
    config = qwen3_1p7b_pretrain_config()

    # Unique Run ID
    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = "qwen3_1p7b"
    exp_name = f"{model_name}-pretrain"

    # Logging
    config.logger = LoggerConfig(
        log_interval=1,
        log_progress=True,
        log_throughput_to_tensorboard=True,
        tensorboard_dir=f"logs/tensorboard/{exp_name}",
        # tensorboard_dir=f"logs/tensorboard/{exp_name}/{timestamp}",
        wandb_project=f"megatron-bridge-{exp_name}",
        wandb_exp_name=f"{exp_name}",
        wandb_save_dir="logs/",
    )

    # Model Parallelism
    # config.model.tensor_model_parallel_size = 4
    # config.model.pipeline_model_parallel_size = 1
    # config.model.context_parallel_size = 1

    # Mixed Precision
    config.mixed_precision = "bf16_mixed"

    # Training Params
    # config.train.global_batch_size = 256
    config.train.micro_batch_size = 1

    # NOTE currently no evaluation is triggered. If you want to create an eval dataset 
    # enable the dataset split below and uncomment the eval lines
    # Split: 99% Training, 1% Validation, 0% Test
    # config.dataset.split = "999,1,0"
    # config.train.eval_iters = 20
    # config.train.eval_interval = 50  # Check halfway through

    # No evaluation is triggered
    config.train.eval_iters = 0
    config.train.eval_interval = config.train.train_iters + 1

    # Checkpointing
    config.checkpoint.async_save = True 
    config.checkpoint.save = "checkpoints/qwen3_1p7b"
    config.checkpoint.load = "checkpoints/qwen3_1p7b"
    config.checkpoint.save_interval = 500

    # Datasets
    # Use a single dataset path
    dataset_path = "/workspaces/SoofiTraining/data/fineweb_100B/tokenized/train_text_document"
    datasets = [dataset_path]

    config.dataset.blend = [datasets, None]


    config.to_yaml("qwen3_1p7b_recipe.yaml")
    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
