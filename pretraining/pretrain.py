from datetime import datetime

from dotenv import find_dotenv, load_dotenv
from megatron.bridge.recipes.llama import llama31_8b_pretrain_config
from megatron.bridge.training.config import LoggerConfig
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

load_dotenv(find_dotenv())


def main() -> None:
    # Configuration
    config = llama31_8b_pretrain_config()

    # Unique Run ID
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = "llama3.8b-pretrain"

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

    # Mixed Precision
    config.mixed_precision = "bf16_mixed"

    # Training Params
    config.train.train_iters = 50  # Reduced for quickstart
    config.train.global_batch_size = 4
    config.train.micro_batch_size = 1

    # Enable Evaluation (Critical for research/safety)
    # config.train.eval_iters = 10
    # config.train.eval_interval = 25  # Check halfway through
    # If no evaluation is desired
    config.train.eval_iters = 0
    config.train.eval_interval = config.train.train_iters + 1

    # LR Scheduler
    config.scheduler.lr_warmup_iters = 5
    config.scheduler.lr_decay_iters = 50

    # Checkpointing
    # Save checkpoints to a timestamped subdirectory to isolate runs
    base_checkpoint_dir = "checkpoints/llama3.8b"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # config.checkpoint.async_save = True 
    config.checkpoint.save = f"{base_checkpoint_dir}/{timestamp}"

    # FOR RESEARCH:
    # To START FRESH: Set load = None
    # To RESUME: Set load = "/path/to/previous/timestamp/folder"
    config.checkpoint.load = None

    # Datasets
    # Use a single dataset path
    dataset_path = "/data/fineweb_100B/tokenized/train_text_document"
    datasets = [dataset_path]

    config.dataset.blend = [datasets, None]

    # Split: 99% Training, 1% Validation, 0% Test
    # This ensures 'Eval Loss' is calculated on unseen data
    # config.dataset.split = "99,1,0"

    # Profiling (Optional)
    # When using NSys profiling, launch your training script with the NSys command wrapper:
    # nsys profile -s none -o <profile_filepath> -t cuda,nvtx --force-overwrite true --capture-range=cudaProfilerApi --capture-range-end=stop python <path_to_script>
    # check here for more details: https://docs.nvidia.com/nemo/megatron-bridge/latest/training/profiling.html
    config.profiling = ProfilingConfig(
        use_nsys_profiler=True,
        profile_step_start=1,
        profile_step_end=3,
        profile_ranks=[0, 1],  # Profile first two ranks
        record_shapes=False,   # Optional: record tensor shapes
    )

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
