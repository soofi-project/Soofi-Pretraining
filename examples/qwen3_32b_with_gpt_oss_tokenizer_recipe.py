from dotenv import find_dotenv, load_dotenv
from megatron.bridge.recipes.qwen import qwen3_32b_pretrain_config
from megatron.bridge.training.config import LoggerConfig
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

load_dotenv(find_dotenv())

# NOTE You can use this space to specify what this experiment is about. This file will be copied into the experiment folder.


def main() -> None:
    # Configuration
    # TODO: Need to adapt config for GPT-OSS tokenizer, e.g. via src/utilities/checkpoint_init.py
    model_path = "Qwen/Qwen3-32B"
    tokenizer_path = "openai/gpt-oss-120b"
    config = qwen3_32b_pretrain_config(hf_path=model_path)

    model_name = "qwen3_32b"
    exp_name = f"{model_name}-pretrain"

    # Logging
    config.logger = LoggerConfig(
        log_interval=50,
        log_progress=True,
        log_throughput_to_tensorboard=True,
        tensorboard_dir=f"logs/tensorboard/{exp_name}",
        wandb_project=f"megatron-bridge-{exp_name}",
        wandb_exp_name=f"{exp_name}",
        wandb_save_dir="logs/",
    )

    # Model Parallelism
    config.model.tensor_model_parallel_size = 4
    config.model.pipeline_model_parallel_size = 1
    config.model.context_parallel_size = 1
    config.model.sequence_parallel = True

    # Mixed Precision
    config.mixed_precision = "bf16_mixed"

    # Training Params
    # Global batch size of approx 1M tokens.
    config.train.global_batch_size = 256
    # With 4 nodes, 4 GPUs per node, the max mbs is 1 to fit comfortably into memory.
    # mbs 1: 40Gb, mbs 2: 62Gb
    config.train.micro_batch_size = 1

    # NOTE currently no evaluation is triggered. If you want to create an eval dataset
    # enable the dataset split below and uncomment the eval lines
    # Split: 99.9% Training, 0.1% Validation, 0% Test
    # config.dataset.split = "999,1,0"
    # config.train.eval_iters = 20
    # config.train.eval_interval = 50  # Check halfway through

    # No evaluation is triggered
    config.train.eval_iters = 0
    config.train.eval_interval = config.train.train_iters + 1

    # Checkpointing
    config.checkpoint.async_save = True
    config.checkpoint.save = f"checkpoints/{model_name}"
    config.checkpoint.save_interval = 500

    config.tokenizer.tokenizer_model = tokenizer_path

    # Datasets
    # NOTE add your dataset path here. The dataset should be preprocessed and tokenized
    # The entry point on Leonardo is /data.
    dataset_path = "/data/fineweb_100B/tokenized/train_text_document"
    datasets = [dataset_path]

    config.dataset.blend = [datasets, None]

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
