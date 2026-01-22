from logging import config
import os
from dotenv import find_dotenv, load_dotenv

import torch.distributed as dist
from megatron.bridge.recipes.llama import llama31_8b_pretrain_config
from megatron.bridge.training.config import LoggerConfig
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

load_dotenv(find_dotenv())

# NOTE Pretraining run on 10B dataset for modalities paper.

def main() -> None:
    # Configuration
    tokenizer_path = "/tokenizer/meta-llama_Meta-Llama-3.1-8B/"
    model_name = "llama31_8b"
    exp_name = f"{model_name}-pretrain-megatron-bridge"

    config = llama31_8b_pretrain_config(
        hf_path=tokenizer_path, 
        tensor_model_parallel_size=4, 
        pipeline_model_parallel_size=1, 
        context_parallel_size=1, 
        seq_length=4096,
        sequence_parallel=True
        )
   
    # Logging
    config.logger = LoggerConfig(
        log_interval=1,
        log_progress=True,
        log_throughput_to_tensorboard=True,
        tensorboard_dir=f"logs/tensorboard/{exp_name}",
        wandb_project="convergence_bench2",
        wandb_entity="modalities",
        wandb_exp_name=f"{exp_name}",
        wandb_save_dir="logs/",
    )

    # Mixed Precision
    config.mixed_precision = "bf16_mixed"

    # Training Params
    # Global batch size of approx 1M tokens. 
    # config.train.global_batch_size = 256
    # config.train.train_iters = 10000

    # Global batch size of approx 4M tokens. 
    config.train.global_batch_size = 1024
    config.train.train_iters = 2311
    
    
    config.train.micro_batch_size = 1

    config.optimizer.lr = 6e-4
    config.optimizer.min_lr = 6e-5

    config.optimizer.weight_decay = 0.1
    config.optimizer.adam_beta1 = 0.9
    config.optimizer.adam_beta2 = 0.95

    # LR Scheduler
    config.scheduler.lr_warmup_iters = 46

    # No evaluation is triggered
    config.train.eval_iters = 0
    config.train.eval_interval = config.train.train_iters + 1

    # Checkpointing
    config.checkpoint.async_save = False # seems to break on Leonardo
    config.checkpoint.save = "/checkpoints/llama31_8b"
    config.checkpoint.save_interval = 500
    
    # Datasets
    # NOTE add your dataset path here. The dataset should be preprocessed and tokenized
    # The entry point on Leonardo is /data. 
    dataset_path = "/data/fineweb_10B/tokenized/train_text_document"
    datasets = [dataset_path]

    config.dataset.blend = [datasets, None]

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
