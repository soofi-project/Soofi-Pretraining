#!/usr/bin/env python3
from dotenv import load_dotenv
load_dotenv("/workspaces/distributed_training/.env")

from megatron.bridge.recipes.llama import llama32_1b_pretrain_config
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.config import LoggerConfig

def main() -> None:
    # 1. Load Configuration
    config = llama32_1b_pretrain_config()
    config.model.tensor_model_parallel_size = 2
    config.model.pipeline_model_parallel_size = 1
    config.model.seq_length = 128

    # 2. Setup Training Params
    config.train.train_iters = 50
    config.scheduler.lr_warmup_iters = 2
    config.train.global_batch_size = 4
    config.train.micro_batch_size = 1
    # If you do not want to run evaluation during this quickstart, set eval iters and interval to 0
    config.train.eval_iters = 0
    config.train.eval_interval = config.train.train_iters + 1

    config.logger = LoggerConfig(
        log_interval=1,
        log_progress=True,
        tensorboard_dir="logs/tensorboard",
        wandb_project="megatron-bridge-quickstart",
        wandb_exp_name="llama3.2-1b-pretrain",
        wandb_save_dir="logs/",
    )

    # 3. Setup Checkpoints
    ckpt_dir = "/workspaces/distributed_training/checkpoints/llama3.2-1b"
    config.checkpoint.save = ckpt_dir
    config.checkpoint.load = ckpt_dir

    # 4. Setup Dataset
    data_path_1 = "/workspaces/distributed_training/data/fineweb_10B/tokenized/train_text_document"
    data_path_2 = "/workspaces/distributed_training/data/fineweb_10B/tokenized/train_text_document"
    
    # Blend format: [[list_of_paths], [list_of_weights]]
    # If weights are None, they are inferred from dataset sizes.
    config.dataset.blend = [[data_path_1, data_path_2], None]
    
    config.dataset.split = "100,0,0"
    config.dataset.blend_per_split = None
    config.dataset.sequence_length = config.model.seq_length

    # 5. Save Config and Start Training
    config.to_yaml("quickstart_pretrain_config.yaml")
    pretrain(config=config, forward_step_func=forward_step)

if __name__ == "__main__":
    main()
