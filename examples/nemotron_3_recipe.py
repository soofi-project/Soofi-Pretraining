#!/usr/bin/env python3
# torchrun --nproc-per-node=4 /workspaces/distributed_training/examples/megatron-bridge/run_nemotron_3_nano.py
import os

from dotenv import find_dotenv, load_dotenv
from megatron.bridge.recipes.nemotronh.nemotron_3_nano import nemotron_3_nano_pretrain_config
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.config import LoggerConfig, MockGPTDatasetConfig
from megatron.bridge.training.comm_overlap import CommOverlapConfig

load_dotenv(find_dotenv())

def main() -> None:
    # 1. Load Configuration
    # Disable Overlap explicitly to avoid hangs with UB_SKIPMC=1
    overlap_cfg = CommOverlapConfig(
        tp_comm_overlap=False,
        overlap_p2p_comm=False,
        batch_p2p_comm=False,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
        overlap_moe_expert_parallel_comm=False,
    )

    # Disable DeepEP for Leonardo testing
    config = nemotron_3_nano_pretrain_config(
        enable_deepep=False, 
        comm_overlap_config=overlap_cfg
    )
    
    # PARALLELISM: 4 GPUs
    # config.model.tensor_model_parallel_size = 1
    # config.model.pipeline_model_parallel_size = 1
    # config.model.expert_model_parallel_size = 2 # EP=4 for 4 GPUs with TP=1
    # config.model.sequence_parallel = False

    # OVERRIDE MODEL SIZE FOR TESTING ON 4 GPUs
    # config.model.hidden_size = 512
    # config.model.mamba_state_dim = 128
    # config.model.ffn_hidden_size = 1024 
    # config.model.num_attention_heads = 16
    # config.model.mamba_num_heads = 16

    # MOE CONFIGURATION
    # config.model.num_moe_experts = 2
    # config.model.moe_ffn_hidden_size = 1024 # Reduced
    # config.model.moe_shared_expert_intermediate_size = 2048  # 1856 * 2 shared expert
    # config.model.moe_router_topk = 2
    
    # config.scheduler.lr_warmup_iters=10 

    # 2. Setup Training Params
    # config.train.train_iters = 50
    # config.train.global_batch_size = 4
    config.train.micro_batch_size = 1
    
    config.train.eval_iters = 0
    config.train.eval_interval = config.train.train_iters + 1

    config.logger = LoggerConfig(
        log_interval=1,
        log_progress=True,
        tensorboard_dir="logs/tensorboard",
        wandb_project="megatron-bridge-quickstart",
        wandb_exp_name="nemotron-3-nano-pretrain",
        wandb_save_dir="logs/",
    )

    # 3. Setup Checkpoints
    ckpt_dir = "checkpoints/nemotron-3-nano"
    config.checkpoint.save = ckpt_dir
    config.checkpoint.load = ckpt_dir

    # 5. Save Config and Start Training
    # config.to_yaml("nemotron_pretrain_config.yaml")

    pretrain(config=config, forward_step_func=forward_step)

if __name__ == "__main__":
    main()