#!/usr/bin/env python3
"""
Nemotron-3 Nano 100B Pretraining Recipe
"""
from glob import glob
import os

from megatron.bridge.recipes.nemotronh import nemotron_3_nano_pretrain_config
from megatron.bridge.training.config import (
    FaultToleranceConfig,
    InProcessRestartConfig,
    LoggerConfig,
    NVRxStragglerDetectionConfig,
    StragglerDetectionConfig,
)
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain


def main() -> None:
    experiment_dir = "/results"

    # Disable DeepEP for Leonardo testing
    config = nemotron_3_nano_pretrain_config(
        tensor_model_parallel_size=2, # default 4
        pipeline_model_parallel_size=1,
        context_parallelism=1, # default 
        enable_deepep=False, # default True
        expert_tensor_parallelism=1, # default
        expert_model_parallelism=2, # default 8
    )
    # With config.model.seq_length=8192;
    # 8192 * 3072 = 25,165,824 tokens/step
    config.train.global_batch_size = 3072
    # 3T tokens in training dataset
    # 3,000,000,000,000 / 25,178,112 ≈ 119,152
    config.train.train_iters = 119_152
    # TODO set to reasonable value on B200
    config.train.micro_batch_size = 1

    # === LR Schedule ===
    # Paper (arXiv:2512.20848): warmup 8.4B tokens → stable 80% → decay 20% to 1e-5
    # lr_warmup_iters=333 already matches (333 * 3072 * 8192 ≈ 8.4B tokens at full GBS/seqlen)
    # Decay phase = 20% of default train_iters (39735) ≈ 7947 iters
    config.scheduler.lr_decay_style = "WSD"
    config.scheduler.lr_wsd_decay_style = (
        "cosine"  # paper unspecified; cosine is smooth
    )
    # TODO set correct values once actual token count is known
    config.scheduler.lr_warmup_iters = 160  # ~2% of training
    config.scheduler.lr_wsd_decay_iters = 7947
    config.optimizer.lr = 1e-3  # paper: max LR
    config.optimizer.min_lr = 1e-5  # paper: min LR

    # === Logging ===
    config.logger = LoggerConfig(
        log_interval=10,
        log_progress=True,
        tensorboard_dir=f"{experiment_dir}/logs/tensorboard",
        log_throughput_to_tensorboard=True,
        wandb_project="pretrain-nemotron-3",
        wandb_exp_name="nemotron_3_nano-pretrain",
        wandb_save_dir=f"{experiment_dir}/logs",
    )

    # === Checkpointing ===
    checkpoint_dir = f"{experiment_dir}/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    config.checkpoint.save_interval = 100

    # === Dataset ===
    # option 1 - glob pattern:
    datadir = "todo"
    datasets = list(map(lambda x: x[:-4], glob(f"{datadir}/*.bin")))
    # option 2 - explicit path(s):
    dataset_path = "/data/fineweb_100B/tokenized/train_text_document"  # TODO: update with actual path
    datasets = [dataset_path]
    config.dataset.blend = [datasets, None]

    # === Resilience Configuration ===
    # config.inprocess_restart = InProcessRestartConfig(
    #     enabled=True,
    #     active_world_size=int(os.getenv("WORLD_SIZE", "128")),
    #     soft_timeout=60.0,
    #     hard_timeout=90.0,
    #     empty_cuda_cache=True,
    #     monitor_process_logdir=f"{experiment_dir}/monitor_logs/",
    # )

    # config.ft = FaultToleranceConfig(
    #     enable_ft_package=True,
    #     calc_ft_timeouts=True,
    # )

    # config.straggler = StragglerDetectionConfig(
    #     log_straggler=True,
    #     straggler_minmax_count=1,
    #     enable_straggler_on_startup=True,
    # )

    # config.nvrx_straggler = NVRxStragglerDetectionConfig(
    #     enabled=True,
    #     report_time_interval=300.0,
    #     calc_relative_gpu_perf=True,
    #     gpu_relative_perf_threshold=0.7,
    #     stop_if_detected=False,
    #     enable_logging=True,
    # )

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
