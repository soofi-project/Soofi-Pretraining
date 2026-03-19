#!/usr/bin/env python3
"""
Nemotron-3 Nano 100B Pretraining Recipe
"""
import argparse
import os
import sys
from enum import Enum
from glob import glob

from megatron.bridge.recipes.nemotronh import nemotron_3_nano_pretrain_config
from megatron.bridge.training.config import (
    FaultToleranceConfig,
    InProcessRestartConfig,
    LoggerConfig,
    NVRxStragglerDetectionConfig,
    StragglerDetectionConfig,
)
from megatron.bridge.training.flex_dispatcher_backend import (
    apply_flex_dispatcher_backend,
    validate_flex_dispatcher_backend,
)
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain


class EPType(Enum):
    A2A = "A2A"
    DEEPEP = "DEEPEP"
    HYBRIDEP = "HYBRIDEP"


def main(ep_type: EPType, use_mock_data: bool) -> None:
    experiment_dir = "/results"

    config = nemotron_3_nano_pretrain_config(
        # tensor_model_parallel_size=4, # default 4
        # pipeline_model_parallel_size=1,
        # context_parallel_size=1, # default
        enable_deepep=ep_type == EPType.DEEPEP,  # default True
        # enable_deepep=True,  # default True
        # expert_tensor_parallelism=1, # default
        # expert_model_parallelism=8, # default 8
    )

    if ep_type == EPType.HYBRIDEP:
        apply_flex_dispatcher_backend(config.model, "hybridep")
        validate_flex_dispatcher_backend(config.model)

    # TODO set to reasonable value on B200
    config.train.micro_batch_size = 8

    config.train.global_batch_size = 3072
    # With config.model.seq_length=8192;
    # 8192 * 3072 = 25,165,824 tokens/step

    # 3T tokens in training dataset
    # 3,000,000,000,000 / 25,178,112 ≈ 119,152 # FIXME: different value than above, need to check
    config.train.train_iters = 119_152
    config.train.eval_interval = 1000
    config.train.eval_iters = 4

    config.train.exit_interval = 100

    # === LR Schedule ===
    # Paper (arXiv:2512.20848): Trained on 25T tokens.
    # warmup 8B tokens → stable 80% at 1e-3 → decay 20% to 1e-5
    config.scheduler.lr_decay_style = "WSD" # default in bridge is "cosine" 
    # 8B / 25T = 8e9 / 25e12 = 0.00032 of training tokens
    # warmup tokens for 3T: 0.00032 * 3T = 0.00032 * 3e12 = 9.6e8
    # warmup iters: 9.6e8 / 25,178,112 ≈ 38.13 → 38
    config.scheduler.lr_warmup_iters = 38
    # WSD decay length: last 20% of training
    # 0.2 * 119,152 = 23,830.4 → 23,830
    config.scheduler.lr_wsd_decay_iters = 23_830

    # See paper (arXiv:2512.20848) Sec 2.4. Hyperparameters
    # config.optimizer.lr = 1e-3  # default in bridge is 1.6e-3
    # config.optimizer.min_lr = 1e-5  # default in bridge is 1.6e-5

    # === Logging ===
    config.logger = LoggerConfig(
        log_interval=1,
        timing_log_level=2,  # TODO set back to 0 when not required for debugging anymore
        log_progress=True,
        log_throughput=True,
        log_params_norm=True,
        tensorboard_dir=f"{experiment_dir}/logs/tensorboard",
        log_throughput_to_tensorboard=True,
        wandb_entity="soofi-exchange",
        wandb_project="tests_for_pretraining_nemotron-3-nano",
        wandb_exp_name=f"{os.getenv("SLURM_JOB_ID", "0")}_pretrain-on-3T",
        wandb_save_dir=f"{experiment_dir}/logs",
    )

    # === Checkpointing ===
    checkpoint_dir = f"{experiment_dir}/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    config.checkpoint.save_interval = 1000

    # === Dataset ===
    if not use_mock_data:
        datadir = "/data/otc-prod-bucket/preprocessing/preprocessed/Nemotron-CC/tokenized/megatron"
        datasets = list(map(lambda x: x[:-4], glob(f"{datadir}/*.bin")))
        config.dataset.blend = [datasets, None]
        # Test for a bit more than 100M tokens which is about 0.003333% of 3T tokens
        config.dataset.split = "99.996,0.004,0"

    # dataset_cache_path = "/cache/dataset_indice/nemotron-3-nano_on_3T"
    # config.dataset.path_to_cache = dataset_cache_path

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
    parser = argparse.ArgumentParser(description="Nemotron-3 Nano pretraining")
    parser.add_argument(
        "--ep_type",
        choices=[e.value for e in EPType],
        type=str.upper,
        default=EPType.HYBRIDEP.value,
        # nargs="?",
        help="EP_TYPE",
    )
    parser.add_argument(
        "--use_mock_data",
        action="store_true",
        default=False,
        help="Use mock data",
    )
    args = parser.parse_args()

    ep_type = EPType(args.ep_type)
    use_mock_data = args.use_mock_data
    main(ep_type, use_mock_data=use_mock_data)
