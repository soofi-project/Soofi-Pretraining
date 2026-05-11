#!/usr/bin/env python3
"""
Nemotron-3 Super 100B Pretraining Recipe
"""
import os
from glob import glob

from megatron.bridge.recipes.nemotronh.nemotron_3_super import (
    nemotron_3_super_pretrain_config,
)
from megatron.bridge.training.config import (
    FaultToleranceConfig,
    InProcessRestartConfig,
    LoggerConfig,
    NVRxStragglerDetectionConfig,
    StragglerDetectionConfig,
    CommOverlapConfig,
)
from megatron.bridge.training.flex_dispatcher_backend import (
    apply_flex_dispatcher_backend,
    validate_flex_dispatcher_backend,
)
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.mixed_precision import (
    nemotron_3_super_bf16_with_nvfp4_mixed,
    bf16_with_mxfp8_mixed
)


def main() -> None:
    experiment_dir = "/results"

    config = nemotron_3_super_pretrain_config()

    # config.dist.distributed_timeout_minutes = 40

    # === Training ===
    config.train.micro_batch_size = 2

    config.train.global_batch_size = 3072
    # With config.model.seq_length=8192;
    # 8192 * 3072 = 25_165_824 tokens/step

    # 3T tokens in training dataset
    # 3_000_000_000_000 / 25_165_824 ≈ 119_209
    config.train.train_iters = 119_209
    config.train.eval_interval = 1000
    config.train.eval_iters = 4

    # === Parallelism ===
    # TP=2, PP=2, EP=8; VPP disabled (currently unsupported for SSM/Mamba)
    pp_degree = 2
    config.model.tensor_model_parallel_size = 2
    config.model.sequence_parallel = True
    config.model.virtual_pipeline_model_parallel_size = None
    config.model.pipeline_model_parallel_size = pp_degree
    config.model.expert_model_parallel_size = 8

    # === MoE Communication ===
    # Flex dispatcher with HybridEP backend for efficient All-to-All on H100/B200
    apply_flex_dispatcher_backend(config.model, "hybridep")
    validate_flex_dispatcher_backend(config.model)

    # === Precision ===
    # Nemotron Super BF16 with NVFP4 + Gradient Reduction in BF16
    # config.mixed_precision = nemotron_3_super_bf16_with_nvfp4_mixed()
    precision = "mxfp8"
    if precision == "nvfp4":
        config.mixed_precision = nemotron_3_super_bf16_with_nvfp4_mixed()
    elif precision == "mxfp8":
        config.mixed_precision = bf16_with_mxfp8_mixed()
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    config.mixed_precision.grad_reduce_in_fp32 = False
    config.ddp.grad_reduce_in_fp32 = False
    config.optimizer.use_precision_aware_optimizer = (
        True  # TE precision-aware optimizer states
    )

    # === Compute Optimizations ===
    # CUDA graphs for attention, Mamba, and MoE router/preprocessing stages
    config.model.cuda_graph_impl = "transformer_engine"
    config.model.cuda_graph_scope = ["attn", "mamba", "moe_router", "moe_preprocess"]
    config.model.moe_router_fusion = True  # fused router kernel
    config.model.apply_rope_fusion = True  # fused RoPE kernel
    config.model.cross_entropy_fusion_impl = "te"  # TE fused cross-entropy
    config.comm_overlap = CommOverlapConfig(
        tp_comm_overlap=False,
        overlap_param_gather_with_optimizer_step=False,  # requires VPP when True
    )

    config.model.recompute_granularity = "selective"
    config.model.recompute_modules = ["layernorm", "core_attn"]
    # config.model.recompute_modules = ["layernorm", "core_attn", "moe_act"]

    # === DDP ===
    # Keep runtime gradient health checks enabled while evaluating these runs.
    config.ddp.check_for_nan_in_grad = True
    config.ddp.check_for_large_grads = True

    # === LR Schedule ===
    # https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf
    # Trained on 25T tokens.
    # warmup 200B tokens → stable 80% at 4.5e-4 → decay 20% to 4.5e-6
    # 200B / 25T = 200e9 / 25e12 = 0.008 of training tokens
    # warmup tokens for 3T: 0.008 * 3T = 0.008 * 3e12 = 24e9
    # warmup iters: 24e9 / 25_165_824 ≈ 953.67 → 954
    config.scheduler.lr_warmup_iters = 954
    # WSD decay length: last 20% of training
    # 0.2 * 119_209 = 23,841.8 → 23,841
    config.scheduler.lr_wsd_decay_iters = 23_841

    # === Checkpointing ===
    checkpoint_dir = f"{experiment_dir}/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    config.checkpoint.save_interval = 500
    config.checkpoint.async_save = False

    # === Memory ===
    # Manual GC avoids Python GC jitter; interval > train_iters effectively disables mid-run GC
    config.train.manual_gc = True
    config.train.manual_gc_eval = 101
    config.train.manual_gc_interval = 101

    forced_load_balancing = False
    config.model.moe_router_force_load_balancing = forced_load_balancing


    # === Dataset ===
    datadir = "/data/pretraining/5T_annealing_ende/megatron"
    datasets = sorted(list(map(lambda x: x[:-4], glob(f"{datadir}/*.bin"))))[:20]
    config.dataset.blend = [datasets, None]
    # Test for a bit more than 100M tokens which is about 0.0005% of 20T tokens
    config.dataset.split = "99.9995,0.0005,0"

    dataset_cache_path = "/cache/dataset_indices"
    config.dataset.path_to_cache = dataset_cache_path

    # === Logging ===
    config.logger = LoggerConfig(
        log_interval=1,
        log_progress=True,
        log_throughput=True,
        log_throughput_to_tensorboard=True,
        log_params_norm=True,
        log_world_size_to_tensorboard=True,
        log_runtime_to_tensorboard=True,
        log_validation_ppl_to_tensorboard=True,
        timing_log_level=2,
        tensorboard_dir=f"{experiment_dir}/logs/tensorboard",
        wandb_entity="soofi-exchange",
        wandb_project="pretrain-nemotron-3-super-on-3T",
        wandb_exp_name=f"{os.getenv('SLURM_JOB_ID', '0')}_{os.getenv('SLURM_JOB_NUM_NODES', '0')}nodes_{pp_degree}pp_tp{config.model.tensor_model_parallel_size}_mbs2_precision_{precision}_cuda_graph_forced_load_balancing_{forced_load_balancing}",
        wandb_save_dir=f"{experiment_dir}/logs",
        throughput_window_size=10,
    )

    # TODO test additional optimization flags
    # config.model.moe_router_force_load_balancing = True
    # config.model.cuda_graph_impl = "transformer_engine"
    # config.model.cuda_graph_scope = ["mamba", "attn"]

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
    #     calc_relative_gpu_perf=True,
    #     stop_if_detected=False,
    #     enable_logging=True,
    # )

    # Store training configuration
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        config.to_yaml(f"{experiment_dir}/config.yaml")

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
