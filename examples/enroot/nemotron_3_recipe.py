#!/usr/bin/env python3
from megatron.bridge.recipes.nemotronh import nemotron_3_nano_pretrain_config
from megatron.bridge.training.config import LoggerConfig
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain


def main() -> None:

    # Run once with deepep enabled 
    # and once without. see flag below
    config = nemotron_3_nano_pretrain_config(
        enable_deepep=True, 
    )

    # === Logging ===
    config.logger = LoggerConfig(
        log_interval=1,
        log_progress=True,
        log_throughput_to_tensorboard=True,
    )

    config.model.moe_per_layer_logging = True

    checkpoint_dir = "/resuls/checkpoints"
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.save_interval = 20

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
