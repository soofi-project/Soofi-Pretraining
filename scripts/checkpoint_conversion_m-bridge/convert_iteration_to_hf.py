#!/usr/bin/env python3
"""
Convert a single Megatron checkpoint iteration to Hugging Face format.

This script expects a checkpoint root that contains directories like
`iter_0004000`, and an output root where exports will be written to
`iter_0004000`.
"""

import argparse
import os
from pathlib import Path
from typing import Any, TypedDict, cast

import yaml
from megatron.bridge import AutoBridge


class ParallelismConfig(TypedDict):
    tensor_model_parallel_size: int
    pipeline_model_parallel_size: int
    context_parallel_size: int
    expert_model_parallel_size: int
    expert_tensor_parallel_size: int
    moe_token_dispatcher_type: str | None
    moe_flex_dispatcher_backend: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert one Megatron checkpoint iteration to Huggingface format."
    )
    parser.add_argument(
        "input_path",
        help="Checkpoint root containing iter_<iteration> directories.",
    )
    parser.add_argument(
        "output_path",
        help="Output root where the converted checkpoint will be written.",
    )
    parser.add_argument(
        "iteration",
        type=int,
        help="Iteration number to convert.",
    )
    parser.add_argument(
        "--hf-model-id",
        default=os.environ.get("HF_MODEL_ID"),
        help="HF model id or local HF model path used to initialize AutoBridge.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Pass strict=True to AutoBridge.export_ckpt().",
    )
    args = parser.parse_args()

    if not args.hf_model_id:
        parser.error("--hf-model-id is required unless HF_MODEL_ID is set.")

    return args


def iteration_dir_name(iteration: int) -> str:
    return f"iter_{iteration:07d}"


def get_int_config_value(config: dict[str, Any], key: str, default: int = 1) -> int:
    value = config.get(key, default)
    return int(value or default)


def get_optional_str_config_value(config: dict[str, Any], key: str) -> str | None:
    value = config.get(key)
    return value if isinstance(value, str) else None


def load_parallelism_config(checkpoint_dir: Path) -> ParallelismConfig | None:
    run_config_path = checkpoint_dir / "run_config.yaml"
    if not run_config_path.is_file():
        return None

    with run_config_path.open("r", encoding="utf-8") as handle:
        run_config = cast(dict[str, Any] | None, yaml.safe_load(handle))

    if not isinstance(run_config, dict):
        return None

    model_config_raw = run_config.get("model", {})
    if not isinstance(model_config_raw, dict):
        return None

    model_config = cast(dict[str, Any], model_config_raw)

    return {
        "tensor_model_parallel_size": get_int_config_value(model_config, "tensor_model_parallel_size"),
        "pipeline_model_parallel_size": get_int_config_value(model_config, "pipeline_model_parallel_size"),
        "context_parallel_size": get_int_config_value(model_config, "context_parallel_size"),
        "expert_model_parallel_size": get_int_config_value(model_config, "expert_model_parallel_size"),
        "expert_tensor_parallel_size": get_int_config_value(model_config, "expert_tensor_parallel_size"),
        "moe_token_dispatcher_type": get_optional_str_config_value(model_config, "moe_token_dispatcher_type"),
        "moe_flex_dispatcher_backend": get_optional_str_config_value(model_config, "moe_flex_dispatcher_backend"),
    }


def validate_export_mode(checkpoint_dir: Path) -> None:
    parallelism_config = load_parallelism_config(checkpoint_dir)
    if parallelism_config is None:
        return

    tensor_parallel_size = parallelism_config["tensor_model_parallel_size"]
    expert_parallel_size = parallelism_config["expert_model_parallel_size"]
    dispatcher_type = parallelism_config["moe_token_dispatcher_type"]

    if dispatcher_type != "flex" or tensor_parallel_size * expert_parallel_size <= 1:
        return

    required_world_size = (
        tensor_parallel_size
        * parallelism_config["pipeline_model_parallel_size"]
        * parallelism_config["context_parallel_size"]
        * expert_parallel_size
    )

    raise SystemExit(
        "This checkpoint uses Megatron flex MoE dispatch with "
        f"TP={tensor_parallel_size} and EP={expert_parallel_size}. "
        "`AutoBridge.export_ckpt()` cannot convert it because that convenience path "
        "always creates a temporary distributed context with world_size=1. "
        f"Use a manual multi-rank Bridge conversion launched with at least {required_world_size} ranks "
        "and matching model-parallel overrides instead."
    )


def main() -> None:
    args = parse_args()

    checkpoint_dir = Path(args.input_path) / iteration_dir_name(args.iteration)
    export_dir = Path(args.output_path) / iteration_dir_name(args.iteration)

    if not checkpoint_dir.is_dir():
        raise SystemExit(f"Checkpoint directory not found: {checkpoint_dir}")

    validate_export_mode(checkpoint_dir)

    export_dir.mkdir(parents=True, exist_ok=True)

    print(f"Checkpoint directory: {checkpoint_dir}")
    print(f"Export directory:     {export_dir}")
    print(f"HF model id:          {args.hf_model_id}")

    bridge = AutoBridge.from_hf_pretrained(
        args.hf_model_id,
        trust_remote_code=True,
    )
    bridge.export_ckpt(str(checkpoint_dir), str(export_dir), strict=args.strict)

    print(f"Conversion complete: {export_dir}")


if __name__ == "__main__":
    main()
