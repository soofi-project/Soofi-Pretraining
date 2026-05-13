#!/usr/bin/env python3
"""
Convert a single Megatron checkpoint iteration to Hugging Face format on a single
8-GPU node using a multi-rank Megatron Bridge load/save workflow.

This script is intended for checkpoints that cannot be exported with
`AutoBridge.export_ckpt()` because they require model parallelism during model
construction, such as Nemotron 3 Nano with flex MoE dispatch.
"""

import argparse
import os
from pathlib import Path
from typing import Any, TypedDict, cast

import torch
import yaml
from megatron.bridge import AutoBridge
from megatron.bridge.models.decorators import torchrun_main


class SourceParallelismConfig(TypedDict):
    tensor_model_parallel_size: int
    pipeline_model_parallel_size: int
    context_parallel_size: int
    expert_model_parallel_size: int
    expert_tensor_parallel_size: int
    moe_token_dispatcher_type: str | None
    moe_flex_dispatcher_backend: str | None
    sequence_parallel: bool


class RuntimeParallelismConfig(TypedDict):
    tensor_model_parallel_size: int
    pipeline_model_parallel_size: int
    context_parallel_size: int
    expert_model_parallel_size: int
    expert_tensor_parallel_size: int
    sequence_parallel: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert one Megatron checkpoint iteration to Hugging Face format on a single multi-GPU node."
    )
    parser.add_argument(
        "input_path",
        help="Checkpoint root containing iter_<iteration> directories, or a direct checkpoint directory when --checkpoint-dir is set.",
    )
    parser.add_argument(
        "output_path",
        help="Output root where the converted checkpoint will be written, or the direct export directory when --checkpoint-dir is set.",
    )
    parser.add_argument("iteration", nargs="?", type=int, help="Iteration number to convert.")
    parser.add_argument(
        "--checkpoint-dir",
        action="store_true",
        help="Treat input_path as the checkpoint directory and output_path as the final export directory.",
    )
    parser.add_argument(
        "--hf-model-id",
        default=os.environ.get("HF_MODEL_ID"),
        help="HF model id or local HF model path used to initialize AutoBridge.",
    )
    parser.add_argument("--strict", action="store_true", help="Pass strict=True to HF export.")
    parser.add_argument("--tp", type=int, help="Override tensor parallel size.")
    parser.add_argument("--pp", type=int, default=1, help="Override pipeline parallel size.")
    parser.add_argument("--cp", type=int, default=1, help="Override context parallel size.")
    parser.add_argument("--ep", type=int, help="Override expert parallel size.")
    parser.add_argument("--etp", type=int, help="Override expert tensor parallel size.")
    parser.add_argument(
        "--sequence-parallel",
        choices=("auto", "true", "false"),
        default="auto",
        help="Override sequence parallel mode.",
    )
    args = parser.parse_args()

    if args.checkpoint_dir:
        if args.iteration is not None:
            parser.error("iteration must not be provided when --checkpoint-dir is set.")
    elif args.iteration is None:
        parser.error("iteration is required unless --checkpoint-dir is set.")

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


def load_source_parallelism_config(checkpoint_dir: Path) -> SourceParallelismConfig:
    run_config_path = checkpoint_dir / "run_config.yaml"
    if not run_config_path.is_file():
        raise SystemExit(f"Checkpoint run config not found: {run_config_path}")

    with run_config_path.open("r", encoding="utf-8") as handle:
        run_config = cast(dict[str, Any] | None, yaml.safe_load(handle))

    if not isinstance(run_config, dict):
        raise SystemExit(f"Unexpected YAML structure in: {run_config_path}")

    model_config_raw = run_config.get("model", {})
    if not isinstance(model_config_raw, dict):
        raise SystemExit(f"Missing model config in: {run_config_path}")

    model_config = cast(dict[str, Any], model_config_raw)

    return {
        "tensor_model_parallel_size": get_int_config_value(model_config, "tensor_model_parallel_size"),
        "pipeline_model_parallel_size": get_int_config_value(model_config, "pipeline_model_parallel_size"),
        "context_parallel_size": get_int_config_value(model_config, "context_parallel_size"),
        "expert_model_parallel_size": get_int_config_value(model_config, "expert_model_parallel_size"),
        "expert_tensor_parallel_size": get_int_config_value(model_config, "expert_tensor_parallel_size"),
        "moe_token_dispatcher_type": get_optional_str_config_value(model_config, "moe_token_dispatcher_type"),
        "moe_flex_dispatcher_backend": get_optional_str_config_value(model_config, "moe_flex_dispatcher_backend"),
        "sequence_parallel": bool(model_config.get("sequence_parallel", False)),
    }


def infer_runtime_parallelism(
    source_config: SourceParallelismConfig,
    world_size: int,
    args: argparse.Namespace,
) -> RuntimeParallelismConfig:
    if world_size < 2:
        raise SystemExit("This script requires a distributed launch with WORLD_SIZE >= 2.")

    if args.tp is not None or args.ep is not None or args.etp is not None:
        tp = args.tp or 1
        ep = args.ep or 1
        etp = args.etp or 1
    else:
        original_tp = source_config["tensor_model_parallel_size"]
        original_ep = source_config["expert_model_parallel_size"]
        original_etp = source_config["expert_tensor_parallel_size"]

        candidates: list[RuntimeParallelismConfig] = []
        max_ep = min(original_ep, world_size)
        for ep in range(max_ep, 0, -1):
            if original_ep % ep != 0 or world_size % ep != 0:
                continue

            tp = world_size // ep
            if original_tp % tp != 0:
                continue

            etp = min(original_etp, tp)
            if etp <= 0 or tp % etp != 0:
                continue

            sequence_parallel = source_config["sequence_parallel"] and tp > 1
            candidates.append(
                {
                    "tensor_model_parallel_size": tp,
                    "pipeline_model_parallel_size": args.pp,
                    "context_parallel_size": args.cp,
                    "expert_model_parallel_size": ep,
                    "expert_tensor_parallel_size": etp,
                    "sequence_parallel": sequence_parallel,
                }
            )

        if not candidates:
            raise SystemExit(
                f"Could not infer a valid single-node parallel layout for world size {world_size} "
                f"from checkpoint TP={original_tp}, EP={original_ep}, ETP={original_etp}. "
                "Pass --tp/--ep/--etp explicitly."
            )

        tp = candidates[0]["tensor_model_parallel_size"]
        ep = candidates[0]["expert_model_parallel_size"]
        etp = candidates[0]["expert_tensor_parallel_size"]

    if args.sequence_parallel == "true":
        sequence_parallel = True
    elif args.sequence_parallel == "false":
        sequence_parallel = False
    else:
        sequence_parallel = source_config["sequence_parallel"] and tp > 1

    runtime_config: RuntimeParallelismConfig = {
        "tensor_model_parallel_size": tp,
        "pipeline_model_parallel_size": args.pp,
        "context_parallel_size": args.cp,
        "expert_model_parallel_size": ep,
        "expert_tensor_parallel_size": etp,
        "sequence_parallel": sequence_parallel,
    }

    model_parallel_world_size = (
        runtime_config["tensor_model_parallel_size"]
        * runtime_config["pipeline_model_parallel_size"]
        * runtime_config["context_parallel_size"]
        * runtime_config["expert_model_parallel_size"]
    )
    if model_parallel_world_size != world_size:
        raise SystemExit(
            f"Invalid runtime layout: TP={runtime_config['tensor_model_parallel_size']} "
            f"PP={runtime_config['pipeline_model_parallel_size']} "
            f"CP={runtime_config['context_parallel_size']} "
            f"EP={runtime_config['expert_model_parallel_size']} => {model_parallel_world_size} ranks, "
            f"but WORLD_SIZE={world_size}."
        )

    if runtime_config["tensor_model_parallel_size"] * runtime_config["expert_model_parallel_size"] <= 1:
        raise SystemExit("Runtime TP*EP must be > 1 for flex MoE dispatcher checkpoints.")

    return runtime_config


@torchrun_main
def run_conversion(args: argparse.Namespace) -> None:
    if args.checkpoint_dir:
        checkpoint_dir = Path(args.input_path)
        export_dir = Path(args.output_path)
    else:
        checkpoint_dir = Path(args.input_path) / iteration_dir_name(args.iteration)
        export_dir = Path(args.output_path) / iteration_dir_name(args.iteration)

    if not checkpoint_dir.is_dir():
        raise SystemExit(f"Checkpoint directory not found: {checkpoint_dir}")

    source_config = load_source_parallelism_config(checkpoint_dir)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    runtime_config = infer_runtime_parallelism(source_config, world_size, args)

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        export_dir.mkdir(parents=True, exist_ok=True)
        print(f"Checkpoint directory: {checkpoint_dir}")
        print(f"Export directory:     {export_dir}")
        print(f"HF model id:          {args.hf_model_id}")
        print(
            "Runtime parallelism: "
            f"TP={runtime_config['tensor_model_parallel_size']} "
            f"PP={runtime_config['pipeline_model_parallel_size']} "
            f"CP={runtime_config['context_parallel_size']} "
            f"EP={runtime_config['expert_model_parallel_size']} "
            f"ETP={runtime_config['expert_tensor_parallel_size']} "
            f"SP={runtime_config['sequence_parallel']}"
        )

    bridge = AutoBridge.from_hf_pretrained(
        args.hf_model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    model_provider = bridge.to_megatron_provider(load_weights=False)
    model_provider.tensor_model_parallel_size = runtime_config["tensor_model_parallel_size"]
    model_provider.pipeline_model_parallel_size = runtime_config["pipeline_model_parallel_size"]
    model_provider.context_parallel_size = runtime_config["context_parallel_size"]
    model_provider.expert_model_parallel_size = runtime_config["expert_model_parallel_size"]
    model_provider.expert_tensor_parallel_size = runtime_config["expert_tensor_parallel_size"]
    model_provider.sequence_parallel = runtime_config["sequence_parallel"]
    model_provider.pipeline_dtype = torch.bfloat16
    model_provider.params_dtype = torch.bfloat16
    model_provider.finalize()
    model_provider.initialize_model_parallel(seed=0)

    megatron_model = bridge.load_megatron_model(
        str(checkpoint_dir),
        mp_overrides={
            "tensor_model_parallel_size": runtime_config["tensor_model_parallel_size"],
            "pipeline_model_parallel_size": runtime_config["pipeline_model_parallel_size"],
            "context_parallel_size": runtime_config["context_parallel_size"],
            "expert_model_parallel_size": runtime_config["expert_model_parallel_size"],
            "expert_tensor_parallel_size": runtime_config["expert_tensor_parallel_size"],
            "sequence_parallel": runtime_config["sequence_parallel"],
            "pipeline_dtype": torch.bfloat16,
            "params_dtype": torch.bfloat16,
        },
        wrap_with_ddp=False,
    )
    megatron_model = [module.cuda() for module in megatron_model]

    bridge.save_hf_pretrained(megatron_model, str(export_dir), strict=args.strict)

    if rank == 0:
        print(f"Conversion complete: {export_dir}")


def main() -> None:
    args = parse_args()
    run_conversion(args)


if __name__ == "__main__":
    main()
