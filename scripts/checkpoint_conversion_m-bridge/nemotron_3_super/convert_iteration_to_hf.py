#!/usr/bin/env python3
"""
Convert a single Megatron checkpoint iteration to Hugging Face format on a single
8-GPU node using a multi-rank Megatron Bridge load/save workflow.

This script is intended for checkpoints that cannot be exported with
`AutoBridge.export_ckpt()` because they require model parallelism during model
construction, such as Nemotron 3 Super with flex MoE dispatch.
"""

import argparse
import os
from pathlib import Path
from typing import Any, TypedDict, cast

import torch
import yaml
from megatron.bridge import AutoBridge
from megatron.bridge.models.decorators import torchrun_main


def apply_runtime_bridge_patches() -> None:
    from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
    from megatron.bridge.models.conversion.param_mapping import AutoMapping, MegatronParamMapping
    from megatron.bridge.models.nemotronh.nemotron_h_bridge import _MTPFlatteningMapping
    from megatron.core import parallel_state
    from megatron.core.utils import unwrap_model

    if getattr(MegatronMappingRegistry, "_soofi_mtp_norm_alias_patch", False):
        return

    original_add_separate_layernorm_mappings = MegatronMappingRegistry._add_separate_layernorm_mappings
    original_broadcast_from_pp_rank = MegatronParamMapping.broadcast_from_pp_rank

    def patched_add_separate_layernorm_mappings(self: MegatronMappingRegistry) -> None:
        original_mappings = list(self.mappings)
        existing_names = {mapping.megatron_param for mapping in self.mappings}
        extra_mappings = []

        for mapping in original_mappings:
            for old_name, new_name in self._SEPARATE_LAYERNORM_REWRITES:
                if not mapping.megatron_param.endswith(f"*.{old_name}"):
                    continue

                new_megatron_param = mapping.megatron_param[: -len(old_name)] + new_name
                if new_megatron_param in existing_names:
                    break

                if isinstance(mapping, AutoMapping):
                    new_mapping = AutoMapping(new_megatron_param, mapping.hf_param, mapping.permute_dims)
                elif isinstance(mapping, _MTPFlatteningMapping):
                    new_mapping = _MTPFlatteningMapping(
                        megatron_param=new_megatron_param,
                        hf_param=mapping.hf_param,
                        mtp_layers_per_block=mapping._mtp_layers_per_block,
                        inner_override=mapping._inner_override,
                    )
                else:
                    break

                extra_mappings.append(new_mapping)
                existing_names.add(new_megatron_param)
                break

        if extra_mappings:
            self.mappings.extend(extra_mappings)

    def chunk_has_mtp_process(module: Any) -> bool:
        seen: set[int] = set()
        pending = [module]
        while pending:
            current = pending.pop()
            if current is None:
                continue

            current_id = id(current)
            if current_id in seen:
                continue
            seen.add(current_id)

            if bool(getattr(current, "mtp_process", False)):
                return True

            for attribute_name in ("module", "language_model", "decoder", "model"):
                nested = getattr(current, attribute_name, None)
                if nested is not None:
                    pending.append(nested)

        return False

    def patched_should_skip_mtp_duplicate_embedding_export(
        self: MegatronModelBridge,
        task: Any,
        megatron_model: list[Any],
    ) -> bool:
        if task.vp_stage is None or not 0 <= task.vp_stage < len(megatron_model):
            return False

        if not task.global_param_name.endswith("embedding.word_embeddings.weight"):
            return False

        if (task.pp_rank or 0) == 0:
            return False

        model_chunk = unwrap_model(megatron_model[task.vp_stage])
        model_config = getattr(model_chunk, "config", None)
        if getattr(model_config, "pipeline_model_parallel_size", 1) <= 1:
            return False

        return chunk_has_mtp_process(model_chunk)

    def patched_broadcast_from_pp_rank(
        self: MegatronParamMapping,
        tensor: torch.Tensor | None,
        cache_key: str | None = None,
    ) -> torch.Tensor | None:
        if cache_key in {"backbone.embeddings.weight", "model.embed_tokens.weight"}:
            if parallel_state.get_pipeline_model_parallel_rank() != 0:
                tensor = None

        return original_broadcast_from_pp_rank(self, tensor, cache_key=cache_key)

    MegatronMappingRegistry._add_separate_layernorm_mappings = patched_add_separate_layernorm_mappings
    MegatronMappingRegistry._soofi_mtp_norm_alias_patch = True
    MegatronModelBridge._should_skip_mtp_duplicate_embedding_export = patched_should_skip_mtp_duplicate_embedding_export
    MegatronParamMapping.broadcast_from_pp_rank = patched_broadcast_from_pp_rank


def install_nemotron3_super_provider_alias(provider_class: type[Any]) -> None:
    """Make older checkpoint configs load in containers that dropped this alias."""
    import megatron.bridge.models.nemotronh.nemotron_h_provider as nemotron_h_provider

    if not hasattr(nemotron_h_provider, "Nemotron3SuperProvider"):
        nemotron_h_provider.Nemotron3SuperProvider = provider_class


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
    parser.add_argument("input_path", help="Checkpoint root containing iter_<iteration> directories.")
    parser.add_argument("output_path", help="Output root where the converted checkpoint will be written.")
    parser.add_argument("iteration", type=int, help="Iteration number to convert.")
    parser.add_argument(
        "--hf-model-id",
        default=os.environ.get("HF_MODEL_ID"),
        help="HF model id or local HF model path used to initialize AutoBridge.",
    )
    parser.add_argument("--strict", action="store_true", help="Pass strict=True to HF export.")
    parser.add_argument("--tp", type=int, help="Override tensor parallel size.")
    parser.add_argument("--pp", type=int, help="Override pipeline parallel size.")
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

    if args.tp is not None or args.pp is not None or args.ep is not None or args.etp is not None:
        tp = args.tp or 1
        pp = args.pp or 1
        ep = args.ep or 1
        etp = args.etp or 1
    else:
        original_tp = source_config["tensor_model_parallel_size"]
        original_pp = source_config["pipeline_model_parallel_size"]
        original_ep = source_config["expert_model_parallel_size"]
        original_etp = source_config["expert_tensor_parallel_size"]
        context_parallel_size = args.cp

        candidates: list[RuntimeParallelismConfig] = []
        max_pp = min(original_pp, world_size)
        for pp in range(max_pp, 1 - 1, -1):
            if original_pp % pp != 0:
                continue

            remaining_world_size = world_size // (pp * context_parallel_size)
            if pp * context_parallel_size > world_size or world_size % (pp * context_parallel_size) != 0:
                continue

            max_ep = min(original_ep, remaining_world_size)
            for ep in range(max_ep, 0, -1):
                if original_ep % ep != 0 or remaining_world_size % ep != 0:
                    continue

                tp = remaining_world_size // ep
                if original_tp % tp != 0:
                    continue

                etp = min(original_etp, tp)
                if etp <= 0 or tp % etp != 0:
                    continue

                sequence_parallel = source_config["sequence_parallel"] and tp > 1
                candidates.append(
                    {
                        "tensor_model_parallel_size": tp,
                        "pipeline_model_parallel_size": pp,
                        "context_parallel_size": context_parallel_size,
                        "expert_model_parallel_size": ep,
                        "expert_tensor_parallel_size": etp,
                        "sequence_parallel": sequence_parallel,
                    }
                )

        if not candidates:
            raise SystemExit(
                f"Could not infer a valid single-node parallel layout for world size {world_size} "
                f"from checkpoint TP={original_tp}, PP={original_pp}, EP={original_ep}, ETP={original_etp}. "
                "Pass --tp/--pp/--ep/--etp explicitly."
            )

        tp = candidates[0]["tensor_model_parallel_size"]
        pp = candidates[0]["pipeline_model_parallel_size"]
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
        "pipeline_model_parallel_size": pp,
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

    apply_runtime_bridge_patches()

    bridge = AutoBridge.from_hf_pretrained(
        args.hf_model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    model_provider = bridge.to_megatron_provider(load_weights=False)
    install_nemotron3_super_provider_alias(model_provider.__class__)
    model_provider.tensor_model_parallel_size = runtime_config["tensor_model_parallel_size"]
    model_provider.pipeline_model_parallel_size = runtime_config["pipeline_model_parallel_size"]
    model_provider.context_parallel_size = runtime_config["context_parallel_size"]
    model_provider.expert_model_parallel_size = runtime_config["expert_model_parallel_size"]
    model_provider.expert_tensor_parallel_size = runtime_config["expert_tensor_parallel_size"]
    model_provider.sequence_parallel = runtime_config["sequence_parallel"]
    if source_config["moe_token_dispatcher_type"] is not None:
        model_provider.moe_token_dispatcher_type = source_config["moe_token_dispatcher_type"]
    if source_config["moe_flex_dispatcher_backend"] is not None:
        model_provider.moe_flex_dispatcher_backend = source_config["moe_flex_dispatcher_backend"]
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
            "moe_token_dispatcher_type": source_config["moe_token_dispatcher_type"],
            "moe_flex_dispatcher_backend": source_config["moe_flex_dispatcher_backend"],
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
