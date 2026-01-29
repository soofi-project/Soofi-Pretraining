#!/usr/bin/env python3
"""
Creates and initializes a Hugging Face checkpoint from config and tokenizer.

Usage:

```bash
python3 checkpoint_init.py \
  --config /path/to/config.json \
  --tokenizer /path/to/tokenizer-or-hf-id \
  --output-dir /path/to/output-checkpoint
```

Optional flags:

- `--model-class`: `causal-lm` (default), `seq2seq-lm`, or `base`
- `--torch-dtype`: `float16`, `bfloat16`, or `float32`
- `--device`: `cpu`, `cuda`, or `cuda:0`
- `--device-map`: `auto` to shard across multiple GPUs
- `--max-shard-size`: e.g. `5GB` for sharded safetensors
- `--trust-remote-code`: allow custom model/tokenizer code
- `--overwrite`: replace output directory if it already exists

Example with device map and sharding:

```bash
CUDA_VISIBLE_DEVICES=5,6 python3 src/utilities/checkpoint_init.py \
  --config examples/qwen3_65b_hf_config.json \
  --tokenizer openai/gpt-oss-120b \
  --output-dir tmp/qwen3-with-gpt-oss-tokenizer \
  --model-class causal-lm \
  --torch-dtype float32 \
  --device cuda \
  --device-map auto \
  --max-shard-size 75GB \
  --overwrite
```

Dependencies:

transformers
torch
accelerate
safetensors

"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Optional

import torch
from transformers import (
    AutoConfig,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedTokenizerBase,
)

LOGGER = logging.getLogger("checkpoint_init")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a new safetensors checkpoint from a Hugging Face config "
            "and tokenizer, writing all required files to an output directory."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a Hugging Face config file (config.json) or directory.",
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Tokenizer name or path for AutoTokenizer.from_pretrained.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write the initialized checkpoint.",
    )
    parser.add_argument(
        "--model-class",
        default="causal-lm",
        choices=["causal-lm", "seq2seq-lm", "base"],
        help="Model class to initialize from the config.",
    )
    parser.add_argument(
        "--torch-dtype",
        default="float32",
        choices=[None, "float16", "bfloat16", "float32"],
        help="Dtype to use during model initialization.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device to use during model initialization (e.g., cpu, cuda, cuda:0).",
    )
    parser.add_argument(
        "--device-map",
        default=None,
        help="Use Accelerate device map for multi-GPU init (e.g., auto).",
    )
    parser.add_argument(
        "--max-shard-size",
        default=None,
        help="Shard size for safetensors saving (e.g., 5GB).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom code from Hugging Face model/tokenizer repositories.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output directory if it exists.",
    )
    return parser.parse_args()


def resolve_dtype(dtype_name: Optional[str]):
    if not dtype_name:
        return None

    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[dtype_name]


def ensure_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory '{output_dir}' already exists. Use --overwrite to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def load_config(config_path: Path, trust_remote_code: bool):
    if config_path.is_dir():
        LOGGER.info("Loading config from directory: %s", config_path)
        return AutoConfig.from_pretrained(
            str(config_path),
            trust_remote_code=trust_remote_code,
        )

    LOGGER.info("Loading config from file: %s", config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        config_dict = json.load(handle)
    model_type = config_dict.get("model_type")
    if model_type:
        config_kwargs = {
            key: value for key, value in config_dict.items() if key != "model_type"
        }
        return AutoConfig.for_model(
            model_type,
            trust_remote_code=trust_remote_code,
            **config_kwargs,
        )
    return PretrainedConfig.from_dict(config_dict, trust_remote_code=trust_remote_code)


def load_tokenizer(tokenizer_ref: str, trust_remote_code: bool):
    LOGGER.info("Loading tokenizer: %s", tokenizer_ref)
    return AutoTokenizer.from_pretrained(
        tokenizer_ref,
        trust_remote_code=trust_remote_code,
    )


def sync_config_with_tokenizer(
    config: PretrainedConfig, tokenizer: PreTrainedTokenizerBase
) -> None:
    LOGGER.info("Syncing config token IDs with tokenizer.")
    if getattr(tokenizer, "bos_token_id", None) is not None:
        config.bos_token_id = tokenizer.bos_token_id
    if getattr(tokenizer, "eos_token_id", None) is not None:
        config.eos_token_id = tokenizer.eos_token_id
    if getattr(tokenizer, "pad_token_id", None) is not None:
        config.pad_token_id = tokenizer.pad_token_id
    if getattr(tokenizer, "unk_token_id", None) is not None:
        config.unk_token_id = tokenizer.unk_token_id
    if hasattr(config, "vocab_size"):
        config.vocab_size = len(tokenizer)


def build_model(config: PretrainedConfig, model_class: str):
    LOGGER.info("Building model of class '%s' from config.", model_class)
    if model_class == "causal-lm":
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_config(config)
    if model_class == "seq2seq-lm":
        from transformers import AutoModelForSeq2SeqLM

        return AutoModelForSeq2SeqLM.from_config(config)

    from transformers import AutoModel

    return AutoModel.from_config(config)


def build_model_with_device_map(
    config: PretrainedConfig,
    model_class: str,
    dtype: Optional[torch.dtype],
    device_map: str,
):
    try:
        from accelerate import dispatch_model, init_empty_weights
        from accelerate.utils import get_balanced_memory, infer_auto_device_map
        from accelerate.utils.modeling import set_module_tensor_to_device
    except ImportError as exc:
        raise RuntimeError(
            "The 'accelerate' package is required for --device-map usage."
        ) from exc

    with init_empty_weights():
        model = build_model(config, model_class)

    if device_map != "auto":
        raise ValueError("Only '--device-map auto' is supported right now.")

    no_split = getattr(model, "_no_split_modules", None)
    max_memory = get_balanced_memory(model, dtype=dtype)
    device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        no_split_module_classes=no_split,
    )
    LOGGER.info("Using device map: %s", device_map)

    name_to_module = dict(model.named_modules())
    input_embeddings = getattr(model, "get_input_embeddings", lambda: None)()
    output_embeddings = getattr(model, "get_output_embeddings", lambda: None)()
    if input_embeddings is not None and output_embeddings is not None:
        input_name = next(
            (name for name, mod in name_to_module.items() if mod is input_embeddings),
            None,
        )
        output_name = next(
            (name for name, mod in name_to_module.items() if mod is output_embeddings),
            None,
        )
        if (
            input_name
            and output_name
            and device_map.get(output_name) != device_map.get(input_name)
        ):
            device_map[output_name] = device_map[input_name]

    device_map_items = list(device_map.items())

    def resolve_module_device(module_name: str):
        match = None
        for key, device in device_map_items:
            if module_name == key or module_name.startswith(f"{key}."):
                if match is None or len(key) > len(match[0]):
                    match = (key, device)
        if match is None:
            return None
        _, device = match
        if isinstance(device, int):
            return torch.device(f"cuda:{device}")
        return torch.device(str(device))

    def materialize_module(module_name: str, module: torch.nn.Module) -> None:
        device = resolve_module_device(module_name)
        if device is None:
            return
        for param_name, param in module.named_parameters(recurse=False):
            if param.device.type == "meta":
                param_dtype = (
                    dtype
                    if (dtype is not None and torch.is_floating_point(param))
                    else param.dtype
                )
                value = torch.empty(param.shape, device=device, dtype=param_dtype)
                set_module_tensor_to_device(module, param_name, device, value=value)
        for buffer_name, buffer in module.named_buffers(recurse=False):
            if buffer.device.type == "meta":
                buffer_dtype = (
                    dtype
                    if (dtype is not None and torch.is_floating_point(buffer))
                    else buffer.dtype
                )
                value = torch.empty(buffer.shape, device=device, dtype=buffer_dtype)
                set_module_tensor_to_device(module, buffer_name, device, value=value)

    for name, module in model.named_modules():
        materialize_module(name, module)
        model._init_weights(module)

    if hasattr(model, "tie_weights"):
        model.tie_weights()

    model = dispatch_model(model, device_map=device_map)
    return model


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config path not found: {config_path}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    ensure_output_dir(output_dir, args.overwrite)

    config = load_config(config_path, args.trust_remote_code)
    tokenizer = load_tokenizer(args.tokenizer, args.trust_remote_code)

    sync_config_with_tokenizer(config, tokenizer)

    dtype = resolve_dtype(args.torch_dtype)
    if args.torch_dtype is not None:
        config.torch_dtype = args.torch_dtype
    if dtype is not None:
        torch.set_default_dtype(dtype)
    if args.device_map:
        model = build_model_with_device_map(
            config=config,
            model_class=args.model_class,
            dtype=dtype,
            device_map=args.device_map,
        )
    else:
        if args.device:
            if hasattr(torch, "set_default_device"):
                torch.set_default_device(args.device)
            else:
                LOGGER.warning(
                    "torch.set_default_device unavailable; using CPU for init."
                )
        model = build_model(config, args.model_class)

    LOGGER.info("Saving model checkpoint to %s", output_dir)
    save_kwargs = {"safe_serialization": True}
    if args.max_shard_size is not None:
        save_kwargs["max_shard_size"] = args.max_shard_size
    model.save_pretrained(output_dir, **save_kwargs)
    config.save_pretrained(output_dir)

    LOGGER.info("Saving tokenizer files to %s", output_dir)
    tokenizer.save_pretrained(output_dir)

    total_params = sum(parameter.numel() for parameter in model.parameters())
    total_params_b = total_params / 1_000_000_000
    LOGGER.info("Model parameter count: %d (%.3fB)", total_params, total_params_b)

    LOGGER.info("Checkpoint initialization complete.")


if __name__ == "__main__":
    main()
