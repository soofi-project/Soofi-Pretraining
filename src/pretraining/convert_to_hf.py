"""
Convert Megatron checkpoint to Hugging Face format using AutoBridge.

Usage example (run in nemo container with the same tag as used for training):
    python convert_to_hf.py \
        --iteration 50 \
        --hf-model-id meta-llama/Llama-3.2-1B \
        --megatron-base /path/to/megatron/checkpoints/llama3.2-1b \
        --hf-export-base /path/to/hf/exports/llama32_1b_from_megatron
"""

#!/usr/bin/env python3
import argparse
from pathlib import Path

from megatron.bridge import AutoBridge


def parse_args():
    p = argparse.ArgumentParser(
        description="Export Megatron checkpoint from an HF pretrained model using AutoBridge."
    )
    p.add_argument(
        "--iteration",
        "-i",
        type=int,
        default=50,
        help="Iteration number (used to build default megatron path).",
    )
    p.add_argument(
        "--hf-model-id",
        default="meta-llama/Llama-3.2-1B",
        help="HF model id or path the model is based on.",
    )
    p.add_argument("--megatron-path", help="Full path to the Megatron checkpoint.")
    p.add_argument(
        "--megatron-base",
        help="Base directory for Megatron checkpoints (used when --megatron-path is omitted).",
    )
    p.add_argument("--hf-export-path", help="Destination path for HF export.")
    p.add_argument(
        "--hf-export-base",
        help="Base directory for HF exports (used when --hf-export-path is omitted).",
    )
    p.add_argument(
        "--strict", action="store_true", help="Pass strict=True to export_ckpt."
    )
    return p.parse_args()


def main():
    args = parse_args()

    if args.megatron_path:
        megatron_path = Path(args.megatron_path)
    else:
        assert (
            args.megatron_base is not None
        ), "Either --megatron-path or --megatron-base must be specified."
        megatron_path = Path(args.megatron_base) / f"iter_{args.iteration:07d}"

    if args.hf_export_path:
        hf_export_path = Path(args.hf_export_path)
    else:
        assert (
            args.hf_export_base is not None
        ), "Either --hf-export-path or --hf-export-base must be specified."
        hf_export_path = (
            Path(args.hf_export_base) / f"{args.iteration}"
        )

    print(f"Exporting megatron model from: {megatron_path}")
    print(f"Exporting HF model to: {hf_export_path}")

    hf_export_path.parent.mkdir(parents=True, exist_ok=True)

    bridge = AutoBridge.from_hf_pretrained(args.hf_model_id)
    bridge.export_ckpt(str(megatron_path), str(hf_export_path), strict=args.strict)

    print(f"Exported to: {hf_export_path}")


if __name__ == "__main__":
    main()
