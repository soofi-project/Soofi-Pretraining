#!/usr/bin/env python3
"""Download a small sample of FineWeb-edu for testing data provenance.

Streams 5000 documents from FineWeb-edu (CC-MAIN-2024-10) and writes them
as JSONL with a "text" field, suitable for Megatron preprocessing.

Usage:
    python scripts/download_fineweb_sample.py [--num-docs 5000] [--output /path/to/output.jsonl]
"""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="Download a FineWeb-edu sample.")
    parser.add_argument(
        "--num-docs", type=int, default=5000, help="Number of documents to download"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/home/jap86cx/projects/soofillm/data/fineweb_sample.jsonl",
        help="Output JSONL path",
    )
    args = parser.parse_args()

    from datasets import load_dataset
    from pathlib import Path

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    print(f"Streaming {args.num_docs} documents from FineWeb-edu (CC-MAIN-2024-10)...")
    fw = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="CC-MAIN-2024-10",
        split="train",
        streaming=True,
    )

    count = 0
    with open(args.output, "w") as f:
        for example in fw:
            if count >= args.num_docs:
                break
            f.write(json.dumps({"text": example["text"]}) + "\n")
            count += 1
            if count % 1000 == 0:
                print(f"  ... {count}/{args.num_docs}")

    print(f"Done. Wrote {count} documents to {args.output}")


if __name__ == "__main__":
    main()
