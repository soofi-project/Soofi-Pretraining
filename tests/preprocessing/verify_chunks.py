#!/usr/bin/env python3
import argparse
from collections import Counter
import json

from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src-root",
        type=Path,
        required=True,
        help="Root directory containing source jsonl files.",
    )
    parser.add_argument(
        "--chunk-dir",
        type=Path,
        required=True,
        help="Directory containing chunk_*.jsonl files.",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=None,
        help="Output path for boxplot image (defaults to <chunk-dir>/chunk_line_id_boxplot.png).",
    )
    return parser.parse_args()


def _file_id_from_record(record: dict) -> str:
    return "/".join([record["parent_folder"], record["folder"], record["filename"]])


def verify_one_file(src_path: Path, chunk_files: list[Path]) -> bool:
    with src_path.open("r", encoding="utf-8") as f:
        src_lines = [json.loads(line) for line in f]

    if not src_lines:
        print(f"Skipping empty source file: {src_path}")
        return True

    file_id = _file_id_from_record(src_lines[0])
    expected_line_ids = [line["id"] for line in src_lines]

    per_chunk_line_ids: dict[str, list[int]] = {}
    seen_ids = []

    for cf in chunk_files:
        per_chunk_line_ids[cf.name] = []
        with cf.open("r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                if _file_id_from_record(record) == file_id:
                    per_chunk_line_ids[cf.name].append(record["id"])
                    seen_ids.append(record["id"])

    seen_counts = Counter(seen_ids)
    missing = [line_id for line_id in expected_line_ids if line_id not in seen_counts]
    duplicated = [line_id for line_id, count in seen_counts.items() if count > 1]
    total_source_lines_in_chunks = sum(len(ids) for ids in per_chunk_line_ids.values())

    print(f"Source file: {src_path}")
    print("Source total lines:", len(src_lines))
    print("Per-chunk counts for source file:")
    for name in sorted(per_chunk_line_ids):
        print(f"  {name}: {len(per_chunk_line_ids[name])}")
    if missing:
        print("ERROR: Missing line IDs:", missing)
    else:
        print("All expected line IDs are present in the chunks.")
    if duplicated:
        print("ERROR: Duplicated line IDs:", duplicated)
    if total_source_lines_in_chunks != len(src_lines):
        print("ERROR: Total lines in chunks does not match source lines.")
    print("Total source lines in chunks:", total_source_lines_in_chunks)
    print("---")

    return not missing and not duplicated and total_source_lines_in_chunks == len(src_lines)


def main() -> None:
    args = parse_args()
    src_root = args.src_root
    chunk_dir = args.chunk_dir
    plot_path = args.plot_path or (chunk_dir / "chunk_line_id_boxplot.png")

    chunk_files = sorted(chunk_dir.glob("chunk_*.jsonl"))
    if not chunk_files:
        raise SystemExit(f"No chunk files found in {chunk_dir}")

    # Collect all line IDs per chunk for boxplot visualization.
    chunk_line_ids: dict[str, list[int]] = {cf.name: [] for cf in chunk_files}
    for cf in chunk_files:
        with cf.open("r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                if "id" in record:
                    chunk_line_ids[cf.name].append(record["id"])

    src_files = sorted(src_root.rglob("*.jsonl"))
    if not src_files:
        raise SystemExit(f"No source jsonl files found under {src_root}")

    all_ok = True
    for src_path in src_files:
        ok = verify_one_file(src_path, chunk_files)
        all_ok = all_ok and ok

    if not all_ok:
        raise SystemExit("Verification failed for one or more files.")

    # Boxplot of line IDs per chunk file.
    labels = sorted(chunk_line_ids)
    data = [chunk_line_ids[label] for label in labels]

    plt.figure(figsize=(max(8, len(labels) * 0.8), 6))
    plt.boxplot(data, labels=labels, showfliers=False)
    plt.xticks(rotation=45, ha="right")
    plt.title("Line ID distribution per chunk")
    plt.xlabel("Chunk file")
    plt.ylabel("Line ID")
    plt.tight_layout()

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=200)
    print(f"Wrote boxplot to: {plot_path}")

if __name__ == "__main__":
    main()