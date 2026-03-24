#!/bin/bash
#SBATCH --job-name=rename_keys_soofi
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=168:00:00
#SBATCH --mem=250G
#SBATCH --output=/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642/soofi/preprocessed/logs/rename_keys_soofi_%j.out
#SBATCH --error=/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642/soofi/preprocessed/logs/rename_keys_soofi_%j.err

set -euo pipefail

SRC_DIR="/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642/soofi/preprocessed/chunked_shuffled_backup"
DST_DIR="/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642/soofi/preprocessed/chunked_shuffled"

echo "START TIME: $(date)"
echo "Source: $SRC_DIR"
echo "Target: $DST_DIR"

SRC_DIR="$SRC_DIR" DST_DIR="$DST_DIR" python3 - <<'PY'
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

src_dir = Path(os.environ["SRC_DIR"])
dst_dir = Path(os.environ["DST_DIR"])

dst_dir.mkdir(parents=True, exist_ok=True)

files = sorted(src_dir.glob("*.jsonl"))
if not files:
    raise SystemExit(f"No .jsonl files found in {src_dir}")
print(f"Found {len(files)} .jsonl files in {src_dir}")

total_lines = 0
renamed_lines = 0
invalid_json_lines = 0
max_workers = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))


def process_file(src_path: str, dst_path: str):
    src_file = Path(src_path)
    dst_file = Path(dst_path)

    file_lines = 0
    file_renamed = 0
    file_invalid_json = 0

    with src_file.open("r", encoding="utf-8", errors="ignore") as fin, dst_file.open("w", encoding="utf-8") as fout:
        for line in fin:
            file_lines += 1

            if '"content"' not in line and '"natural_text"' not in line:
                fout.write(line)
                continue

            stripped = line.strip()
            if not stripped:
                fout.write(line)
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                file_invalid_json += 1
                fout.write(line)
                continue

            if not isinstance(obj, dict):
                fout.write(line)
                continue

            changed = False

            if "text" not in obj:
                if "content" in obj:
                    obj["text"] = obj["content"]
                    changed = True
                elif "natural_text" in obj:
                    obj["text"] = obj["natural_text"]
                    changed = True

            if "content" in obj:
                obj.pop("content", None)
                changed = True

            if "natural_text" in obj:
                obj.pop("natural_text", None)
                changed = True

            if changed:
                file_renamed += 1
                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            else:
                fout.write(line)

    return src_file.name, file_lines, file_renamed, file_invalid_json

print(f"Using up to {max_workers} worker(s)")

with ProcessPoolExecutor(max_workers=max_workers) as executor:
    futures = {}
    for src_file in files:
        dst_file = dst_dir / src_file.name
        print(f"Processing {src_file.name}...", flush=True)
        fut = executor.submit(process_file, str(src_file), str(dst_file))
        futures[fut] = src_file.name

    for fut in as_completed(futures):
        src_name, file_lines, file_renamed, file_invalid = fut.result()
        total_lines += file_lines
        renamed_lines += file_renamed
        invalid_json_lines += file_invalid
        print(f"Processed {src_name}: lines={file_lines}, renamed={file_renamed}, invalid_json={file_invalid}")

print("--- SUMMARY ---")
print(f"Files processed: {len(files)}")
print(f"Total lines processed: {total_lines}")
print(f"Lines changed: {renamed_lines}")
print(f"Invalid JSON lines left unchanged: {invalid_json_lines}")
PY

echo "END TIME: $(date)"
echo "=== FINISHED ==="
