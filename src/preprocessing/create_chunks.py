#!/usr/bin/env python3
"""
Split each JSONL file into N chunks and append each chunk to a shared output file.
Parallelizes per-input-file processing; uses per-file temp parts to avoid write races.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import shutil
import tempfile
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("file_list", help="Text file with JSONL paths (one per line)")
    p.add_argument("root_dir", help="Base directory for relative paths")
    p.add_argument("output_dir", help="Directory for chunk_*.jsonl outputs")
    p.add_argument("num_chunks", type=int, help="Number of chunks")
    p.add_argument("workers", type=int, help="Number of workers")
    p.add_argument(
        "--tmp-dir",
        default=None,
        help="Directory for temporary chunk parts (default: system temp, often /tmp).",
    )
    return p.parse_args()


def read_file_list(path: Path) -> List[str]:
    items: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rel = line.strip()
            if rel:
                items.append(rel)
    return items


def resolve_path(root_dir: Path, relpath: str) -> Path:
    return Path(relpath) if relpath.startswith("/") else root_dir / relpath


def count_lines(path: Path) -> int:
    # Fast path: delegate to wc (C-optimized). Falls back to Python if unavailable.
    try:
        out = subprocess.check_output(["wc", "-l", str(path)], text=True)
        return int(out.strip().split()[0])
    except Exception:
        with path.open("r", encoding="utf-8") as f:
            return sum(1 for _ in f)


def compute_chunk_sizes(total: int, n: int) -> List[int]:
    base = total // n
    rem = total % n
    return [base + (1 if i < rem else 0) for i in range(n)]


def process_file(relpath: str, root_dir: str, num_chunks: int, tmp_dir: str) -> None:
    if not relpath:
        return
    file_path = resolve_path(Path(root_dir), relpath)
    if not file_path.is_file():
        print(f"Missing file: {file_path}")
        return

    total_lines = count_lines(file_path)
    if total_lines == 0:
        print(f"Skipping empty file: {file_path}")
        return

    sizes = compute_chunk_sizes(total_lines, num_chunks)
    prefix = f"{file_path.name}.{uuid.uuid4().hex}"
    tmp_paths = [Path(tmp_dir) / f"{prefix}_chunk_{i}.jsonl" for i in range(num_chunks)]

    # Open only the active chunk file to reduce FD + buffering overhead.
    current = 0
    remaining = sizes[0] if sizes else 0

    def advance_to_next_nonempty_chunk(cur: int) -> int:
        while cur < num_chunks and sizes[cur] == 0:
            cur += 1
        return cur

    current = advance_to_next_nonempty_chunk(current)
    dst = None
    try:
        if current < num_chunks:
            dst = tmp_paths[current].open("w", encoding="utf-8", buffering=1024 * 1024)
            remaining = sizes[current]

        with file_path.open("r", encoding="utf-8", buffering=1024 * 1024) as src:
            for line in src:
                while remaining == 0 and current + 1 < num_chunks:
                    if dst is not None:
                        dst.close()
                        dst = None
                    current += 1
                    current = advance_to_next_nonempty_chunk(current)
                    if current >= num_chunks:
                        break
                    dst = tmp_paths[current].open("w", encoding="utf-8", buffering=1024 * 1024)
                    remaining = sizes[current]

                if remaining == 0 or dst is None:
                    break

                dst.write(line)
                remaining -= 1
    finally:
        if dst is not None:
            dst.close()


def concat_parts(tmp_dir: Path, out_dir: Path, num_chunks: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    parts_by_chunk: list[list[Path]] = [[] for _ in range(num_chunks)]
    for p in tmp_dir.glob("*_chunk_*.jsonl"):
        name = p.name
        try:
            # filename like: <prefix>_chunk_<i>.jsonl
            suffix = name.rsplit("_chunk_", 1)[1]
            idx_str = suffix.removesuffix(".jsonl")
            i = int(idx_str)
            if 0 <= i < num_chunks:
                parts_by_chunk[i].append(p)
        except Exception:
            continue

    copy_buf = 1024 * 1024  # 1 MiB

    for i in range(num_chunks):
        out_path = out_dir / f"chunk_{i}.jsonl"
        parts = parts_by_chunk[i]
        # Optional: stable ordering (not required for correctness unless you rely on it)
        parts.sort()

        with out_path.open("wb") as dst:
            for part in parts:
                with part.open("rb") as src:
                    shutil.copyfileobj(src, dst, length=copy_buf)


def shuffle_chunk(path: Path) -> None:
    if shutil.which("shuf") is None:
        raise SystemExit("shuf command not found; please install coreutils")
    tmp_fd, tmp_path = tempfile.mkstemp()
    os.close(tmp_fd)
    try:
        subprocess.run(["shuf", str(path)], check=True, stdout=open(tmp_path, "w", encoding="utf-8"))
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def main() -> None:
    args = parse_args()
    file_list = Path(args.file_list)
    root_dir = Path(args.root_dir)
    out_dir = Path(args.output_dir)
    num_chunks = args.num_chunks
    workers = args.workers

    if not file_list.is_file():
        raise SystemExit(f"File list '{file_list}' not found")
    if num_chunks <= 0:
        raise SystemExit("num_chunks must be > 0")

    items = read_file_list(file_list)
    if not items:
        print("Warning: file list is empty")
        return

    tmp_base = args.tmp_dir
    if tmp_base is not None:
        Path(tmp_base).mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=tmp_base) as tmp_dir:
        print(f"Processing {len(items)} files into {num_chunks} chunks using {workers} workers...")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [
                ex.submit(process_file, rel, str(root_dir), num_chunks, tmp_dir)
                for rel in items
            ]
            for f in as_completed(futures):
                f.result()

        print("Concatenating chunk parts...")
        concat_parts(Path(tmp_dir), out_dir, num_chunks)

        # print("Shuffling chunks...")
        # with ProcessPoolExecutor(max_workers=workers) as ex:
        #     futures = [
        #         ex.submit(shuffle_chunk, out_dir / f"chunk_{i}.jsonl")
        #         for i in range(num_chunks)
        #     ]
        #     for f in as_completed(futures):
        #         f.result()

    print(f"Done. Output in: {out_dir}")


if __name__ == "__main__":
    main()