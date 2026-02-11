#!/usr/bin/env python3
"""
Split each JSONL file into N chunks and append each chunk to a shared output file.
Parallelizes per-input-file processing; uses per-file temp parts to avoid write races.

High-level approach
-------------------
1) For each input JSONL, count lines to determine per-chunk line counts.
2) Stream the file line-by-line, writing the next K lines into chunk 0 part, next K into chunk 1 part, etc.
     Each worker writes *its own* per-input temporary part files to avoid cross-process write contention.
3) After all workers finish, concatenate all temp parts belonging to chunk i into output_dir/chunk_i.jsonl.

Notes
-----
- This is intentionally a two-pass per-file algorithm (count lines, then split). That is simple and stable,
    but it means each file is read twice.
- Output ordering is not guaranteed to match the original global ordering across files, because files are
    processed in parallel and later concatenated.
"""

from __future__ import annotations

import argparse
import atexit
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import IO, List, Optional

# Per-process (worker) chunk outputs to avoid creating num_files*num_chunks temp files.
_WORKER_HANDLES: Optional[list[IO[str]]] = None
_WORKER_DIR: Optional[Path] = None


def _close_worker_handles() -> None:
    global _WORKER_HANDLES
    if not _WORKER_HANDLES:
        return
    for h in _WORKER_HANDLES:
        try:
            h.close()
        except Exception:
            pass
    _WORKER_HANDLES = None


def _init_worker(tmp_dir: str, num_chunks: int) -> None:
    """Initializer for ProcessPoolExecutor worker processes."""
    global _WORKER_HANDLES, _WORKER_DIR
    pid = os.getpid()
    _WORKER_DIR = Path(tmp_dir) / f"worker_{pid}"
    _WORKER_DIR.mkdir(parents=True, exist_ok=True)

    # Open once per worker; append across many input files processed by this worker.
    _WORKER_HANDLES = [
        (_WORKER_DIR / f"chunk_{i}.jsonl").open("a", encoding="utf-8", buffering=1024 * 1024)
        for i in range(num_chunks)
    ]
    atexit.register(_close_worker_handles)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--file_list", help="Text file with JSONL paths (one per line)")
    p.add_argument(
        "--file-list-start",
        type=int,
        default=None,
        help="0-based start line index (inclusive) to filter file_list.",
    )
    p.add_argument(
        "--file-list-end",
        type=int,
        default=None,
        help="0-based end line index (exclusive) to filter file_list.",
    )
    p.add_argument("--root_dir", help="Base directory for relative paths")
    p.add_argument("--output_dir", help="Directory for chunk_*.jsonl outputs")
    p.add_argument("--num_chunks", type=int, help="Number of chunks")
    p.add_argument("--workers", type=int, help="Number of workers")
    p.add_argument(
        "--tmp-dir",
        default=None,
        help="Directory for temporary chunk parts (default: system temp, often /tmp).",
    )
    p.add_argument(
        "--concat-workers",
        type=int,
        default=None,  # override; if unset, fall back to --workers
        help="Parallel workers for concatenation (per chunk). Defaults to --workers when omitted.",
    )
    return p.parse_args()


def read_file_list(path: Path, start: Optional[int] = None, end: Optional[int] = None) -> List[str]:
    """Read non-empty lines from a file list.

    Keeps the raw paths as strings. Optional `start` and `end` filter by 0-based
    line indices (inclusive start, exclusive end).
    """
    items: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if start is not None and idx < start:
                continue
            if end is not None and idx >= end:
                break
            rel = line.strip()
            if rel:
                items.append(rel)
    return items


def count_lines(path: Path) -> int:
    """Return the number of lines in a text file.

    Uses `wc -l` when available for speed (implemented in C), and falls back to Python iteration.
    """
    try:
        out = subprocess.check_output(["wc", "-l", str(path)], text=True)
        return int(out.strip().split()[0])
    except Exception:
        print(f"Warning: Falling back to Python line count for: {path}")
        with path.open("r", encoding="utf-8") as f:
            return sum(1 for _ in f)


def compute_chunk_sizes(total: int, n: int) -> List[int]:
    """Evenly distribute `total` items across `n` chunks.

    Example: total=10, n=3 -> [4, 3, 3]
    """
    base = total // n
    rem = total % n
    return [base + (1 if i < rem else 0) for i in range(n)]


def process_file(relpath: str, root_dir: str, num_chunks: int) -> None:
    """Split one input JSONL and append to this worker's per-chunk temp files."""
    if not relpath:
        print("Warning: skipping empty path in file list")
        return
    file_path = Path(root_dir) / relpath
    if not file_path.is_file():
        print(f"Missing file: {file_path}")
        return

    # Pass 1: determine how many lines will go into each chunk for this file.
    total_lines = count_lines(file_path)
    if total_lines == 0:
        print(f"Skipping empty file: {file_path}")
        return

    sizes = compute_chunk_sizes(total_lines, num_chunks)

    # Use per-worker open handles.
    global _WORKER_HANDLES
    if not _WORKER_HANDLES:
        raise RuntimeError("Worker outputs not initialized; expected ProcessPoolExecutor initializer")

    # Pass 2: stream the file and write line ranges into chunk part files.
    current = 0
    remaining = sizes[0]
    dst = _WORKER_HANDLES[current]

    # Read side is buffered for throughput.
    with file_path.open("r", encoding="utf-8", buffering=1024 * 1024) as src:
        for line in src:
            # When we've written enough lines for the current chunk, advance to the next chunk.
            while remaining == 0 and current + 1 < num_chunks:
                current += 1
                dst = _WORKER_HANDLES[current]
                remaining = sizes[current]

            # If we've exhausted all non-empty chunks, we're done early.
            if remaining == 0:
                break

            dst.write(line)
            remaining -= 1
    
    # Ensure worker buffers are pushed to disk before concat
    for h in _WORKER_HANDLES:
        h.flush()


def _concat_one_chunk(i: int, parts: list[Path], out_dir: Path, copy_buf: int) -> None:
    out_path = out_dir / f"chunk_{i}.jsonl"
    parts = list(parts)
    parts.sort()

    with out_path.open("wb") as dst:
        for part in parts:
            with part.open("rb") as src:
                shutil.copyfileobj(src, dst, length=copy_buf)


def concat_parts(tmp_dir: Path, out_dir: Path, num_chunks: int, workers: int = 1) -> None:
    """Combine per-file temporary parts into final per-chunk JSONL outputs.

    tmp_dir contains many files like: <inputname>.<uuid>_chunk_<i>.jsonl
    We group them by <i> and concatenate into: output_dir/chunk_<i>.jsonl
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect worker directories and build a list of part files for each chunk index.
    worker_dirs = sorted(
        [p for p in tmp_dir.iterdir() if p.is_dir() and p.name.startswith("worker_")]
    )

    parts_by_chunk: list[list[Path]] = [[] for _ in range(num_chunks)]
    for wd in worker_dirs:
        for i in range(num_chunks):
            p = wd / f"chunk_{i}.jsonl"
            if p.exists():
                parts_by_chunk[i].append(p)

    copy_buf = 1024 * 1024  # 1 MiB

    workers = max(1, workers)
    
    # Single-threaded concatenation.
    if workers == 1:
        for i in range(num_chunks):
            _concat_one_chunk(i, parts_by_chunk[i], out_dir, copy_buf)
        return

    # Parallelize per output chunk (independent writes).
    print(f"Using {min(workers, num_chunks)} threads for concatenation...")
    with ThreadPoolExecutor(max_workers=min(workers, num_chunks)) as ex:
        futures = [
            ex.submit(_concat_one_chunk, i, parts_by_chunk[i], out_dir, copy_buf)
            for i in range(num_chunks)
        ]
        for f in as_completed(futures):
            f.result()


def write_chunk_list(out_dir: Path, num_chunks: int, filename: str = "chunk_files.txt") -> Path:
    """Write a file listing all chunk paths (relative to output_dir)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    list_path = out_dir / filename
    with list_path.open("w", encoding="utf-8") as f:
        for i in range(num_chunks):
            f.write(f"chunk_{i}.jsonl\n")
    return list_path


def main() -> None:
    args = parse_args()
    file_list = Path(args.file_list)
    root_dir = Path(args.root_dir)
    out_dir = Path(args.output_dir)
    num_chunks = args.num_chunks
    workers = args.workers
    concat_workers = workers if args.concat_workers is None else args.concat_workers

    if not file_list.is_file():
        raise SystemExit(f"File list '{file_list}' not found")
    if num_chunks <= 0:
        raise SystemExit("num_chunks must be > 0")

    # Ensure tmp base dir exists when explicitly provided.
    if args.tmp_dir is not None:
        tmp_base = Path(args.tmp_dir)
        if tmp_base.exists() and not tmp_base.is_dir():
            raise SystemExit(f"--tmp-dir must be a directory, got file: {tmp_base}")
        tmp_base.mkdir(parents=True, exist_ok=True)

    # Create the chunk file list up front so downstream steps can rely on it.
    list_path = write_chunk_list(out_dir, num_chunks)
    print(f"Wrote chunk list: {list_path}")

    if args.file_list_start is not None and args.file_list_start < 0:
        raise SystemExit("--file-list-start must be >= 0")
    if args.file_list_end is not None and args.file_list_end < 0:
        raise SystemExit("--file-list-end must be >= 0")
    if (
        args.file_list_start is not None
        and args.file_list_end is not None
        and args.file_list_end < args.file_list_start
    ):
        raise SystemExit("--file-list-end must be >= --file-list-start")

    items = read_file_list(file_list, start=args.file_list_start, end=args.file_list_end)
    if not items:
        print("Warning: file list is empty")
        return

    with tempfile.TemporaryDirectory(dir=args.tmp_dir) as tmp_dir:
        print(f"Processing {len(items)} files into {num_chunks} chunks using {workers} workers...")
        print(f"Temporary chunk parts in: {tmp_dir}")
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(tmp_dir, num_chunks),
        ) as ex:
            futures = [
                ex.submit(process_file, rel, str(root_dir), num_chunks)
                for rel in items
            ]
            for f in as_completed(futures):
                f.result()

        print("Concatenating chunk parts...")
        concat_parts(Path(tmp_dir), out_dir, num_chunks, workers=concat_workers)

    print(f"Done. Output in: {out_dir}")

if __name__ == "__main__":
    main()