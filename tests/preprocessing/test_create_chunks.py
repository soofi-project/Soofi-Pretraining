"""Tests for the JSONL chunking pipeline.

These tests focus on deterministic, small inputs and validate the most
error-prone pieces of the implementation:

- chunk size computation
- line counting behavior (fast path via `wc -l`, fallback via Python)
- per-worker temp outputs (reduces temp-file count, important on network FS)
- final concatenation logic

The implementation uses module-level globals for worker state; the tests
explicitly reset those globals between test cases to avoid cross-test leakage.
"""

import subprocess
from pathlib import Path

import pytest


# Adjust import if your package layout differs.
# This assumes tests are run with repo root on PYTHONPATH (common with pytest).
from src.preprocessing import create_chunks


def _write_lines(path: Path, n: int) -> list[str]:
    """Create a small text file with `n` predictable lines and return those lines."""
    lines = [f"L{i}\n" for i in range(n)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return lines


def setup_function() -> None:
    """Reset create_chunks worker globals before each test."""
    # `create_chunks` keeps per-worker file handles in module globals.
    # Always reset them to prevent unrelated tests affecting one another.
    create_chunks._close_worker_handles()
    create_chunks._WORKER_DIR = None


def teardown_function() -> None:
    """Reset create_chunks worker globals after each test."""
    create_chunks._close_worker_handles()
    create_chunks._WORKER_DIR = None


def test_compute_chunk_sizes_examples() -> None:
    """Chunk size distribution is stable and sums to the input total."""
    assert create_chunks.compute_chunk_sizes(10, 3) == [4, 3, 3]
    assert create_chunks.compute_chunk_sizes(2, 5) == [1, 1, 0, 0, 0]
    assert create_chunks.compute_chunk_sizes(0, 3) == [0, 0, 0]
    assert sum(create_chunks.compute_chunk_sizes(123, 7)) == 123


def test_count_lines_uses_wc_when_available(monkeypatch, tmp_path: Path) -> None:
    """If `wc -l` is available, we use it for speed."""
    p = tmp_path / "a.txt"
    _write_lines(p, 3)

    def fake_check_output(cmd, text=True):
        assert cmd[:2] == ["wc", "-l"]
        # Mimic typical `wc -l` output: "<count> <filename>".
        return f"3 {cmd[2]}\n"

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    assert create_chunks.count_lines(p) == 3


def test_count_lines_falls_back_to_python(monkeypatch, tmp_path: Path) -> None:
    """If `wc -l` fails, we fall back to counting via Python iteration."""
    p = tmp_path / "a.txt"
    _write_lines(p, 5)

    def fake_check_output(*_args, **_kwargs):
        raise RuntimeError("wc not available")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    assert create_chunks.count_lines(p) == 5


def test_count_lines_empty_file_returns_zero(tmp_path: Path) -> None:
    """An empty file should report 0 lines."""
    p = tmp_path / "empty.txt"
    p.write_text("", encoding="utf-8")
    assert create_chunks.count_lines(p) == 0


def test_count_lines_missing_path_raises_file_not_found(monkeypatch, tmp_path: Path) -> None:
    """Missing files should raise FileNotFoundError after wc fallback."""
    p = tmp_path / "does_not_exist.txt"

    def fake_check_output(*_args, **_kwargs):
        raise RuntimeError("wc not available")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    with pytest.raises(FileNotFoundError):
        create_chunks.count_lines(p)


def test_process_file_writes_per_worker_chunk_files(tmp_path: Path) -> None:
    """`process_file` appends into the per-worker, per-chunk temp outputs."""
    root_dir = tmp_path / "root"
    tmp_dir = tmp_path / "tmp"
    in_file = root_dir / "input.jsonl"

    lines = _write_lines(in_file, 10)  # 10 lines
    num_chunks = 3

    create_chunks._init_worker(str(tmp_dir), num_chunks=num_chunks)
    assert create_chunks._WORKER_DIR is not None

    create_chunks.process_file("input.jsonl", str(root_dir), num_chunks=num_chunks, split_strategy="exact")

    # Close to flush buffers for reading.
    create_chunks._close_worker_handles()

    worker_dir = create_chunks._WORKER_DIR
    assert worker_dir is not None
    sizes = create_chunks.compute_chunk_sizes(len(lines), num_chunks)
    assert sizes == [4, 3, 3]

    chunk0 = (worker_dir / "chunk_0.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    chunk1 = (worker_dir / "chunk_1.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    chunk2 = (worker_dir / "chunk_2.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)

    assert chunk0 == lines[:4]
    assert chunk1 == lines[4:7]
    assert chunk2 == lines[7:]


def test_process_file_empty_input_writes_no_content(tmp_path: Path) -> None:
    """Empty input files are skipped and produce no chunk content."""
    root_dir = tmp_path / "root"
    tmp_dir = tmp_path / "tmp"
    in_file = root_dir / "empty.jsonl"
    _write_lines(in_file, 0)

    num_chunks = 3
    create_chunks._init_worker(str(tmp_dir), num_chunks=num_chunks)
    create_chunks.process_file("empty.jsonl", str(root_dir), num_chunks=num_chunks, split_strategy="exact")
    create_chunks._close_worker_handles()

    worker_dir = create_chunks._WORKER_DIR
    assert worker_dir is not None
    for i in range(num_chunks):
        assert (worker_dir / f"chunk_{i}.jsonl").read_text(encoding="utf-8") == ""


def test_process_file_missing_path_is_skipped(tmp_path: Path) -> None:
    """Missing input paths are skipped without writing data."""
    root_dir = tmp_path / "root"
    tmp_dir = tmp_path / "tmp"
    num_chunks = 2

    create_chunks._init_worker(str(tmp_dir), num_chunks=num_chunks)
    create_chunks.process_file("missing.jsonl", str(root_dir), num_chunks=num_chunks, split_strategy="exact")
    create_chunks._close_worker_handles()

    worker_dir = create_chunks._WORKER_DIR
    assert worker_dir is not None
    for i in range(num_chunks):
        assert (worker_dir / f"chunk_{i}.jsonl").read_text(encoding="utf-8") == ""


def test_concat_parts_concatenates_worker_dirs(tmp_path: Path) -> None:
    """`concat_parts` merges worker chunk files into final per-chunk outputs."""
    tmp_dir = tmp_path / "tmp"
    out_dir = tmp_path / "out"
    num_chunks = 2

    w1 = tmp_dir / "worker_100"
    w2 = tmp_dir / "worker_200"
    w1.mkdir(parents=True)
    w2.mkdir(parents=True)

    # chunk_0 is present in both workers; chunk_1 only in worker_200.
    (w1 / "chunk_0.jsonl").write_text("a\nb\n", encoding="utf-8")
    (w2 / "chunk_0.jsonl").write_text("c\n", encoding="utf-8")
    (w2 / "chunk_1.jsonl").write_text("x\ny\n", encoding="utf-8")

    create_chunks.concat_parts(tmp_dir, out_dir, num_chunks=num_chunks, workers=2)

    assert (out_dir / "chunk_0.jsonl").read_text(encoding="utf-8") == "a\nb\nc\n"
    assert (out_dir / "chunk_1.jsonl").read_text(encoding="utf-8") == "x\ny\n"


def test_write_chunk_list(tmp_path: Path) -> None:
    """`write_chunk_list` produces a stable list of expected output filenames."""
    out_dir = tmp_path / "out"
    p = create_chunks.write_chunk_list(out_dir, num_chunks=3)
    assert p.is_file()
    assert p.read_text(encoding="utf-8").splitlines() == ["chunk_0.jsonl", "chunk_1.jsonl", "chunk_2.jsonl"]