import subprocess
from pathlib import Path

import pytest

# Adjust import if your package layout differs.
# This assumes tests are run with repo root on PYTHONPATH (common with pytest).
from src.preprocessing import create_chunks


def _write_lines(path: Path, n: int) -> list[str]:
    lines = [f"L{i}\n" for i in range(n)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return lines


def setup_function() -> None:
    # Ensure no cross-test leakage from worker globals.
    create_chunks._close_worker_handles()
    create_chunks._WORKER_DIR = None


def teardown_function() -> None:
    create_chunks._close_worker_handles()
    create_chunks._WORKER_DIR = None


def test_compute_chunk_sizes_examples() -> None:
    assert create_chunks.compute_chunk_sizes(10, 3) == [4, 3, 3]
    assert create_chunks.compute_chunk_sizes(2, 5) == [1, 1, 0, 0, 0]
    assert sum(create_chunks.compute_chunk_sizes(123, 7)) == 123


def test_count_lines_uses_wc_when_available(monkeypatch, tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    _write_lines(p, 3)

    def fake_check_output(cmd, text=True):
        assert cmd[:2] == ["wc", "-l"]
        # mimic wc output: "<count> <filename>"
        return f"3 {cmd[2]}\n"

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    assert create_chunks.count_lines(p) == 3


def test_count_lines_falls_back_to_python(monkeypatch, tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    _write_lines(p, 5)

    def fake_check_output(*_args, **_kwargs):
        raise RuntimeError("wc not available")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    assert create_chunks.count_lines(p) == 5


def test_process_file_writes_per_worker_chunk_files(tmp_path: Path) -> None:
    root_dir = tmp_path / "root"
    tmp_dir = tmp_path / "tmp"
    in_file = root_dir / "input.jsonl"

    lines = _write_lines(in_file, 10)  # 10 lines
    num_chunks = 3

    create_chunks._init_worker(str(tmp_dir), num_chunks=num_chunks)
    assert create_chunks._WORKER_DIR is not None

    create_chunks.process_file("input.jsonl", str(root_dir), num_chunks=num_chunks, tmp_dir=str(tmp_dir))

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


def test_concat_parts_concatenates_worker_dirs(tmp_path: Path) -> None:
    tmp_dir = tmp_path / "tmp"
    out_dir = tmp_path / "out"
    num_chunks = 2

    w1 = tmp_dir / "worker_100"
    w2 = tmp_dir / "worker_200"
    w1.mkdir(parents=True)
    w2.mkdir(parents=True)

    # chunk_0 is present in both workers, chunk_1 only in worker_200
    (w1 / "chunk_0.jsonl").write_text("a\nb\n", encoding="utf-8")
    (w2 / "chunk_0.jsonl").write_text("c\n", encoding="utf-8")
    (w2 / "chunk_1.jsonl").write_text("x\ny\n", encoding="utf-8")

    create_chunks.concat_parts(tmp_dir, out_dir, num_chunks=num_chunks, workers=2)

    assert (out_dir / "chunk_0.jsonl").read_text(encoding="utf-8") == "a\nb\nc\n"
    assert (out_dir / "chunk_1.jsonl").read_text(encoding="utf-8") == "x\ny\n"


def test_write_chunk_list(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    p = create_chunks.write_chunk_list(out_dir, num_chunks=3)
    assert p.is_file()
    assert p.read_text(encoding="utf-8").splitlines() == ["chunk_0.jsonl", "chunk_1.jsonl", "chunk_2.jsonl"]