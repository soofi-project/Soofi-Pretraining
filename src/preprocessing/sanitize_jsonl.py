#!/usr/bin/env python3
"""Sanitize JSONL by removing invalid control characters.

This is meant as a *fast* streaming pre-step before tokenization.

Why this exists
---------------
Megatron-LM's preprocess_data.py does `json.loads(json_line)` per line.
If a JSON string contains literal control characters (e.g. a raw TAB),
Python's JSON parser raises:

    json.decoder.JSONDecodeError: Invalid control character ...

This script rewrites the file by translating ASCII control bytes (0x00-0x1F)
to spaces (except LF '\n', which is the line delimiter). This generally
repairs otherwise-valid JSON objects whose text fields contain stray control
characters.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


def _build_translation_table() -> bytes:
    table = bytearray(range(256))

    # JSON strings must not contain literal control characters (0x00-0x1F).
    # We translate them to spaces. We keep LF (0x0A) because we stream by line.
    for b in range(0x00, 0x20):
        if b == 0x0A:  # '\n'
            continue
        table[b] = 0x20  # space

    return bytes(table)


@dataclass
class Stats:
    lines_in: int = 0
    lines_out: int = 0
    lines_modified: int = 0
    json_validate_failures: int = 0
    lines_skipped_invalid_json: int = 0
    lines_skipped_missing_text: int = 0
    lines_skipped_empty_text: int = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strip invalid control characters from JSONL")
    p.add_argument("--input", required=True, help="Input JSONL path")
    p.add_argument("--output", required=True, help="Output JSONL path")
    p.add_argument(
        "--validate-json",
        action="store_true",
        help="Parse each output line with json.loads to ensure validity (slower).",
    )
    p.add_argument(
        "--fail-on-invalid-json",
        action="store_true",
        help="With --validate-json: abort on the first line that still fails to parse.",
    )
    p.add_argument(
        "--skip-invalid-json",
        action="store_true",
        help="With --validate-json: skip lines that still fail to parse (recommended for large corpora).",
    )
    p.add_argument(
        "--progress-every",
        type=int,
        default=1_000_000,
        help="Print a progress message every N lines (0 disables).",
    )
    p.add_argument(
        "--stats-json",
        default=None,
        help="Optional path to write stats as JSON.",
    )
    p.add_argument(
        "--bad-lines-log",
        default=None,
        help="With --validate-json: append failing line numbers here.",
    )
    return p.parse_args()


def _write_stats(stats: Stats, path: Optional[str]) -> None:
    if not path:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(stats), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sanitize_jsonl(
    input_path: Path,
    output_path: Path,
    *,
    validate_json: bool,
    fail_on_invalid_json: bool,
    skip_invalid_json: bool,
    progress_every: int,
    stats_json: Optional[str],
    bad_lines_log: Optional[str],
) -> int:
    table = _build_translation_table()
    stats = Stats()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    bad_log_handle = None
    if validate_json and bad_lines_log:
        Path(bad_lines_log).parent.mkdir(parents=True, exist_ok=True)
        bad_log_handle = open(bad_lines_log, "a", encoding="utf-8")

    try:
        with input_path.open("rb", buffering=64 * 1024 * 1024) as src, output_path.open(
            "wb", buffering=64 * 1024 * 1024
        ) as dst:
            for line_no, raw in enumerate(src, start=1):
                stats.lines_in += 1

                sanitized = raw.translate(table)
                if sanitized != raw:
                    stats.lines_modified += 1

                parsed_obj = None
                if validate_json:
                    try:
                        try:
                            # json.loads accepts bytes and decodes as UTF-8.
                            parsed_obj = json.loads(sanitized)
                        except UnicodeDecodeError:
                            # Fall back to replacement decoding and validate that.
                            parsed_obj = json.loads(sanitized.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        stats.json_validate_failures += 1
                        if bad_log_handle is not None:
                            bad_log_handle.write(f"{line_no}\n")
                        if skip_invalid_json:
                            stats.lines_skipped_invalid_json += 1
                            continue
                        if fail_on_invalid_json:
                            raise

                if parsed_obj is not None:
                    if not isinstance(parsed_obj, dict) or "text" not in parsed_obj:
                        stats.lines_skipped_missing_text += 1
                        continue
                    text_value = parsed_obj.get("text")
                    if not isinstance(text_value, str) or text_value == "":
                        stats.lines_skipped_empty_text += 1
                        continue

                dst.write(sanitized)
                stats.lines_out += 1

                if progress_every and stats.lines_in % progress_every == 0:
                    print(
                        f"sanitize_jsonl: processed {stats.lines_in:,} lines "
                        f"(modified {stats.lines_modified:,}, invalid {stats.json_validate_failures:,})",
                        file=sys.stderr,
                        flush=True,
                    )

        _write_stats(stats, stats_json)
        return 0
    finally:
        if bad_log_handle is not None:
            bad_log_handle.close()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.output)

    if not in_path.is_file():
        raise SystemExit(f"Input not found: {in_path}")
    if os.path.abspath(in_path) == os.path.abspath(out_path):
        raise SystemExit("--output must be different from --input")

    rc = sanitize_jsonl(
        in_path,
        out_path,
        validate_json=bool(args.validate_json),
        fail_on_invalid_json=bool(args.fail_on_invalid_json),
        skip_invalid_json=bool(args.skip_invalid_json),
        progress_every=int(args.progress_every),
        stats_json=args.stats_json,
        bad_lines_log=args.bad_lines_log,
    )
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
