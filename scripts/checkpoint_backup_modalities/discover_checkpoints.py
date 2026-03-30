#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CHECKPOINT_ID_PATTERN = re.compile(r"^(eid_.*-seen_steps_\d+-seen_tokens_\d+-target_steps_\d+-target_tokens_\d+)$")
LATEST_PATTERN = re.compile(r"-seen_steps_(\d+)(?:-|$)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Discover finished Modalities checkpoints under a run root, experiment directory, "
            "or checkpoints directory, and emit canonical scheduler records."
        )
    )
    parser.add_argument("input_path", help="Modalities run root, experiment directory, or checkpoints directory.")
    return parser.parse_args()


def is_checkpoint_root(path: Path) -> bool:
    if not path.is_dir():
        return False
    if (path / "last_checkpoint_info.json").is_file():
        return True
    return any(child.is_dir() and child.name.startswith("eid_") for child in path.iterdir())


def discover_checkpoint_roots(input_path: Path) -> list[Path]:
    checkpoint_roots: list[Path] = []
    if is_checkpoint_root(input_path):
        checkpoint_roots.append(input_path)

    for candidate in input_path.rglob("checkpoints"):
        if is_checkpoint_root(candidate):
            checkpoint_roots.append(candidate.resolve())

    return sorted(dict.fromkeys(checkpoint_roots))


def extract_latest_seen_steps(checkpoint_root: Path) -> int | None:
    latest_file = checkpoint_root / "last_checkpoint_info.json"
    if not latest_file.is_file():
        return None

    payload = json.loads(latest_file.read_text(encoding="utf-8"))
    checkpoint_folder_path = payload.get("checkpoint_folder_path")
    if not isinstance(checkpoint_folder_path, str) or not checkpoint_folder_path:
        return None

    latest_name = Path(checkpoint_folder_path).name
    latest_match = LATEST_PATTERN.search(latest_name)
    if latest_match is None:
        return None

    return int(latest_match.group(1))


def resolve_checkpoint_id(checkpoint_name: str) -> str:
    checkpoint_id_match = CHECKPOINT_ID_PATTERN.match(checkpoint_name)
    if checkpoint_id_match is None:
        return checkpoint_name
    return checkpoint_id_match.group(1)


def build_checkpoint_entries(input_path: Path) -> list[dict[str, str | int]]:
    canonical_by_checkpoint_id: dict[str, dict[str, str | int]] = {}

    for checkpoint_root in discover_checkpoint_roots(input_path):
        latest_seen_steps = extract_latest_seen_steps(checkpoint_root)
        if latest_seen_steps is None:
            continue

        for checkpoint_dir in checkpoint_root.iterdir():
            if not checkpoint_dir.is_dir() or not checkpoint_dir.name.startswith("eid_"):
                continue

            latest_candidate = LATEST_PATTERN.search(checkpoint_dir.name)
            if latest_candidate is None:
                continue

            seen_steps = int(latest_candidate.group(1))
            if seen_steps > latest_seen_steps:
                continue

            relative_path = checkpoint_dir.relative_to(input_path)
            checkpoint_id = resolve_checkpoint_id(checkpoint_dir.name)
            candidate = {
                "checkpoint_id": checkpoint_id,
                "relative_path": str(relative_path),
                "checkpoint_root": str(checkpoint_root),
                "checkpoint_dir_name": checkpoint_dir.name,
                "checkpoint_dir": str(checkpoint_dir),
                "seen_steps": seen_steps,
            }
            existing = canonical_by_checkpoint_id.get(checkpoint_id)
            if existing is None or str(candidate["relative_path"]) < str(existing["relative_path"]):
                canonical_by_checkpoint_id[checkpoint_id] = candidate

    return sorted(
        canonical_by_checkpoint_id.values(),
        key=lambda value: (int(value["seen_steps"]), str(value["checkpoint_dir_name"]), str(value["relative_path"])),
    )


def main() -> int:
    args = parse_args()
    input_path = Path(args.input_path).resolve()

    if not input_path.is_dir():
        raise SystemExit(f"Input path not found: {input_path}")

    for item in build_checkpoint_entries(input_path):
        print(
            "\t".join(
                [
                    str(item["checkpoint_id"]),
                    str(item["seen_steps"]),
                    str(item["relative_path"]),
                    str(item["checkpoint_root"]),
                    str(item["checkpoint_dir_name"]),
                    str(item["checkpoint_dir"]),
                ]
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
