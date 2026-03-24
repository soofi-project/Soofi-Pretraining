#!/usr/bin/env python3
"""
Convert one Modalities DCP checkpoint directory to Hugging Face format.

This wrapper is designed for experiment layouts where the actual checkpoint
directory lives under `.../checkpoints/<checkpoint_name>` while the matching
Modalities YAML config sits one or more levels above it. The upstream
`modalities.conversion.gpt2.convert_gpt2` helper only auto-discovers configs in
the checkpoint directory or its parent, so this script stages a temporary view
with both the checkpoint and config side-by-side before calling the official
converter.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import cast

CHECKPOINT_NAME_PATTERN = re.compile(r"-seen_steps_(\d+)(?:-|$)")
PREFERRED_CONFIG_FILENAMES = (
    "config_warmstart.yaml",
    "config_cold.yaml",
    "config.yaml",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert one Modalities DCP checkpoint directory to Hugging Face format. "
            "The checkpoint selector can be an exact checkpoint directory name, a numeric "
            "seen_steps value, or the literal 'latest'."
        )
    )
    parser.add_argument(
        "input_path",
        help="Checkpoint root containing `eid_*` checkpoint directories and optionally `last_checkpoint_info.json`.",
    )
    parser.add_argument("output_path", help="Output root where the converted checkpoint will be written.")
    parser.add_argument(
        "checkpoint",
        help="Checkpoint selector: exact `eid_*` directory name, numeric `seen_steps`, or `latest`.",
    )
    parser.add_argument(
        "--config-path",
        help="Optional path to the Modalities YAML config. When omitted, the script auto-detects it.",
    )
    parser.add_argument(
        "--modalities-src",
        default=os.environ.get("MODALITIES_SRC", "/opt/modalities/src"),
        help="Path to the mounted Modalities source tree containing the `modalities` package.",
    )
    parser.add_argument("--num-testruns", type=int, default=0, help="Number of Modalities-vs-HF comparison runs.")
    parser.add_argument(
        "--device-id-modalities",
        "--device-modalities",
        dest="device_id_modalities",
        type=int,
        default=0,
        help="CUDA device index used for optional Modalities-side verification runs.",
    )
    parser.add_argument(
        "--device-hf",
        default="cpu",
        help="Device used for optional Hugging Face-side verification runs.",
    )
    parser.add_argument(
        "--model-key",
        default="model_raw",
        help="Model configuration key used when converting DCP checkpoints to a temporary torch checkpoint.",
    )
    args = parser.parse_args()
    if args.device_id_modalities < 0:
        parser.error("--device-id-modalities must be a non-negative CUDA device index.")
    return args


def extract_seen_steps(checkpoint_name: str) -> int | None:
    match = CHECKPOINT_NAME_PATTERN.search(checkpoint_name)
    return int(match.group(1)) if match else None


def is_checkpoint_root(path: Path) -> bool:
    if not path.is_dir():
        return False
    if (path / "last_checkpoint_info.json").is_file():
        return True
    return any(child.is_dir() and child.name.startswith("eid_") for child in path.iterdir())


def discover_checkpoint_roots(input_path: Path) -> list[Path]:
    checkpoint_roots: list[Path] = []
    if is_checkpoint_root(input_path):
        checkpoint_roots.append(input_path.resolve())

    for candidate in input_path.rglob("checkpoints"):
        if is_checkpoint_root(candidate):
            checkpoint_roots.append(candidate.resolve())

    unique_checkpoint_roots = sorted(dict.fromkeys(checkpoint_roots))
    if unique_checkpoint_roots:
        return unique_checkpoint_roots

    raise SystemExit(
        "Could not find any Modalities checkpoint roots under: "
        f"{input_path}. Expected a `checkpoints` directory containing `eid_*` folders."
    )


def resolve_latest_checkpoint_name(checkpoints_root: Path) -> str:
    latest_file = checkpoints_root / "last_checkpoint_info.json"
    if not latest_file.is_file():
        raise SystemExit(f"Latest checkpoint file not found: {latest_file}")

    payload = json.loads(latest_file.read_text(encoding="utf-8"))
    checkpoint_folder_path = payload.get("checkpoint_folder_path")
    if not isinstance(checkpoint_folder_path, str) or not checkpoint_folder_path:
        raise SystemExit(f"Invalid `checkpoint_folder_path` in: {latest_file}")

    checkpoint_name = Path(checkpoint_folder_path).name
    if not checkpoint_name:
        raise SystemExit(f"Could not resolve checkpoint name from: {checkpoint_folder_path}")
    return checkpoint_name


def list_checkpoint_dirs(checkpoints_root: Path) -> list[Path]:
    checkpoint_dirs = [path for path in checkpoints_root.iterdir() if path.is_dir() and path.name.startswith("eid_")]
    checkpoint_dirs.sort(key=lambda path: ((extract_seen_steps(path.name) or -1), path.name))
    return checkpoint_dirs


def select_canonical_checkpoint_dirs(checkpoint_roots: list[Path]) -> dict[int, tuple[Path, Path]]:
    canonical_by_seen_steps: dict[int, tuple[Path, Path]] = {}
    for checkpoint_root in checkpoint_roots:
        for checkpoint_dir in list_checkpoint_dirs(checkpoint_root):
            seen_steps = extract_seen_steps(checkpoint_dir.name)
            if seen_steps is None:
                continue
            existing = canonical_by_seen_steps.get(seen_steps)
            candidate = (checkpoint_root, checkpoint_dir)
            if existing is None or str(candidate[1]) < str(existing[1]):
                canonical_by_seen_steps[seen_steps] = candidate
    return canonical_by_seen_steps


def resolve_checkpoint_dir(input_path: Path, checkpoint_selector: str) -> tuple[Path, Path]:
    checkpoint_roots = discover_checkpoint_roots(input_path)
    canonical_by_seen_steps = select_canonical_checkpoint_dirs(checkpoint_roots)

    if checkpoint_selector == "latest":
        latest_matches: list[tuple[int, str, Path, Path]] = []
        for checkpoint_root in checkpoint_roots:
            checkpoint_name = resolve_latest_checkpoint_name(checkpoint_root)
            checkpoint_dir = checkpoint_root / checkpoint_name
            if not checkpoint_dir.is_dir():
                raise SystemExit(f"Latest checkpoint directory not found: {checkpoint_dir}")
            latest_matches.append(
                (extract_seen_steps(checkpoint_name) or -1, str(checkpoint_dir), checkpoint_root, checkpoint_dir)
            )

        _, _, checkpoint_root, checkpoint_dir = max(latest_matches)
        return checkpoint_root, checkpoint_dir

    exact_matches = [
        (checkpoint_root, checkpoint_root / checkpoint_selector)
        for checkpoint_root in checkpoint_roots
        if (checkpoint_root / checkpoint_selector).is_dir()
    ]
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        raise SystemExit(
            "Multiple checkpoint directories matched that exact name. Pass a more specific input path. Matches: "
            + ", ".join(str(checkpoint_dir) for _, checkpoint_dir in exact_matches)
        )

    if checkpoint_selector.isdigit():
        target_steps = int(checkpoint_selector)
        match = canonical_by_seen_steps.get(target_steps)
        if match is not None:
            return match
        if target_steps not in canonical_by_seen_steps:
            raise SystemExit(f"No checkpoint directory with seen_steps={target_steps} found under: {input_path}")

    raise SystemExit(f"Checkpoint not found: {checkpoint_selector}")


def find_config_path(
    input_path: Path,
    checkpoints_root: Path,
    checkpoint_dir: Path,
    explicit_config_path: str | None,
) -> Path:
    if explicit_config_path:
        config_path = Path(explicit_config_path)
        if not config_path.is_file():
            raise SystemExit(f"Config path not found: {config_path}")
        return config_path.resolve()

    candidate_dirs = [
        checkpoint_dir,
        checkpoints_root,
        checkpoints_root.parent,
        checkpoints_root.parent.parent,
        input_path,
    ]

    candidate_dirs = list(dict.fromkeys(directory.resolve() for directory in candidate_dirs if directory.is_dir()))

    for directory in candidate_dirs:
        for filename in PREFERRED_CONFIG_FILENAMES:
            candidate = directory / filename
            if candidate.is_file():
                return candidate.resolve()

    discovered_candidates: list[Path] = []
    for directory in candidate_dirs:
        if not directory.is_dir():
            continue
        discovered_candidates.extend(sorted(directory.glob("*.yaml")))
        discovered_candidates.extend(sorted(directory.glob("*.yml")))

    unique_candidates = list(dict.fromkeys(path.resolve() for path in discovered_candidates if path.is_file()))
    if len(unique_candidates) == 1:
        return unique_candidates[0]
    if not unique_candidates:
        raise SystemExit(
            "Could not auto-detect a Modalities config YAML near the checkpoint root. Pass --config-path explicitly."
        )

    raise SystemExit(
        "Multiple config candidates found. Pass --config-path explicitly. Candidates: "
        + ", ".join(str(path) for path in unique_candidates)
    )


def symlink_or_copy(source: Path, destination: Path) -> None:
    try:
        os.symlink(source, destination, target_is_directory=source.is_dir())
    except OSError:
        if source.is_dir():
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)


def stage_inputs(checkpoint_dir: Path, config_path: Path) -> tuple[tempfile.TemporaryDirectory[str], Path]:
    temporary_directory = tempfile.TemporaryDirectory(prefix="modalities-hf-conversion-")
    staging_root = Path(temporary_directory.name) / "checkpoints"
    staging_root.mkdir(parents=True, exist_ok=True)

    staged_checkpoint_dir = staging_root / checkpoint_dir.name
    staged_config_path = staging_root / config_path.name
    symlink_or_copy(checkpoint_dir, staged_checkpoint_dir)
    symlink_or_copy(config_path, staged_config_path)
    return temporary_directory, staged_checkpoint_dir


def prepare_modalities_imports(modalities_src: Path) -> None:
    if not modalities_src.is_dir():
        raise SystemExit(f"Modalities source path not found: {modalities_src}")

    modalities_src_str = str(modalities_src.resolve())
    if modalities_src_str not in sys.path:
        sys.path.insert(0, modalities_src_str)


def prepare_runtime_environment() -> None:
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")


def main() -> None:
    args = parse_args()

    input_path = Path(args.input_path).resolve()
    if not input_path.is_dir():
        raise SystemExit(f"Input path not found: {input_path}")

    checkpoints_root, checkpoint_dir = resolve_checkpoint_dir(input_path, args.checkpoint)
    config_path = find_config_path(input_path, checkpoints_root, checkpoint_dir, args.config_path)
    export_dir = (Path(args.output_path).resolve() / checkpoint_dir.name)
    export_dir.mkdir(parents=True, exist_ok=True)

    prepare_modalities_imports(Path(args.modalities_src))
    prepare_runtime_environment()

    convert_gpt2_module = importlib.import_module("modalities.conversion.gpt2.convert_gpt2")
    convert_gpt2_dcp = cast(Callable[..., None], getattr(convert_gpt2_module, "convert_gpt2_dcp"))

    print(f"Input path:      {input_path}")
    print(f"Checkpoint root: {checkpoints_root}")
    print(f"Checkpoint dir:  {checkpoint_dir}")
    print(f"Config path:     {config_path}")
    print(f"Export dir:      {export_dir}")
    print(f"Test runs:       {args.num_testruns}")

    temporary_directory, staged_checkpoint_dir = stage_inputs(checkpoint_dir, config_path)
    try:
        convert_gpt2_dcp(
            str(staged_checkpoint_dir),
            str(export_dir),
            num_testruns=args.num_testruns,
            device_id_modalities=args.device_id_modalities,
            device_hf=args.device_hf,
            model_key=args.model_key,
        )
    finally:
        temporary_directory.cleanup()

    print(f"Conversion complete: {export_dir}")


if __name__ == "__main__":
    main()