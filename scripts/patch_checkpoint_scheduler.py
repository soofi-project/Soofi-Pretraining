#!/usr/bin/env python3
"""Patch LR scheduler settings stored alongside a Megatron-Bridge checkpoint.

This script updates the human-readable config snapshot in ``run_config.yaml``,
the serialized scheduler state in ``common.pt``, and distributed-optimizer
param-group LR fields inside ``__*.distcp`` shard files.

It can also extract desired values from a recipe file that contains literal
assignments such as ``config.optimizer.lr = 1e-5``.

Important limitation:
The distcp patching path rewrites shard-local optimizer objects in place. That
is safe for LR-only updates because the serialized object size stays unchanged
for float replacements such as ``0.001 -> 1e-5``. If a requested update changes
the serialized byte length, the script aborts instead of rewriting checkpoint
metadata.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, cast

import torch
import yaml
from torch.distributed.checkpoint.metadata import BytesStorageMetadata
from torch.distributed.checkpoint.filesystem import FileSystemReader


RUN_CONFIG_FIELDS = {
    "max_lr": ("optimizer", "lr"),
    "min_lr": ("optimizer", "min_lr"),
    "lr_decay_style": ("scheduler", "lr_decay_style"),
    "lr_warmup_iters": ("scheduler", "lr_warmup_iters"),
    "lr_wsd_decay_iters": ("scheduler", "lr_wsd_decay_iters"),
    "lr_wsd_decay_style": ("scheduler", "lr_wsd_decay_style"),
    "override_opt_param_scheduler": ("scheduler", "override_opt_param_scheduler"),
    "use_checkpoint_opt_param_scheduler": ("scheduler", "use_checkpoint_opt_param_scheduler"),
}

RECIPE_TO_PATCH_KEYS = {
    "config.optimizer.lr": "max_lr",
    "config.optimizer.min_lr": "min_lr",
    "config.scheduler.lr_decay_style": "lr_decay_style",
    "config.scheduler.lr_warmup_iters": "lr_warmup_iters",
    "config.scheduler.lr_wsd_decay_iters": "lr_wsd_decay_iters",
    "config.scheduler.lr_wsd_decay_style": "lr_wsd_decay_style",
    "config.scheduler.override_opt_param_scheduler": "override_opt_param_scheduler",
    "config.scheduler.use_checkpoint_opt_param_scheduler": "use_checkpoint_opt_param_scheduler",
}

COMMON_PT_AUTO_FIELDS = {
    "max_lr": "max_lr",
    "min_lr": "min_lr",
    "lr_decay_style": "lr_decay_style",
}


def make_any_dict() -> dict[str, Any]:
    return {}


def make_str_dict() -> dict[str, str]:
    return {}


@dataclass
class PatchPlan:
    run_config_updates: dict[str, Any] = field(default_factory=make_any_dict)
    common_pt_updates: dict[str, Any] = field(default_factory=make_any_dict)
    optimizer_group_lr: float | None = None
    sources: dict[str, str] = field(default_factory=make_str_dict)


@dataclass(frozen=True)
class DistcpEntry:
    key: str
    relative_path: str
    offset: int
    length: int


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_key_value(entry: str) -> tuple[str, Any]:
    if "=" not in entry:
        raise argparse.ArgumentTypeError(f"Expected KEY=VALUE, got: {entry}")
    key, raw_value = entry.split("=", 1)
    key = key.strip()
    if not key:
        raise argparse.ArgumentTypeError(f"Missing KEY in: {entry}")
    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:
        raise argparse.ArgumentTypeError(f"Could not parse value for {key}: {exc}") from exc
    return key, value


def literal_value(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = literal_value(node.operand)
        return -operand if isinstance(node.op, ast.USub) else operand
    raise ValueError(f"Non-literal value: {ast.dump(node)}")


def attr_chain(node: ast.AST) -> str | None:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return ".".join(reversed(parts))
    return None


def extract_recipe_updates(recipe_path: Path) -> dict[str, Any]:
    tree = ast.parse(recipe_path.read_text())
    extracted: dict[str, Any] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = literal_value(node.value)
        except ValueError:
            continue
        for target in node.targets:
            chain = attr_chain(target)
            if chain in RECIPE_TO_PATCH_KEYS:
                extracted[RECIPE_TO_PATCH_KEYS[chain]] = value
    return extracted


def ensure_parent(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    child = mapping.get(key)
    if child is None:
        child = {}
        mapping[key] = child
    if not isinstance(child, dict):
        raise TypeError(f"Expected {key!r} to be a mapping, got {type(child).__name__}")
    return cast(dict[str, Any], child)


def nested_get(mapping: dict[str, Any], path: tuple[str, str]) -> Any:
    parent = mapping.get(path[0], {})
    if not isinstance(parent, dict):
        return None
    return cast(dict[str, Any], parent).get(path[1])


def backup_file(path: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_path = path.with_name(f"{path.name}.{timestamp}.bak")
    shutil.copy2(path, backup_path)
    return backup_path


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected {path} to contain a mapping")
    return cast(dict[str, Any], data)


def dump_yaml(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def build_patch_plan(args: argparse.Namespace) -> PatchPlan:
    plan = PatchPlan()

    if args.recipe is not None:
        recipe_updates = extract_recipe_updates(args.recipe)
        for key, value in recipe_updates.items():
            if key in RUN_CONFIG_FIELDS:
                plan.run_config_updates[key] = value
                plan.sources[key] = f"recipe:{args.recipe.name}"
            if key in COMMON_PT_AUTO_FIELDS:
                plan.common_pt_updates[COMMON_PT_AUTO_FIELDS[key]] = value
                plan.sources[COMMON_PT_AUTO_FIELDS[key]] = f"recipe:{args.recipe.name}"

    cli_updates = {
        "max_lr": args.max_lr,
        "min_lr": args.min_lr,
        "lr_decay_style": args.lr_decay_style,
        "lr_warmup_iters": args.lr_warmup_iters,
        "lr_wsd_decay_iters": args.lr_wsd_decay_iters,
        "lr_wsd_decay_style": args.lr_wsd_decay_style,
        "override_opt_param_scheduler": args.override_opt_param_scheduler,
        "use_checkpoint_opt_param_scheduler": args.use_checkpoint_opt_param_scheduler,
    }
    for key, value in cli_updates.items():
        if value is None:
            continue
        plan.run_config_updates[key] = value
        plan.sources[key] = "cli"
        if key in COMMON_PT_AUTO_FIELDS:
            common_key = COMMON_PT_AUTO_FIELDS[key]
            plan.common_pt_updates[common_key] = value
            plan.sources[common_key] = "cli"

    for key, value in args.scheduler_state:
        plan.common_pt_updates[key] = value
        plan.sources[key] = "cli:scheduler-state"

    plan.optimizer_group_lr = args.optimizer_group_lr
    if plan.optimizer_group_lr is None and "max_lr" in plan.run_config_updates:
        plan.optimizer_group_lr = float(plan.run_config_updates["max_lr"])

    return plan


def serialize_torch_object(value: Any) -> bytes:
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


def iter_param_group_lists(obj: Any) -> Iterator[list[dict[str, Any]]]:
    if isinstance(obj, dict):
        mapping = cast(dict[str, Any], obj)
        param_groups = mapping.get("param_groups")
        if isinstance(param_groups, list):
            typed_param_groups: list[dict[str, Any]] = []
            for group in cast(list[Any], param_groups):
                if isinstance(group, dict):
                    typed_param_groups.append(cast(dict[str, Any], group))
            yield typed_param_groups
        for value in mapping.values():
            yield from iter_param_group_lists(value)
    elif isinstance(obj, list):
        for item in cast(list[Any], obj):
            yield from iter_param_group_lists(item)


def patch_optimizer_state_object(
    obj: Any,
    *,
    max_lr: float | None,
    min_lr: float | None,
    optimizer_group_lr: float | None,
) -> int:
    patched_groups = 0
    for param_groups in iter_param_group_lists(obj):
        for param_group in param_groups:
            changed = False
            if max_lr is not None and "max_lr" in param_group:
                param_group["max_lr"] = max_lr
                changed = True
            if min_lr is not None and "min_lr" in param_group:
                param_group["min_lr"] = min_lr
                changed = True
            if optimizer_group_lr is not None and "lr" in param_group:
                param_group["lr"] = optimizer_group_lr
                changed = True
            if changed:
                patched_groups += 1
    return patched_groups


def get_distcp_optimizer_entries(checkpoint_dir: Path) -> tuple[list[DistcpEntry], set[str]]:
    reader = FileSystemReader(checkpoint_dir)
    metadata = reader.read_metadata()

    entries: list[DistcpEntry] = []
    referenced_files: set[str] = set()
    for index, storage_info in metadata.storage_data.items():
        referenced_files.add(storage_info.relative_path)
        if ".optimizer/shard_" not in index.fqn:
            continue
        state_metadata = metadata.state_dict_metadata.get(index.fqn)
        if not isinstance(state_metadata, BytesStorageMetadata):
            continue
        entries.append(
            DistcpEntry(
                key=index.fqn,
                relative_path=storage_info.relative_path,
                offset=storage_info.offset,
                length=storage_info.length,
            )
        )

    entries.sort(key=lambda entry: (entry.relative_path, entry.offset, entry.key))
    return entries, referenced_files


def read_distcp_object(checkpoint_dir: Path, entry: DistcpEntry) -> Any:
    path = checkpoint_dir / entry.relative_path
    with path.open("rb") as handle:
        handle.seek(entry.offset)
        data = handle.read(entry.length)
    if len(data) != entry.length:
        raise IOError(
            f"Expected {entry.length} bytes for {entry.key} in {path}, got {len(data)}"
        )
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


def print_distcp_summary(checkpoint_dir: Path) -> None:
    try:
        entries, referenced_files = get_distcp_optimizer_entries(checkpoint_dir)
    except Exception as exc:
        print(f"distcp optimizer state: unavailable ({exc})")
        return

    if not entries:
        print("distcp optimizer state: no optimizer object entries found")
        return

    present_files = sorted(path.name for path in checkpoint_dir.glob("__*.distcp"))
    missing_files = sorted(referenced_files - set(present_files))
    print("distcp optimizer state")
    print(f"  optimizer object entries: {len(entries)}")
    print(f"  distcp files present: {len(present_files)}")
    if missing_files:
        print(f"  missing distcp files referenced by metadata: {len(missing_files)}")

    sample_entry = next((entry for entry in entries if (checkpoint_dir / entry.relative_path).exists()), None)
    if sample_entry is None:
        return

    obj = read_distcp_object(checkpoint_dir, sample_entry)
    for param_groups in iter_param_group_lists(obj):
        if not param_groups:
            continue
        sample_group = param_groups[0]
        subset = {
            key: sample_group.get(key)
            for key in ["lr", "max_lr", "min_lr", "lr_mult", "wd_mult", "weight_decay"]
            if key in sample_group
        }
        print(f"  sample entry: {sample_entry.key}")
        print(f"  sample param group: {subset}")
        break


def print_relevant_state(checkpoint_dir: Path) -> None:
    run_config_path = checkpoint_dir / "run_config.yaml"
    common_pt_path = checkpoint_dir / "common.pt"
    train_state_path = checkpoint_dir / "train_state.pt"

    if run_config_path.exists():
        run_config = load_yaml(run_config_path)
        print("run_config.yaml")
        for patch_key, path in RUN_CONFIG_FIELDS.items():
            print(f"  {patch_key}: {nested_get(run_config, path)!r}")
    else:
        print("run_config.yaml: missing")

    if common_pt_path.exists():
        common = torch.load(common_pt_path, map_location="cpu")
        scheduler_state = common.get("opt_param_scheduler", {})
        print("common.pt")
        for key in [
            "max_lr",
            "min_lr",
            "lr_decay_style",
            "lr_warmup_steps",
            "lr_decay_steps",
            "num_steps",
            "start_wd",
            "end_wd",
            "wd_incr_steps",
            "wd_incr_style",
        ]:
            print(f"  {key}: {scheduler_state.get(key)!r}")
    else:
        print("common.pt: missing")

    print_distcp_summary(checkpoint_dir)

    if train_state_path.exists():
        train_state = torch.load(train_state_path, map_location="cpu")
        step = train_state.get("step")
        if hasattr(step, "item"):
            step = step.item()
        print(f"train_state.pt\n  step: {step!r}")
    else:
        print("train_state.pt: missing")


def print_distcp_warning(checkpoint_dir: Path, run_config: dict[str, Any] | None) -> None:
    optimizer_cfg: dict[str, Any] = {}
    if isinstance(run_config, dict):
        optimizer_cfg_raw = run_config.get("optimizer", {})
        if isinstance(optimizer_cfg_raw, dict):
            optimizer_cfg = cast(dict[str, Any], optimizer_cfg_raw)
    uses_distributed_optimizer = bool(optimizer_cfg.get("use_distributed_optimizer"))
    distcp_files = sorted(checkpoint_dir.glob("__*.distcp"))
    if not uses_distributed_optimizer:
        return

    print("warning:")
    if distcp_files:
        print(
            "  checkpoint uses the distributed optimizer and distcp shard files are present. "
            "This script will patch optimizer param-group LR fields inside the present shard files."
        )
    else:
        print(
            "  checkpoint uses the distributed optimizer, but the distcp shard files are not in this sample. "
            "Only run_config.yaml and common.pt can be patched here."
        )
    print(
        "  A complete checkpoint requires all shard files referenced by the metadata to be present for full patch coverage."
    )


def apply_distcp_optimizer_updates(
    checkpoint_dir: Path,
    *,
    max_lr: float | None,
    min_lr: float | None,
    optimizer_group_lr: float | None,
    dry_run: bool,
    create_backup: bool,
) -> None:
    if max_lr is None and min_lr is None and optimizer_group_lr is None:
        return

    entries, referenced_files = get_distcp_optimizer_entries(checkpoint_dir)
    if not entries:
        return

    present_files = {path.name for path in checkpoint_dir.glob("__*.distcp")}
    missing_files = sorted(referenced_files - present_files)
    if missing_files:
        print(
            f"warning: {len(missing_files)} distcp files referenced by metadata are missing; "
            "only present optimizer shard files will be patched"
        )

    planned_changes: list[tuple[DistcpEntry, int, int]] = []
    for entry in entries:
        path = checkpoint_dir / entry.relative_path
        if not path.exists():
            continue

        obj = read_distcp_object(checkpoint_dir, entry)
        original_bytes = serialize_torch_object(obj)
        if len(original_bytes) != entry.length:
            raise RuntimeError(
                f"Serialized size mismatch before patch for {entry.key}: "
                f"metadata has {entry.length} bytes but torch.save produced {len(original_bytes)}"
            )

        patched_groups = patch_optimizer_state_object(
            obj,
            max_lr=max_lr,
            min_lr=min_lr,
            optimizer_group_lr=optimizer_group_lr,
        )
        if patched_groups == 0:
            continue

        patched_bytes = serialize_torch_object(obj)
        if len(patched_bytes) != entry.length:
            raise RuntimeError(
                f"Patched bytes for {entry.key} changed length from {entry.length} to {len(patched_bytes)}. "
                "In-place distcp patching only supports equal-length updates."
            )
        planned_changes.append((entry, patched_groups, len(patched_bytes)))

    if not planned_changes:
        print("planned updates for distcp optimizer state: none")
        return

    print("planned updates for distcp optimizer state:")
    for entry, patched_groups, _ in planned_changes:
        print(f"  {entry.relative_path} :: {entry.key} -> patched {patched_groups} param groups")

    if dry_run:
        return

    backed_up_files: set[Path] = set()
    for entry, _, _ in planned_changes:
        path = checkpoint_dir / entry.relative_path
        if create_backup and path not in backed_up_files:
            backup = backup_file(path)
            backed_up_files.add(path)
            print(f"backup: {backup}")

        obj = read_distcp_object(checkpoint_dir, entry)
        patch_optimizer_state_object(
            obj,
            max_lr=max_lr,
            min_lr=min_lr,
            optimizer_group_lr=optimizer_group_lr,
        )
        patched_bytes = serialize_torch_object(obj)
        if len(patched_bytes) != entry.length:
            raise RuntimeError(
                f"Patched bytes for {entry.key} changed length from {entry.length} to {len(patched_bytes)}."
            )

        with path.open("r+b") as handle:
            handle.seek(entry.offset)
            handle.write(patched_bytes)


def apply_run_config_updates(path: Path, updates: dict[str, Any], dry_run: bool, create_backup: bool) -> None:
    if not path.exists() or not updates:
        return

    data = load_yaml(path)
    print("planned updates for run_config.yaml:")
    for patch_key, value in updates.items():
        path_tuple = RUN_CONFIG_FIELDS[patch_key]
        current = nested_get(data, path_tuple)
        print(f"  {path_tuple[0]}.{path_tuple[1]}: {current!r} -> {value!r}")
        parent = ensure_parent(data, path_tuple[0])
        parent[path_tuple[1]] = value

    if dry_run:
        return
    if create_backup:
        backup = backup_file(path)
        print(f"backup: {backup}")
    dump_yaml(path, data)


def apply_common_pt_updates(path: Path, updates: dict[str, Any], dry_run: bool, create_backup: bool) -> None:
    if not path.exists() or not updates:
        return

    state = torch.load(path, map_location="cpu")
    scheduler_state = state.get("opt_param_scheduler")
    if not isinstance(scheduler_state, dict):
        raise TypeError(f"Expected opt_param_scheduler dict in {path}")
    scheduler_state = cast(dict[str, Any], scheduler_state)

    print("planned updates for common.pt opt_param_scheduler:")
    for key, value in updates.items():
        current = scheduler_state.get(key)
        print(f"  {key}: {current!r} -> {value!r}")
        scheduler_state[key] = value

    if dry_run:
        return
    if create_backup:
        backup = backup_file(path)
        print(f"backup: {backup}")
    torch.save(state, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint_dir",
        nargs="?",
        default=Path(__file__).resolve().parent,
        type=Path,
        help="Checkpoint metadata directory. Defaults to the directory containing this script.",
    )
    parser.add_argument("--recipe", type=Path, help="Recipe file to extract literal scheduler settings from.")
    parser.add_argument("--max-lr", type=float, help="Patch optimizer.lr in run_config and max_lr in common.pt.")
    parser.add_argument("--min-lr", type=float, help="Patch optimizer.min_lr in run_config and min_lr in common.pt.")
    parser.add_argument("--lr-decay-style", help="Patch scheduler.lr_decay_style in run_config and common.pt.")
    parser.add_argument("--lr-warmup-iters", type=int, help="Patch scheduler.lr_warmup_iters in run_config.yaml.")
    parser.add_argument("--lr-wsd-decay-iters", type=int, help="Patch scheduler.lr_wsd_decay_iters in run_config.yaml.")
    parser.add_argument("--lr-wsd-decay-style", help="Patch scheduler.lr_wsd_decay_style in run_config.yaml.")
    parser.add_argument(
        "--override-opt-param-scheduler",
        type=parse_bool,
        help="Patch scheduler.override_opt_param_scheduler in run_config.yaml.",
    )
    parser.add_argument(
        "--use-checkpoint-opt-param-scheduler",
        type=parse_bool,
        help="Patch scheduler.use_checkpoint_opt_param_scheduler in run_config.yaml.",
    )
    parser.add_argument(
        "--optimizer-group-lr",
        type=float,
        help="Patch the current lr stored in distributed optimizer param groups. Defaults to --max-lr or recipe optimizer.lr.",
    )
    parser.add_argument(
        "--scheduler-state",
        metavar="KEY=VALUE",
        type=parse_key_value,
        action="append",
        default=[],
        help="Patch an arbitrary key inside common.pt['opt_param_scheduler'].",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print changes without modifying files.")
    parser.add_argument("--no-backup", action="store_true", help="Do not create .bak files before writing.")
    parser.add_argument("--print-only", action="store_true", help="Only print the current checkpoint scheduler state.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_dir = args.checkpoint_dir.resolve()

    print(f"checkpoint_dir: {checkpoint_dir}")
    print_relevant_state(checkpoint_dir)

    run_config_path = checkpoint_dir / "run_config.yaml"
    run_config = load_yaml(run_config_path) if run_config_path.exists() else None
    print_distcp_warning(checkpoint_dir, run_config)

    if args.print_only:
        return

    plan = build_patch_plan(args)
    if not plan.run_config_updates and not plan.common_pt_updates:
        raise SystemExit("No patch values provided. Use --recipe, explicit flags, or --scheduler-state.")

    print("sources:")
    print(json.dumps(plan.sources, indent=2, sort_keys=True))
    if plan.optimizer_group_lr is not None:
        print(f"optimizer group lr source value: {plan.optimizer_group_lr!r}")

    create_backup = not args.no_backup and not args.dry_run
    apply_run_config_updates(
        checkpoint_dir / "run_config.yaml",
        plan.run_config_updates,
        dry_run=args.dry_run,
        create_backup=create_backup,
    )
    apply_common_pt_updates(
        checkpoint_dir / "common.pt",
        plan.common_pt_updates,
        dry_run=args.dry_run,
        create_backup=create_backup,
    )
    apply_distcp_optimizer_updates(
        checkpoint_dir,
        max_lr=plan.common_pt_updates.get("max_lr"),
        min_lr=plan.common_pt_updates.get("min_lr"),
        optimizer_group_lr=plan.optimizer_group_lr,
        dry_run=args.dry_run,
        create_backup=create_backup,
    )

    if args.dry_run:
        print("dry-run complete")
    else:
        print("patch complete")


if __name__ == "__main__":
    main()