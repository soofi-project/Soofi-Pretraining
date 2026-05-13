#!/usr/bin/env python3
"""Merge Megatron-Bridge checkpoints from a YAML merge plan.

This implementation parses a YAML config, resolves several weighting schemes,
inspects torch distributed checkpoint metadata, checks input compatibility, and
writes a merge manifest. The functional ``same_layout_dcp`` backend rewrites
matching serialized tensor chunks in a copied reference checkpoint. The
architecture-aware ``bridge_sharded`` backend is reserved for a future pass.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import torch
import yaml
from torch.distributed.checkpoint.filesystem import FileSystemReader
from torch.distributed.checkpoint.metadata import TensorStorageMetadata


SUPPORTED_WEIGHT_SCHEMES = {"manual", "uniform", "exponential", "score_softmax", "task_vector"}
SUPPORTED_BACKENDS = {"bridge_sharded", "same_layout_dcp"}
DEFAULT_MANIFEST_NAME = "merge_manifest.json"
DEFAULT_CONFIG_COPY_NAME = "merge_config.yaml"


def make_any_dict() -> dict[str, Any]:
    return {}


@dataclass(frozen=True)
class CheckpointSpec:
    path: Path
    name: str
    weight: float | None = None
    score: float | None = None
    role: str | None = None
    metadata: dict[str, Any] = field(default_factory=make_any_dict)


@dataclass(frozen=True)
class OutputConfig:
    path: Path
    overwrite: bool = False
    reference: str | None = None
    write_manifest: bool = True
    copy_config: bool = True


@dataclass(frozen=True)
class WeightsConfig:
    scheme: str = "manual"
    normalize: bool = True
    allow_negative: bool = False
    decay: float | None = None
    half_life: float | None = None
    temperature: float = 1.0
    higher_is_better: bool = True


@dataclass(frozen=True)
class MergeConfig:
    backend: str = "bridge_sharded"
    include_optimizer: bool = False
    accumulation_dtype: str = "float32"
    device: str = "cpu"
    strict: bool = True


@dataclass(frozen=True)
class VerificationConfig:
    load_check: bool = False
    sample_tensors: int = 8
    checksum_tensors: int = 0


@dataclass(frozen=True)
class MergePlanConfig:
    output: OutputConfig
    checkpoints: list[CheckpointSpec]
    weights: WeightsConfig
    merge: MergeConfig
    state_policy: dict[str, Any] = field(default_factory=make_any_dict)
    runtime: dict[str, Any] = field(default_factory=make_any_dict)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    raw: dict[str, Any] = field(default_factory=make_any_dict)


@dataclass(frozen=True)
class TensorSummary:
    key: str
    dtype: str
    shape: list[int]
    chunks: int


@dataclass(frozen=True)
class TensorChunkEntry:
    key: str
    offsets: tuple[int, ...] | None
    relative_path: str
    file_offset: int
    length: int


@dataclass(frozen=True)
class CheckpointSummary:
    path: Path
    name: str
    metadata_json: dict[str, Any]
    tensor_count: int
    bytes_count: int
    storage_entry_count: int
    referenced_distcp_files: list[str]
    present_distcp_files: list[str]
    missing_distcp_files: list[str]
    tensor_signatures: dict[str, tuple[str, tuple[int, ...]]]
    tensor_chunk_entries: dict[tuple[str, tuple[int, ...] | None], TensorChunkEntry]
    sample_tensors: list[TensorSummary]


@dataclass(frozen=True)
class ResolvedPlan:
    config: MergePlanConfig
    weights: dict[str, float]
    summaries: list[CheckpointSummary]
    compatibility_issues: list[str]
    warnings: list[str]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected {path} to contain a YAML mapping")
    return cast(dict[str, Any], data)


def require_mapping(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key, {})
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise TypeError(f"Expected {key!r} to be a mapping")
    return cast(dict[str, Any], value)


def require_list(data: dict[str, Any], key: str) -> list[Any]:
    value = data.get(key)
    if not isinstance(value, list):
        raise TypeError(f"Expected {key!r} to be a list")
    return cast(list[Any], value)


def bool_value(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off"}:
            return False
    raise TypeError(f"Expected boolean value, got {value!r}")


def optional_float(value: Any, key: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Expected {key!r} to be numeric")
    return float(value)


def parse_checkpoints(raw_items: list[Any], base_dir: Path) -> list[CheckpointSpec]:
    checkpoints: list[CheckpointSpec] = []
    seen_names: set[str] = set()
    for index, raw_item in enumerate(raw_items):
        if not isinstance(raw_item, dict):
            raise TypeError(f"Expected checkpoints[{index}] to be a mapping")
        item = cast(dict[str, Any], raw_item)
        raw_path = item.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(f"checkpoints[{index}].path is required")
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = (base_dir / path).resolve()
        else:
            path = path.resolve()

        name = item.get("name")
        if name is None:
            name = path.name or f"checkpoint_{index}"
        if not isinstance(name, str) or not name:
            raise ValueError(f"checkpoints[{index}].name must be a non-empty string")
        if name in seen_names:
            raise ValueError(f"Duplicate checkpoint name: {name}")
        seen_names.add(name)

        metadata = item.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise TypeError(f"checkpoints[{index}].metadata must be a mapping")

        checkpoints.append(
            CheckpointSpec(
                path=path,
                name=name,
                weight=optional_float(item.get("weight"), f"checkpoints[{index}].weight"),
                score=optional_float(item.get("score"), f"checkpoints[{index}].score"),
                role=cast(str | None, item.get("role")),
                metadata=cast(dict[str, Any], metadata),
            )
        )

    if len(checkpoints) < 2:
        raise ValueError("At least two checkpoints are required")
    return checkpoints


def parse_config(config_path: Path) -> MergePlanConfig:
    raw = load_yaml(config_path)
    base_dir = config_path.resolve().parent

    output_raw = require_mapping(raw, "output")
    output_path_raw = output_raw.get("path")
    if not isinstance(output_path_raw, str) or not output_path_raw:
        raise ValueError("output.path is required")
    output_path = Path(output_path_raw).expanduser()
    if not output_path.is_absolute():
        output_path = (base_dir / output_path).resolve()
    else:
        output_path = output_path.resolve()

    weights_raw = require_mapping(raw, "weights")
    scheme = str(weights_raw.get("scheme", "manual"))
    if scheme not in SUPPORTED_WEIGHT_SCHEMES:
        raise ValueError(f"Unsupported weight scheme {scheme!r}; choose one of {sorted(SUPPORTED_WEIGHT_SCHEMES)}")

    merge_raw = require_mapping(raw, "merge")
    backend = str(merge_raw.get("backend", "bridge_sharded"))
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported merge backend {backend!r}; choose one of {sorted(SUPPORTED_BACKENDS)}")

    verification_raw = require_mapping(raw, "verification")
    sample_tensors = int(verification_raw.get("sample_tensors", 8))
    checksum_tensors = int(verification_raw.get("checksum_tensors", 0))
    if sample_tensors < 0 or checksum_tensors < 0:
        raise ValueError("verification.sample_tensors and checksum_tensors must be non-negative")

    return MergePlanConfig(
        output=OutputConfig(
            path=output_path,
            overwrite=bool_value(output_raw.get("overwrite"), False),
            reference=cast(str | None, output_raw.get("reference")),
            write_manifest=bool_value(output_raw.get("write_manifest"), True),
            copy_config=bool_value(output_raw.get("copy_config"), True),
        ),
        checkpoints=parse_checkpoints(require_list(raw, "checkpoints"), base_dir),
        weights=WeightsConfig(
            scheme=scheme,
            normalize=bool_value(weights_raw.get("normalize"), True),
            allow_negative=bool_value(weights_raw.get("allow_negative"), False),
            decay=optional_float(weights_raw.get("decay"), "weights.decay"),
            half_life=optional_float(weights_raw.get("half_life"), "weights.half_life"),
            temperature=float(weights_raw.get("temperature", 1.0)),
            higher_is_better=bool_value(weights_raw.get("higher_is_better"), True),
        ),
        merge=MergeConfig(
            backend=backend,
            include_optimizer=bool_value(merge_raw.get("include_optimizer"), False),
            accumulation_dtype=str(merge_raw.get("accumulation_dtype", "float32")),
            device=str(merge_raw.get("device", "cpu")),
            strict=bool_value(merge_raw.get("strict"), True),
        ),
        state_policy=require_mapping(raw, "state_policy"),
        runtime=require_mapping(raw, "runtime"),
        verification=VerificationConfig(
            load_check=bool_value(verification_raw.get("load_check"), False),
            sample_tensors=sample_tensors,
            checksum_tensors=checksum_tensors,
        ),
        raw=raw,
    )


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total == 0:
        raise ValueError("Cannot normalize weights because their sum is zero")
    return {name: value / total for name, value in weights.items()}


def validate_convex_weights(weights: dict[str, float], allow_negative: bool) -> None:
    if not allow_negative:
        negatives = {name: value for name, value in weights.items() if value < 0}
        if negatives:
            raise ValueError(f"Negative weights are not allowed: {negatives}")


def resolve_weights(config: MergePlanConfig) -> dict[str, float]:
    checkpoints = config.checkpoints
    scheme = config.weights.scheme
    names = [checkpoint.name for checkpoint in checkpoints]

    if scheme == "manual":
        missing = [checkpoint.name for checkpoint in checkpoints if checkpoint.weight is None]
        if missing:
            raise ValueError(f"Manual weighting requires weight for each checkpoint; missing {missing}")
        weights = {checkpoint.name: cast(float, checkpoint.weight) for checkpoint in checkpoints}
        validate_convex_weights(weights, config.weights.allow_negative)
        return normalize_weights(weights) if config.weights.normalize else weights

    if scheme == "uniform":
        return {name: 1.0 / len(names) for name in names}

    if scheme == "exponential":
        if config.weights.decay is None and config.weights.half_life is None:
            raise ValueError("Exponential weighting requires weights.decay or weights.half_life")
        if config.weights.decay is not None and config.weights.half_life is not None:
            raise ValueError("Specify only one of weights.decay or weights.half_life")
        if config.weights.half_life is not None:
            if config.weights.half_life <= 0:
                raise ValueError("weights.half_life must be positive")
            decay = 0.5 ** (1.0 / config.weights.half_life)
        else:
            decay = cast(float, config.weights.decay)
        if decay <= 0:
            raise ValueError("weights.decay must be positive")
        raw = {checkpoint.name: decay ** (len(checkpoints) - index - 1) for index, checkpoint in enumerate(checkpoints)}
        return normalize_weights(raw) if config.weights.normalize else raw

    if scheme == "score_softmax":
        if config.weights.temperature <= 0:
            raise ValueError("weights.temperature must be positive")
        missing = [checkpoint.name for checkpoint in checkpoints if checkpoint.score is None]
        if missing:
            raise ValueError(f"score_softmax requires score for each checkpoint; missing {missing}")
        signed_scores = [cast(float, checkpoint.score) for checkpoint in checkpoints]
        if not config.weights.higher_is_better:
            signed_scores = [-score for score in signed_scores]
        max_score = max(signed_scores)
        values = [math.exp((score - max_score) / config.weights.temperature) for score in signed_scores]
        return normalize_weights(dict(zip(names, values, strict=True)))

    if scheme == "task_vector":
        base_checkpoints = [checkpoint for checkpoint in checkpoints if checkpoint.role == "base"]
        if len(base_checkpoints) != 1:
            raise ValueError("task_vector weighting requires exactly one checkpoint with role: base")
        base_name = base_checkpoints[0].name
        fine_tuned = [checkpoint for checkpoint in checkpoints if checkpoint.name != base_name]
        missing = [checkpoint.name for checkpoint in fine_tuned if checkpoint.weight is None]
        if missing:
            raise ValueError(f"task_vector requires weight/scale for each non-base checkpoint; missing {missing}")
        scales = {checkpoint.name: cast(float, checkpoint.weight) for checkpoint in fine_tuned}
        base_weight = 1.0 - sum(scales.values())
        return {base_name: base_weight, **scales}

    raise AssertionError(f"Unhandled weight scheme: {scheme}")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected {path} to contain a JSON object")
    return cast(dict[str, Any], data)


def inspect_checkpoint(checkpoint: CheckpointSpec, sample_tensors: int) -> CheckpointSummary:
    if not checkpoint.path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint.path}")
    if not checkpoint.path.is_dir():
        raise NotADirectoryError(f"Checkpoint path is not a directory: {checkpoint.path}")
    metadata_path = checkpoint.path / ".metadata"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing torch DCP metadata file: {metadata_path}")

    metadata = FileSystemReader(checkpoint.path).read_metadata()
    metadata_json = read_json(checkpoint.path / "metadata.json")
    present_distcp_files = sorted(path.name for path in checkpoint.path.glob("*.distcp"))

    tensor_count = 0
    bytes_count = 0
    tensor_signatures: dict[str, tuple[str, tuple[int, ...]]] = {}
    tensor_chunk_entries: dict[tuple[str, tuple[int, ...] | None], TensorChunkEntry] = {}
    sample_tensor_rows: list[TensorSummary] = []

    for key, state_metadata in metadata.state_dict_metadata.items():
        if isinstance(state_metadata, TensorStorageMetadata):
            tensor_count += 1
            dtype = str(state_metadata.properties.dtype).replace("torch.", "")
            shape = tuple(int(dim) for dim in state_metadata.size)
            tensor_signatures[key] = (dtype, shape)
            if len(sample_tensor_rows) < sample_tensors:
                sample_tensor_rows.append(
                    TensorSummary(
                        key=key,
                        dtype=dtype,
                        shape=list(shape),
                        chunks=len(state_metadata.chunks),
                    )
                )
        else:
            bytes_count += 1

    referenced_distcp_files = sorted({storage_info.relative_path for storage_info in metadata.storage_data.values()})
    missing_distcp_files = sorted(set(referenced_distcp_files) - set(present_distcp_files))

    for index, storage_info in metadata.storage_data.items():
        state_metadata = metadata.state_dict_metadata.get(index.fqn)
        if not isinstance(state_metadata, TensorStorageMetadata):
            continue
        offsets = None if index.offset is None else tuple(int(offset) for offset in index.offset)
        tensor_chunk_entries[(index.fqn, offsets)] = TensorChunkEntry(
            key=index.fqn,
            offsets=offsets,
            relative_path=storage_info.relative_path,
            file_offset=storage_info.offset,
            length=storage_info.length,
        )

    return CheckpointSummary(
        path=checkpoint.path,
        name=checkpoint.name,
        metadata_json=metadata_json,
        tensor_count=tensor_count,
        bytes_count=bytes_count,
        storage_entry_count=len(metadata.storage_data),
        referenced_distcp_files=referenced_distcp_files,
        present_distcp_files=present_distcp_files,
        missing_distcp_files=missing_distcp_files,
        tensor_signatures=tensor_signatures,
        tensor_chunk_entries=tensor_chunk_entries,
        sample_tensors=sample_tensor_rows,
    )


def compare_checkpoint_summaries(summaries: list[CheckpointSummary], strict: bool) -> tuple[list[str], list[str]]:
    issues: list[str] = []
    warnings: list[str] = []
    if not summaries:
        return issues, warnings

    reference = summaries[0]
    reference_backend = reference.metadata_json.get("sharded_backend")
    reference_backend_version = reference.metadata_json.get("sharded_backend_version")
    reference_keys = set(reference.tensor_signatures)

    for summary in summaries:
        if summary.missing_distcp_files:
            warnings.append(
                f"{summary.name}: {len(summary.missing_distcp_files)} distcp files referenced by metadata are missing"
            )
        if summary.metadata_json.get("sharded_backend") != reference_backend:
            issues.append(
                f"{summary.name}: sharded_backend {summary.metadata_json.get('sharded_backend')!r} does not match "
                f"reference {reference_backend!r}"
            )
        if summary.metadata_json.get("sharded_backend_version") != reference_backend_version:
            issues.append(
                f"{summary.name}: sharded_backend_version {summary.metadata_json.get('sharded_backend_version')!r} "
                f"does not match reference {reference_backend_version!r}"
            )

        summary_keys = set(summary.tensor_signatures)
        missing = sorted(reference_keys - summary_keys)
        extra = sorted(summary_keys - reference_keys)
        if missing:
            message = f"{summary.name}: missing {len(missing)} tensor keys from reference"
            (issues if strict else warnings).append(message)
        if extra:
            message = f"{summary.name}: has {len(extra)} tensor keys not present in reference"
            (issues if strict else warnings).append(message)

        shared = reference_keys & summary_keys
        mismatched = [
            key
            for key in shared
            if reference.tensor_signatures[key] != summary.tensor_signatures[key]
        ]
        if mismatched:
            preview = ", ".join(mismatched[:5])
            issues.append(f"{summary.name}: {len(mismatched)} tensor dtype/shape mismatches; first keys: {preview}")

        reference_chunks = set(reference.tensor_chunk_entries)
        summary_chunks = set(summary.tensor_chunk_entries)
        missing_chunks = sorted(reference_chunks - summary_chunks)
        extra_chunks = sorted(summary_chunks - reference_chunks)
        if missing_chunks:
            issues.append(f"{summary.name}: missing {len(missing_chunks)} tensor chunks from reference layout")
        if extra_chunks:
            issues.append(f"{summary.name}: has {len(extra_chunks)} tensor chunks not present in reference layout")

        shared_chunks = reference_chunks & summary_chunks
        chunk_mismatches = [
            chunk_key
            for chunk_key in shared_chunks
            if reference.tensor_chunk_entries[chunk_key].length != summary.tensor_chunk_entries[chunk_key].length
        ]
        if chunk_mismatches:
            issues.append(f"{summary.name}: {len(chunk_mismatches)} tensor chunk byte-length mismatches")

    return issues, warnings


def build_resolved_plan(config: MergePlanConfig) -> ResolvedPlan:
    weights = resolve_weights(config)
    summaries = [inspect_checkpoint(checkpoint, config.verification.sample_tensors) for checkpoint in config.checkpoints]
    issues, warnings = compare_checkpoint_summaries(summaries, config.merge.strict)

    if config.merge.include_optimizer and config.merge.backend == "bridge_sharded":
        warnings.append(
            "merge.include_optimizer is requested, but the initial bridge_sharded backend only plans model weights"
        )
    if config.merge.device not in {"cpu", "cuda"}:
        issues.append("merge.device must be 'cpu' or 'cuda'")
    if config.merge.accumulation_dtype not in {"float32", "float64", "keep"}:
        issues.append("merge.accumulation_dtype must be one of: float32, float64, keep")

    return ResolvedPlan(config=config, weights=weights, summaries=summaries, compatibility_issues=issues, warnings=warnings)


def serializable_summary(summary: CheckpointSummary) -> dict[str, Any]:
    return {
        "name": summary.name,
        "path": str(summary.path),
        "metadata_json": summary.metadata_json,
        "tensor_count": summary.tensor_count,
        "bytes_count": summary.bytes_count,
        "storage_entry_count": summary.storage_entry_count,
        "tensor_chunk_count": len(summary.tensor_chunk_entries),
        "referenced_distcp_files": len(summary.referenced_distcp_files),
        "present_distcp_files": len(summary.present_distcp_files),
        "missing_distcp_files": summary.missing_distcp_files,
        "sample_tensors": [tensor.__dict__ for tensor in summary.sample_tensors],
    }


def is_optimizer_key(key: str) -> bool:
    return "optimizer" in key or ".optim" in key


def read_serialized_tensor(checkpoint_path: Path, entry: TensorChunkEntry) -> torch.Tensor:
    path = checkpoint_path / entry.relative_path
    with path.open("rb") as handle:
        handle.seek(entry.file_offset)
        data = handle.read(entry.length)
    if len(data) != entry.length:
        raise IOError(f"Expected {entry.length} bytes for {entry.key} in {path}, got {len(data)}")
    value = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Expected tensor payload for {entry.key} in {path}, got {type(value).__name__}")
    return value


def serialize_tensor(value: torch.Tensor) -> bytes:
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


def accumulation_dtype(name: str, source_dtype: torch.dtype) -> torch.dtype:
    if name == "keep":
        return source_dtype
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(f"Unsupported accumulation dtype: {name}")


def copy_reference_checkpoint(plan: ResolvedPlan) -> None:
    reference_name = plan.config.output.reference or plan.config.checkpoints[0].name
    reference_summary = next((summary for summary in plan.summaries if summary.name == reference_name), None)
    if reference_summary is None:
        raise ValueError(f"output.reference {reference_name!r} does not match any checkpoint name")
    shutil.copytree(reference_summary.path, plan.config.output.path, dirs_exist_ok=True)


def build_manifest(plan: ResolvedPlan) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tool": Path(__file__).name,
        "output_path": str(plan.config.output.path),
        "backend": plan.config.merge.backend,
        "include_optimizer": plan.config.merge.include_optimizer,
        "weight_scheme": plan.config.weights.scheme,
        "resolved_weights": plan.weights,
        "runtime": plan.config.runtime,
        "state_policy": plan.config.state_policy,
        "warnings": plan.warnings,
        "compatibility_issues": plan.compatibility_issues,
        "checkpoints": [serializable_summary(summary) for summary in plan.summaries],
    }


def prepare_output_dir(config: MergePlanConfig, dry_run: bool) -> None:
    path = config.output.path
    if path.exists() and any(path.iterdir()) and not config.output.overwrite:
        raise FileExistsError(f"Output directory exists and is not empty: {path}. Set output.overwrite: true to replace it.")
    if dry_run:
        return
    if path.exists() and config.output.overwrite:
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def write_planning_artifacts(config_path: Path, plan: ResolvedPlan, dry_run: bool) -> None:
    if dry_run:
        return
    output_path = plan.config.output.path
    if plan.config.output.copy_config:
        shutil.copy2(config_path, output_path / DEFAULT_CONFIG_COPY_NAME)
    if plan.config.output.write_manifest:
        manifest_path = output_path / DEFAULT_MANIFEST_NAME
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(build_manifest(plan), handle, indent=2, sort_keys=True)
            handle.write("\n")


def print_plan(plan: ResolvedPlan) -> None:
    config = plan.config
    print(f"output: {config.output.path}")
    print(f"backend: {config.merge.backend}")
    print(f"include_optimizer: {config.merge.include_optimizer}")
    print(f"weight_scheme: {config.weights.scheme}")
    print("resolved weights:")
    for name, value in plan.weights.items():
        print(f"  {name}: {value:.12g}")

    print("checkpoints:")
    for summary in plan.summaries:
        backend = summary.metadata_json.get("sharded_backend", "unknown")
        print(
            f"  {summary.name}: tensors={summary.tensor_count} bytes={summary.bytes_count} "
            f"storage_entries={summary.storage_entry_count} backend={backend} "
            f"distcp_present={len(summary.present_distcp_files)}/{len(summary.referenced_distcp_files)}"
        )
        if summary.sample_tensors:
            print("    sample tensors:")
            for tensor in summary.sample_tensors:
                print(f"      {tensor.key}: dtype={tensor.dtype} shape={tensor.shape} chunks={tensor.chunks}")

    if plan.warnings:
        print("warnings:")
        for warning in plan.warnings:
            print(f"  {warning}")
    if plan.compatibility_issues:
        print("compatibility issues:")
        for issue in plan.compatibility_issues:
            print(f"  {issue}")


def run_bridge_sharded_merge(plan: ResolvedPlan) -> None:
    raise NotImplementedError(
        "The bridge_sharded tensor merge backend is not wired yet. "
        "Use --dry-run or --write-plan to validate YAML, resolve weights, and write the manifest."
    )


def run_same_layout_dcp_merge(plan: ResolvedPlan) -> None:
    config = plan.config
    reference_name = config.output.reference or config.checkpoints[0].name
    reference_summary = next((summary for summary in plan.summaries if summary.name == reference_name), None)
    if reference_summary is None:
        raise ValueError(f"output.reference {reference_name!r} does not match any checkpoint name")
    if reference_summary.missing_distcp_files:
        raise RuntimeError(
            f"Reference checkpoint {reference_summary.name} is incomplete: "
            f"{len(reference_summary.missing_distcp_files)} referenced distcp files are missing"
        )
    incomplete_inputs = [summary for summary in plan.summaries if summary.missing_distcp_files]
    if incomplete_inputs:
        details = ", ".join(f"{summary.name} ({len(summary.missing_distcp_files)} missing)" for summary in incomplete_inputs)
        raise RuntimeError(f"same_layout_dcp requires complete checkpoints; incomplete inputs: {details}")

    copy_reference_checkpoint(plan)
    summaries_by_name = {summary.name: summary for summary in plan.summaries}
    checkpoints_by_name = {checkpoint.name: checkpoint for checkpoint in config.checkpoints}
    output_path = config.output.path
    merged_chunks = 0
    copied_nonfloating_chunks = 0
    skipped_optimizer_chunks = 0

    print("merging tensor chunks:")
    for chunk_id, reference_entry in reference_summary.tensor_chunk_entries.items():
        if is_optimizer_key(reference_entry.key) and not config.merge.include_optimizer:
            skipped_optimizer_chunks += 1
            continue

        reference_tensor = read_serialized_tensor(reference_summary.path, reference_entry)
        if not torch.is_floating_point(reference_tensor):
            copied_nonfloating_chunks += 1
            continue

        target_dtype = reference_tensor.dtype
        acc_dtype = accumulation_dtype(config.merge.accumulation_dtype, target_dtype)
        device = torch.device(config.merge.device)
        accumulator = torch.zeros_like(reference_tensor, dtype=acc_dtype, device=device)

        for checkpoint_name, weight in plan.weights.items():
            summary = summaries_by_name[checkpoint_name]
            checkpoint = checkpoints_by_name[checkpoint_name]
            source_entry = summary.tensor_chunk_entries[chunk_id]
            source_tensor = read_serialized_tensor(checkpoint.path, source_entry)
            if source_tensor.shape != reference_tensor.shape:
                raise RuntimeError(
                    f"Shape mismatch while reading {checkpoint_name}:{source_entry.key}: "
                    f"{tuple(source_tensor.shape)} != {tuple(reference_tensor.shape)}"
                )
            if source_tensor.dtype != reference_tensor.dtype:
                raise RuntimeError(
                    f"Dtype mismatch while reading {checkpoint_name}:{source_entry.key}: "
                    f"{source_tensor.dtype} != {reference_tensor.dtype}"
                )
            accumulator.add_(source_tensor.to(device=device, dtype=acc_dtype), alpha=weight)

        merged_tensor = accumulator.to(dtype=target_dtype, device="cpu")
        merged_bytes = serialize_tensor(merged_tensor)
        if len(merged_bytes) != reference_entry.length:
            raise RuntimeError(
                f"Merged bytes for {reference_entry.key} changed length from "
                f"{reference_entry.length} to {len(merged_bytes)}; same_layout_dcp cannot rewrite this chunk"
            )

        output_file = output_path / reference_entry.relative_path
        with output_file.open("r+b") as handle:
            handle.seek(reference_entry.file_offset)
            handle.write(merged_bytes)
        merged_chunks += 1
        if merged_chunks % 100 == 0:
            print(f"  merged {merged_chunks} chunks")

    print(f"  merged floating chunks: {merged_chunks}")
    print(f"  copied non-floating chunks from reference: {copied_nonfloating_chunks}")
    if skipped_optimizer_chunks:
        print(f"  skipped optimizer chunks because include_optimizer=false: {skipped_optimizer_chunks}")
    print("merge complete")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="YAML merge config")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the plan without writing files")
    parser.add_argument(
        "--write-plan",
        action="store_true",
        help="Write merge_config.yaml and merge_manifest.json, but do not merge tensors yet",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    config = parse_config(config_path)
    plan = build_resolved_plan(config)
    print_plan(plan)

    if plan.compatibility_issues:
        raise SystemExit("Cannot continue because checkpoint compatibility validation failed")

    prepare_output_dir(config, dry_run=args.dry_run)
    write_planning_artifacts(config_path, plan, dry_run=args.dry_run)

    if args.dry_run:
        print("dry-run complete")
        return
    if args.write_plan:
        print("plan artifacts written")
        return

    if config.merge.backend == "bridge_sharded":
        run_bridge_sharded_merge(plan)
    elif config.merge.backend == "same_layout_dcp":
        run_same_layout_dcp_merge(plan)
    else:
        raise AssertionError(f"Unhandled backend: {config.merge.backend}")


if __name__ == "__main__":
    main()