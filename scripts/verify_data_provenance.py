#!/usr/bin/env python3
"""Post-training verification of data provenance pipeline.

Reads per-sample loss JSONL files and correlates them with document IDs
from trace_datapoints.py. Prints a human-readable summary and sanity checks.

Usage:
    python scripts/verify_data_provenance.py \
        --experiment-dir /path/to/experiment \
        --index-prefix /path/to/data/fineweb_sample \
        --gbs 4 --mbs 1 --dp-size 2
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def load_per_sample_losses(experiment_dir: str, dp_size: int) -> dict[int, dict[int, list[float]]]:
    """Load per-sample loss files.

    Returns: {step: {dp_rank: [losses]}}
    """
    loss_dir = Path(experiment_dir) / "per_sample_loss"
    all_losses: dict[int, dict[int, list[float]]] = {}

    for dp_rank in range(dp_size):
        path = loss_dir / f"per_sample_loss_dp{dp_rank}.jsonl"
        if not path.exists():
            print(f"WARNING: {path} not found", file=sys.stderr)
            continue

        with open(path) as f:
            for line in f:
                record = json.loads(line)
                step = record["step"]
                if step not in all_losses:
                    all_losses[step] = {}
                all_losses[step][dp_rank] = {
                    "losses": record["losses"],
                    "skipped": record.get("skipped", False),
                }

    return all_losses


def trace_step(index_prefix: str, step: int, gbs: int, mbs: int, dp_size: int) -> list[int] | None:
    """Run trace_datapoints.py for a single step and return document IDs."""
    script = Path(__file__).parent / "trace_datapoints.py"
    cmd = [
        sys.executable, str(script),
        "--index-prefix", index_prefix,
        "--step", str(step),
        "--gbs", str(gbs),
        "--mbs", str(mbs),
        "--dp-size", str(dp_size),
        "--compact",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"trace_datapoints.py failed for step {step}:", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        return None

    for line in result.stdout.strip().split("\n"):
        if not line.strip():
            continue
        record = json.loads(line)
        return record.get("document_ids", [])

    return None


def main():
    parser = argparse.ArgumentParser(description="Verify data provenance pipeline.")
    parser.add_argument("--experiment-dir", required=True, help="Experiment directory with per_sample_loss/")
    parser.add_argument("--index-prefix", required=True, help="Dataset index prefix for trace_datapoints.py")
    parser.add_argument("--gbs", type=int, required=True, help="Global batch size")
    parser.add_argument("--mbs", type=int, default=1, help="Micro batch size")
    parser.add_argument("--dp-size", type=int, required=True, help="Data parallel size")
    parser.add_argument("--steps", type=str, default=None, help="Comma-separated steps to check (default: all)")
    args = parser.parse_args()

    print("=" * 60)
    print("Data Provenance Verification")
    print("=" * 60)

    # 1. Load per-sample losses
    all_losses = load_per_sample_losses(args.experiment_dir, args.dp_size)
    if not all_losses:
        print("ERROR: No per-sample loss data found!", file=sys.stderr)
        sys.exit(1)

    steps = sorted(all_losses.keys())
    print(f"\nFound per-sample losses for {len(steps)} steps: {steps[:10]}{'...' if len(steps) > 10 else ''}")

    # 2. Check file structure
    loss_dir = Path(args.experiment_dir) / "per_sample_loss"
    loss_files = sorted(loss_dir.glob("per_sample_loss_dp*.jsonl"))
    print(f"Loss files found: {[f.name for f in loss_files]}")

    # 3. Pick steps to verify
    if args.steps:
        check_steps = [int(s) for s in args.steps.split(",")]
    else:
        # Check first, middle, and last steps
        check_steps = [steps[0]]
        if len(steps) > 2:
            check_steps.append(steps[len(steps) // 2])
        if len(steps) > 1:
            check_steps.append(steps[-1])

    num_microbatches_per_rank = args.gbs // (args.mbs * args.dp_size)

    print(f"\nConfig: GBS={args.gbs}, MBS={args.mbs}, DP={args.dp_size}")
    print(f"Expected samples per rank per step: {num_microbatches_per_rank * args.mbs}")
    print(f"\nVerifying steps: {check_steps}")
    print("-" * 60)

    all_ok = True

    for step in check_steps:
        print(f"\n--- Step {step} ---")

        if step not in all_losses:
            print(f"  WARNING: Step {step} not in per-sample loss data")
            all_ok = False
            continue

        # Per-sample losses for this step
        step_losses = all_losses[step]
        total_losses = []
        any_skipped = False
        for dp_rank in sorted(step_losses.keys()):
            rank_data = step_losses[dp_rank]
            rank_losses = rank_data["losses"]
            skipped = rank_data["skipped"]
            if skipped:
                any_skipped = True
            total_losses.extend(rank_losses)
            skip_tag = " [SKIPPED]" if skipped else ""
            print(f"  DP rank {dp_rank}: {len(rank_losses)} losses, "
                  f"mean={sum(rank_losses)/len(rank_losses):.4f}, "
                  f"range=[{min(rank_losses):.4f}, {max(rank_losses):.4f}]{skip_tag}")

        if any_skipped:
            print(f"  NOTE: Optimizer step was skipped (e.g. NaN grads)")

        if total_losses:
            global_mean = sum(total_losses) / len(total_losses)
            print(f"  Global mean loss: {global_mean:.4f} ({len(total_losses)} total samples)")

        # Check expected count
        expected_per_rank = num_microbatches_per_rank * args.mbs
        for dp_rank, rank_data in step_losses.items():
            rank_losses = rank_data["losses"]
            if len(rank_losses) != expected_per_rank:
                print(f"  WARNING: DP rank {dp_rank} has {len(rank_losses)} losses, expected {expected_per_rank}")
                all_ok = False

        # Trace documents
        doc_ids = trace_step(args.index_prefix, step, args.gbs, args.mbs, args.dp_size)
        if doc_ids is not None:
            print(f"  Document IDs: {doc_ids}")
            print(f"  Unique documents: {len(set(doc_ids))}")

            # Map losses to documents
            # For dataloader_type=single: global batch indices [S*GBS, (S+1)*GBS)
            # DP rank R processes micro-batches R, R+DP, R+2*DP, ... from the global batch
            if len(doc_ids) == len(total_losses):
                print(f"  Loss-to-document mapping:")
                for dp_rank in sorted(step_losses.keys()):
                    rank_losses = step_losses[dp_rank]["losses"]
                    # Round-robin: rank R gets micro-batches R, R+DP_SIZE, R+2*DP_SIZE, ...
                    rank_doc_indices = list(range(dp_rank, args.gbs, args.dp_size))
                    for i, loss_val in enumerate(rank_losses):
                        if i < len(rank_doc_indices):
                            doc_idx = rank_doc_indices[i]
                            if doc_idx < len(doc_ids):
                                print(f"    DP{dp_rank} sample {i}: doc_id={doc_ids[doc_idx]}, loss={loss_val:.4f}")
        else:
            print(f"  WARNING: Could not trace documents (index files may not exist yet)")

    print("\n" + "=" * 60)
    if all_ok:
        print("PASS: All checks passed.")
    else:
        print("WARN: Some checks had warnings (see above).")
    print("=" * 60)


if __name__ == "__main__":
    main()
