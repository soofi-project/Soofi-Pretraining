#!/bin/bash

DRY_RUN=false
if [ "$1" == "--dry-run" ]; then
    DRY_RUN=true
    echo "=== DRY RUN MODE ==="
    echo ""
fi

drained_nodes=$(sudo sinfo -h -t drain -o "%N")

if [ -z "$drained_nodes" ]; then
    echo "No drained nodes found."
    exit 0
fi

echo "Found drained nodes: $drained_nodes"
expanded_nodes=$(sudo scontrol show hostnames "$drained_nodes")

for node in $expanded_nodes; do
    if [ "$DRY_RUN" = true ]; then
        echo "[DRY RUN] Would resume: $node"
    else
        echo "Resuming: $node"
        sudo scontrol update NodeName="$node" State=RESUME
    fi
done
