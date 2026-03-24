#!/bin/bash

DRY_RUN=false
if [ "$1" == "--dry-run" ]; then
    DRY_RUN=true
    echo "=== DRY RUN MODE ==="
    echo ""
fi

node_ignore_list="dgx-3nd-05-24 dgx-3nc-04-34 dgx-3nc-04-24"
drained_nodes=$(sinfo -h -t drain,drng -o "%N" | tr ',' '\n' | grep -v -x -F -f <(printf '%s\n' $node_ignore_list) | paste -sd, -)

if [ -z "$drained_nodes" ]; then
    echo "No drained nodes found."
    exit 0
fi

echo "Found drained nodes: $drained_nodes"
expanded_nodes=$(scontrol show hostnames "$drained_nodes")

for node in $expanded_nodes; do
    if [ "$DRY_RUN" = true ]; then
        echo "[DRY RUN] Would resume: $node"
    else
        echo "Resuming: $node"
        sudo scontrol update NodeName="$node" State=RESUME
    fi
done
