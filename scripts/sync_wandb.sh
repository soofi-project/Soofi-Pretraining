#!/usr/bin/env bash

# Find all offline run directories and sync them in parallel.
# The -print0 and xargs -0 combo correctly handles paths with spaces or special characters.
find experiments/ -type d -path '*/wandb/offline-run*' -print0 | xargs -0 -r -P8 -I{} sh -c 'echo "Syncing {}"; wandb sync "{}"'

echo "Sync process initiated for all found offline runs."