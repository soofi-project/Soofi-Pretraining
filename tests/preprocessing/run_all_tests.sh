#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$SCRIPT_DIR/test_list_all_jsonl_files.sh"
bash "$SCRIPT_DIR/test_filter_jsonl_file_list.sh"
bash "$SCRIPT_DIR/test_shuffle_jsonl_files.sh"
bash "$SCRIPT_DIR/test_create_chunks.sh"

echo "All preprocessing bash tests passed."
