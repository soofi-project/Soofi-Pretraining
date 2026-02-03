#!/bin/bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <file_list.txt> <root_dir> <output_dir>"
    exit 1
fi

FILE_LIST="$1"
ROOT_DIR="$2"
OUTPUT_DIR="$3"

if [[ ! -f "$FILE_LIST" ]]; then
    echo "File list '$FILE_LIST' not found!"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

# Process each filepath line-by-line
while IFS= read -r filepath || [[ -n "$filepath" ]]; do
    # Skip empty lines
    if [[ -z "$filepath" ]]; then
        echo "Warning: Skipping empty line in file list" >&2
        continue
    fi

    input_path="$ROOT_DIR/$filepath"

    if [[ ! -f "$input_path" ]]; then
        echo "Warning: file not found: $input_path" >&2
        continue
    fi

    out_path="$OUTPUT_DIR/$filepath"
    mkdir -p "$(dirname "$out_path")"

    # Shuffle efficiently per file
    echo "Shuffling file: $input_path -> $out_path"
    shuf "$input_path" > "$out_path"
done < "$FILE_LIST"

echo "Shuffled files written to: $OUTPUT_DIR"