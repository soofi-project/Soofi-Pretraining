#!/bin/bash
# Shuffle JSONL files listed in a file list.
#
# Usage:
#   shuffle_jsonl_files.sh <file_list.txt> <root_dir> <output_dir> [line_index]
#
# - Each non-empty line in file_list.txt is treated as a file path. Paths may be
#   absolute or relative to <root_dir>.
# - Output files are written under <output_dir>, preserving relative paths.
# - If [line_index] is provided, only that 1-based line is processed. This is
#   useful for Slurm job arrays (one file per task) and allows for parallel processing.
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <file_list.txt> <root_dir> <output_dir> [line_index]"
    exit 1
fi

FILE_LIST="$1"
ROOT_DIR="$2"
OUTPUT_DIR="$3"
LINE_INDEX="${4:-}"

if [[ ! -f "$FILE_LIST" ]]; then
    echo "File list '$FILE_LIST' not found!"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

# Function to shuffle a single file
process_file() {
    local filepath="$1"

    if [[ -z "$filepath" ]]; then
        echo "Warning: Skipping empty line in file list" >&2
        return 0
    fi

    local input_path
    local relpath
    if [[ "$filepath" = /* ]]; then
        input_path="$filepath"
        if [[ "$input_path" == "$ROOT_DIR"/* ]]; then
            relpath="${input_path#"$ROOT_DIR"/}"
        else
            relpath="$(basename "$input_path")"
        fi
    else
        input_path="$ROOT_DIR/$filepath"
        relpath="$filepath"
    fi

    if [[ ! -f "$input_path" ]]; then
        echo "Warning: file not found: $input_path" >&2
        return 0
    fi

    local out_path="$OUTPUT_DIR/$relpath"
    mkdir -p "$(dirname "$out_path")"

    echo "Shuffling file: $input_path -> $out_path"
    shuf "$input_path" > "$out_path"
}

# Main processing logic
if [[ -n "$LINE_INDEX" ]]; then
    # Process a specific line index in $FILE_LIST
    if ! [[ "$LINE_INDEX" =~ ^[0-9]+$ ]]; then
        echo "Line index must be a positive integer" >&2
        exit 1
    fi

    filepath="$(sed -n "${LINE_INDEX}p" "$FILE_LIST")"
    if [[ -z "$filepath" ]]; then
        echo "Warning: no file at index $LINE_INDEX in $FILE_LIST" >&2
        exit 0
    fi

    process_file "$filepath"
else
    # Process each filepath in $FILE_LIST line-by-line
    while IFS= read -r filepath || [[ -n "$filepath" ]]; do
        process_file "$filepath"
    done < "$FILE_LIST"
fi

echo "Shuffled files written to: $OUTPUT_DIR"