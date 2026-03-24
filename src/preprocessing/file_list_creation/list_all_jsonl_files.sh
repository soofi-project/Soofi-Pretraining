#!/bin/sh

# A script to find all .jsonl files in a given directory and save their relative paths to an output file

# Usage: sh list_all_jsonl_files.sh <root_path> <output_file>

# Example: 

# ├── file_list_raw_data.txt
# ├── raw_data
# │   ├── nemotron-cc
# │   └── fineweb2
# └── raw_data_index
#      ├── nemotron-cc
#      └── fineweb2

# file_list_raw_data.txt will contain the following:
# nemotron-cc/0000.jsonl
# fineweb2/0001.jsonl
# [...]
#
# to achieve this we would have to call the script as follows:
# sh list_all_jsonl_files.sh /path/to/root/raw_data file_list_raw_data.txt


# Ensure both arguments are provided
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <root_directory> <output_file>" >&2
    exit 1
fi

# Assign arguments to variables
ROOT_DIR="$1"
OUTPUT_FILE="$2"

START_DIR="$(pwd)"

# Resolve output file path- if it's absolute, use as is; if it's relative, resolve it against the caller's current working directory
case "$OUTPUT_FILE" in
    /*) OUTPUT_PATH="$OUTPUT_FILE" ;;
    *) OUTPUT_PATH="$START_DIR/$OUTPUT_FILE" ;;
esac

mkdir -p "$(dirname "$OUTPUT_PATH")"

# Navigate to the target directory
if cd "$ROOT_DIR"; then
    echo "Navigated to $ROOT_DIR"
else
    echo "Error: Cannot navigate to directory $ROOT_DIR" >&2
    exit 1
fi

# Find all .jsonl files and save the relative paths to the output file
TMP_NULL_LIST="$(mktemp)"

if ! find . -type f -name "*.jsonl" -print0 > "$TMP_NULL_LIST"; then
    echo "Error: find failed (possible permission issue)" >&2
    rm -f "$TMP_NULL_LIST"
    exit 1
fi

if ! tr '\0' '\n' < "$TMP_NULL_LIST" > "$OUTPUT_PATH"; then
    echo "Error: Failed to write file list to $OUTPUT_PATH" >&2
    rm -f "$TMP_NULL_LIST"
    exit 1
fi

rm -f "$TMP_NULL_LIST"
echo "File list saved to $OUTPUT_PATH"