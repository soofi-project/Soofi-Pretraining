#!/bin/sh

# A script to find all .jsonl files in a given directory and save their relative paths to an output file

# Usage: ./list_all_jsonl_files.sh <root_path> <data_directory> <output_file>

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
# cd /path/to/root
# ./list_all_jsonl_files.sh /path/to/root/raw_data /path/to/root/raw_data/nemotron-cc file_list_raw_data_nemtron_cc.txt
# ./list_all_jsonl_files.sh /path/to/root/raw_data /path/to/root/raw_data file_list_raw_data_all.txt


# Ensure both arguments are provided
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <root_directory> <data_directory> <output_file>" >&2
    exit 1
fi

# Assign arguments to variables
ROOT_DIR="$1"
DATA_DIR="$2"
OUTPUT_FILE="$3"

mkdir -p $(dirname "$OUTPUT_FILE")

# Navigate to the target directory
if cd "$ROOT_DIR"; then
    echo "Navigated to $ROOT_DIR"
else
    echo "Error: Cannot navigate to directory $ROOT_DIR" >&2
    exit 1
fi

REL_DATA_DIR=$(realpath --relative-to="$ROOT_DIR" "$DATA_DIR")


# Find all .jsonl files and save the relative paths to the output file
find $REL_DATA_DIR -type f -name "*.jsonl" -print0 | tr '\0' '\n' > "$OUTPUT_FILE"
if [ $? -eq 0 ]; then
    echo "File list saved to $OUTPUT_FILE"
else
    echo "Error: Failed to save file list to $OUTPUT_FILE" >&2
    exit 1
fi