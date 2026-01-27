#!/bin/bash

# Check if input and regex files are provided
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <file_list.txt> <regex_list.txt> [output_file]"
    exit 1
fi

FILE_LIST="$1"
REGEX_LIST="$2"
OUTPUT_FILE="${3:-filtered_output.txt}"

# Check if files exist
if [[ ! -f "$FILE_LIST" ]]; then
    echo "File list '$FILE_LIST' not found!"
    exit 1
fi

if [[ ! -f "$REGEX_LIST" ]]; then
    echo "Regex list '$REGEX_LIST' not found!"
    exit 1
fi

# Filter the file list
grep -v -E -f "$REGEX_LIST" "$FILE_LIST" > "$OUTPUT_FILE"

echo "Filtered output saved to '$OUTPUT_FILE'."