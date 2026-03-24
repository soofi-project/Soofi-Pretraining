#!/bin/bash

# Filters a newline-delimited list of JSONL file paths using a list of regex
# patterns. Any line in the input file list that matches a pattern in the regex
# list is excluded from the output. Writes to an optional output file (default:
# filtered_output.txt).
#
# Usage: ./filter_jsonl_file_list.sh <file_list.txt> <regex_list.txt> [output_file]
#   - file_list.txt: text file with one JSONL path per line
#   - regex_list.txt: text file with one regex pattern per line
#   - output_file: optional output path for the filtered list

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