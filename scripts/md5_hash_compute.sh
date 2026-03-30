#!/bin/bash

# Script to compute MD5 hashes of all files in a directory tree

# Usage: ./md5_directory.sh [directory] [output_file]

set -euo pipefail

# Default values

DIRECTORY="${1:-.}"
OUTPUT_FILE="${2:-md5_hashes.txt}"

# Color codes for output

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored messages

print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if directory exists

if [ ! -d "$DIRECTORY" ]; then
    print_error "Directory '$DIRECTORY' does not exist!"
    exit 1
fi

# Get absolute path

DIRECTORY=$(cd "$DIRECTORY" && pwd)
OUTPUT_FILE_FULL=$(cd "$(dirname "$OUTPUT_FILE")" 2>/dev/null && pwd)/$(basename "$OUTPUT_FILE") || OUTPUT_FILE_FULL="$PWD/$OUTPUT_FILE"

print_info "Scanning directory: $DIRECTORY"
print_info "Output file: $OUTPUT_FILE"

# Create temporary file for storing results

TEMP_FILE=$(mktemp)
trap "rm -f $TEMP_FILE" EXIT

# Count total files

print_info "Counting files..."
TOTAL_FILES=$(find "$DIRECTORY" -type f ! -path "$OUTPUT_FILE_FULL" | wc -l)
print_info "Found $TOTAL_FILES files to process"

# Find all files, sort them, and compute MD5 hashes

print_info "Computing MD5 hashes..."
CURRENT=0

find "$DIRECTORY" -type f ! -path "$OUTPUT_FILE_FULL" | sort | while IFS= read -r file; do
    CURRENT=$((CURRENT + 1))
    
    # Show progress every 100 files or for small sets
    if [ $((CURRENT % 100)) -eq 0 ] || [ "$TOTAL_FILES" -lt 100 ]; then
        echo -ne "\rProgress: $CURRENT/$TOTAL_FILES files processed..."
    fi
    
    # Compute MD5 hash
    if command -v md5sum &> /dev/null; then
        # Linux
        MD5=$(md5sum "$file" | awk '{print $1}')
    elif command -v md5 &> /dev/null; then
        # macOS
        MD5=$(md5 -q "$file")
    else
        print_error "Neither md5sum nor md5 command found!"
        exit 1
    fi
    
    # Store relative path and hash
    REL_PATH="${file#$DIRECTORY/}"
    [ "$REL_PATH" = "$file" ] && REL_PATH="."
    
    echo "$MD5  $REL_PATH" >> "$TEMP_FILE"
done

echo "" # New line after progress

# Move temp file to output file

mv "$TEMP_FILE" "$OUTPUT_FILE"

# Display summary

print_info "Complete! Hashes saved to: $OUTPUT_FILE"
print_info "Total files processed: $TOTAL_FILES"
print_info ""
print_info "To compare with another system:"
print_info "  1. Copy this script and run it on the other system"
print_info "  2. Use: diff $OUTPUT_FILE other_system_hashes.txt"
print_info "  3. Or use: md5sum -c $OUTPUT_FILE (to verify against current files)"
