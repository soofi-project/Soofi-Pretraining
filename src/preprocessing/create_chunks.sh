#!/usr/bin/env bash
set -euo pipefail

# Splits JSONL files listed in a file list into N chunk files by distributing
# each source file's lines evenly across chunk outputs, then shuffles each
# chunk for mixing. Supports absolute or base-dir-relative paths in the list.
#
# Usage: ./create_chunks.sh <file_list.txt> <root_dir> <output_dir> <num_chunks>
#   - file_list.txt: list of JSONL paths (one per line)
#   - root_dir: base directory for relative paths
#   - output_dir: destination directory for chunk_*.jsonl
#   - num_chunks: number of chunk files to create

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 <file_list.txt> <root_dir> <output_dir> <num_chunks>"
  exit 1
fi

FILE_LIST="$1"
ROOT_DIR="$2"
OUT_DIR="$3"
NUM_CHUNKS="$4"

mkdir -p "$OUT_DIR"

# Initialize/clear chunk files
for ((i=0; i<NUM_CHUNKS; i++)); do
  : > "$OUT_DIR/chunk_${i}.jsonl"
done

# Read each file and distribute lines into chunks
while IFS= read -r relpath; do
  # skip empty lines in the file list 
  [[ -z "$relpath" ]] && continue

  # check for absolute vs relative path
  if [[ "$relpath" = /* ]]; then
    file_path="$relpath"
  else
    file_path="$ROOT_DIR/$relpath"
  fi

  # Ensure file exists
  [[ -f "$file_path" ]] || { echo "Missing file: $file_path" >&2; continue; }

  # Count total lines and skip if zero
  total_lines=$(awk 'END {print NR}' "$file_path")
  if (( total_lines == 0 )); then
    echo "Warning: Skipping empty file: $file_path" >&2
    continue
  fi

  # Determine lines per chunk
  base=$(( total_lines / NUM_CHUNKS ))
  rem=$(( total_lines % NUM_CHUNKS ))

  # Distribute lines to chunks
  start=1
  for ((i=0; i<NUM_CHUNKS; i++)); do
    size=$base
    if (( i < rem )); then
      size=$(( size + 1 ))
    fi

    if (( size > 0 )); then
      end=$(( start + size - 1 ))
      awk -v s="$start" -v e="$end" 'NR>=s && NR<=e' "$file_path" >> "$OUT_DIR/chunk_${i}.jsonl"
      start=$(( end + 1 ))
    fi
  done
done < "$FILE_LIST"

# Final shuffle per chunk for global mixing
for ((i=0; i<NUM_CHUNKS; i++)); do
  tmp="$(mktemp)"
  shuf "$OUT_DIR/chunk_${i}.jsonl" > "$tmp"
  mv "$tmp" "$OUT_DIR/chunk_${i}.jsonl"
done

echo "Done. Chunks saved in: $OUT_DIR"