#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 <file_list.txt> <base_dir> <output_dir> <num_chunks>"
  exit 1
fi

FILE_LIST="$1"
BASE_DIR="$2"
OUT_DIR="$3"
NUM_CHUNKS="$4"

mkdir -p "$OUT_DIR"

# Initialize/clear chunk files
for ((i=0; i<NUM_CHUNKS; i++)); do
  : > "$OUT_DIR/chunk_${i}.jsonl"
done

# Read each file and distribute lines into chunks
while IFS= read -r relpath; do
  # skip empty lines
  [[ -z "$relpath" ]] && continue

  # check for absolute vs relative path
  if [[ "$relpath" = /* ]]; then
    file_path="$relpath"
  else
    file_path="$BASE_DIR/$relpath"
  fi

  # Ensure file exists
  [[ -f "$file_path" ]] || { echo "Missing file: $file_path" >&2; continue; }

  # Count total lines and skip if zero
  total_lines=$(wc -l < "$file_path")
  (( total_lines == 0 )) && continue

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