#!/usr/bin/env bash
set -euo pipefail

# Splits JSONL files listed in a file list into N chunk files by distributing
# each source file's lines evenly across chunk outputs, then shuffles each
# chunk for mixing. Supports absolute or base-dir-relative paths in the list.
#
# Parallelization:
# - File processing is parallelized with xargs -P. Each file writes to
#   per-file temporary chunk parts to avoid concurrent writes.
# - Final shuffling of chunk files is also parallelized.
# - Control parallelism via PARALLEL_JOBS (defaults to nproc).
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
PARALLEL_JOBS="${PARALLEL_JOBS:-$(nproc)}"

mkdir -p "$OUT_DIR"

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

process_file() {
  local relpath="$1"

  # skip empty lines in the file list 
  [[ -z "$relpath" ]] && return 0

  # check for absolute vs relative path
  local file_path
  if [[ "$relpath" = /* ]]; then
    file_path="$relpath"
  else
    file_path="$ROOT_DIR/$relpath"
  fi

  # Ensure file exists
  [[ -f "$file_path" ]] || { echo "Missing file: $file_path" >&2; return 0; }

  # Count total lines and skip if zero
  local total_lines
  total_lines=$(awk 'END {print NR}' "$file_path")
  if (( total_lines == 0 )); then
    echo "Warning: Skipping empty file: $file_path" >&2
    return 0
  fi

  # Determine lines per chunk
  local base rem
  base=$(( total_lines / NUM_CHUNKS ))
  rem=$(( total_lines % NUM_CHUNKS ))

  # Use a unique prefix for per-file temporary outputs
  local prefix
  prefix="$(basename "$file_path").$RANDOM.$RANDOM"

  # Distribute lines to per-file chunk parts
  local start=1
  for ((i=0; i<NUM_CHUNKS; i++)); do
    local size=$base
    if (( i < rem )); then
      size=$(( size + 1 ))
    fi

    if (( size > 0 )); then
      local end=$(( start + size - 1 ))
      awk -v s="$start" -v e="$end" 'NR>=s && NR<=e' "$file_path" > "$TMP_DIR/${prefix}_chunk_${i}.jsonl"
      start=$(( end + 1 ))
    fi
  done
}

export -f process_file
export ROOT_DIR NUM_CHUNKS TMP_DIR

# Read each file and distribute lines into chunks (parallel)
grep -v '^\s*$' "$FILE_LIST" | \
  xargs -P "$PARALLEL_JOBS" -I {} bash -lc 'process_file "$@"' _ {}

# Initialize/clear chunk files and concatenate per-file parts
for ((i=0; i<NUM_CHUNKS; i++)); do
  : > "$OUT_DIR/chunk_${i}.jsonl"
  shopt -s nullglob
  for part in "$TMP_DIR"/*_chunk_${i}.jsonl; do
    cat "$part" >> "$OUT_DIR/chunk_${i}.jsonl"
  done
  shopt -u nullglob
done

# Final shuffle per chunk for global mixing (parallel)
seq 0 $(( NUM_CHUNKS - 1 )) | \
  xargs -P "$PARALLEL_JOBS" -I {} bash -lc '
    tmp="$(mktemp)"
    shuf "$OUT_DIR/chunk_{}.jsonl" > "$tmp"
    mv "$tmp" "$OUT_DIR/chunk_{}.jsonl"
  '

echo "Done. Chunks saved in: $OUT_DIR"