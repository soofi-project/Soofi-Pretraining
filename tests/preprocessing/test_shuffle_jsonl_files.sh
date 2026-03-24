#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(mktemp -d)"
trap 'rm -rf "$ROOT"' EXIT

INPUT_DIR="$ROOT/input"
OUTPUT_DIR="$ROOT/output"
FILE_LIST="$ROOT/file_list.txt"

mkdir -p "$INPUT_DIR/dir1" "$INPUT_DIR/dir2/sub"

cat > "$INPUT_DIR/dir1/file1.jsonl" <<'EOF'
line1
line2
line3
EOF

cat > "$INPUT_DIR/dir2/sub/file2.jsonl" <<'EOF'
a
b
c
d
EOF

cat > "$INPUT_DIR/dir2/sub/file3.jsonl" <<'EOF'
z
EOF

cat > "$FILE_LIST" <<'EOF'
dir1/file1.jsonl
dir2/sub/file2.jsonl
dir2/sub/file3.jsonl
EOF

bash "$SCRIPT_DIR/../../src/preprocessing/shuffle_jsonl_files.sh" "$FILE_LIST" "$INPUT_DIR" "$OUTPUT_DIR" >/dev/null

for rel in dir1/file1.jsonl dir2/sub/file2.jsonl dir2/sub/file3.jsonl; do
  out_file="$OUTPUT_DIR/$rel"
  if [[ ! -f "$out_file" ]]; then
    echo "FAIL: output file not created for $rel"
    exit 1
  fi

  input_raw=$(cat "$INPUT_DIR/$rel")
  output_raw=$(cat "$out_file")
  line_count=$(wc -l < "$INPUT_DIR/$rel")

  # Single-line files cannot change order.
  if [[ "$line_count" -gt 1 && "$input_raw" == "$output_raw" ]]; then
    echo "FAIL: output order did not change for $rel"
    exit 1
  fi

  expected=$(sort "$INPUT_DIR/$rel")
  actual=$(sort "$out_file")

  if [[ "$expected" != "$actual" ]]; then
    echo "FAIL: shuffled content mismatch for $rel"
    echo "Expected:"
    echo "$expected"
    echo "Actual:"
    echo "$actual"
    exit 1
  fi
done

echo "PASS: shuffle_jsonl_files"
