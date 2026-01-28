#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(mktemp -d)"
trap 'rm -rf "$ROOT"' EXIT

FILE_LIST="$ROOT/file_list.txt"
REGEX_LIST="$ROOT/regex_list.txt"
OUT_FILE="$ROOT/filtered.txt"

cat > "$FILE_LIST" <<'EOF'
keep/a.jsonl
skip/b.jsonl
sub/keep.jsonl
sub/skip_this.jsonl
nested/keep.jsonl
nested/skip/also.jsonl
EOF

cat > "$REGEX_LIST" <<'EOF'
skip
^sub/
^nested/skip/
EOF

bash "$SCRIPT_DIR/../../src/preprocessing/file_list_creation/filter_jsonl_file_list.sh" "$FILE_LIST" "$REGEX_LIST" "$OUT_FILE" >/dev/null

expected=$(printf "%s\n" "keep/a.jsonl" "nested/keep.jsonl")
actual=$(cat "$OUT_FILE")

if [[ "$expected" != "$actual" ]]; then
  echo "FAIL: filtered output mismatch"
  echo "Expected:"
  echo "$expected"
  echo "Actual:"
  echo "$actual"
  exit 1
fi

echo "PASS: filter_jsonl_file_list"
