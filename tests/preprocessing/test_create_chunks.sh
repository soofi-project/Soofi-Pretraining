#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(mktemp -d)"
trap 'rm -rf "$ROOT"' EXIT

BASE_DIR="$ROOT/base"
OUT_DIR="$ROOT/chunks"
FILE_LIST="$ROOT/file_list.txt"

mkdir -p "$BASE_DIR/alpha" "$BASE_DIR/beta/sub"

cat > "$BASE_DIR/alpha/a.jsonl" <<'EOF'
A1
A2
A3
A4
EOF

cat > "$BASE_DIR/beta/sub/b.jsonl" <<'EOF'
B1
B2
B3
B4
B5
EOF

cat > "$BASE_DIR/beta/sub/c.jsonl" <<'EOF'
C1
C2
EOF

cat > "$FILE_LIST" <<'EOF'
alpha/a.jsonl
beta/sub/b.jsonl
beta/sub/c.jsonl
EOF

bash "$SCRIPT_DIR/../../src/preprocessing/create_chunks.sh" "$FILE_LIST" "$BASE_DIR" "$OUT_DIR" 3 >/dev/null

for i in 0 1 2; do
  if [[ ! -f "$OUT_DIR/chunk_${i}.jsonl" ]]; then
    echo "FAIL: missing chunk_$i.jsonl"
    exit 1
  fi
 done

expected=$(cat "$BASE_DIR/alpha/a.jsonl" "$BASE_DIR/beta/sub/b.jsonl" "$BASE_DIR/beta/sub/c.jsonl" | sort)
actual=$(cat "$OUT_DIR"/chunk_*.jsonl | sort)

if [[ "$expected" != "$actual" ]]; then
  echo "FAIL: chunk content mismatch"
  echo "Expected:"
  echo "$expected"
  echo "Actual:"
  echo "$actual"
  exit 1
fi

echo "PASS: create_chunks"
