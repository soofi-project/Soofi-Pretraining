#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(mktemp -d)"
trap 'rm -rf "$ROOT"' EXIT

mkdir -p "$ROOT/sub_1" "$ROOT/sub_2/nested"

echo '{"id":1}' > "$ROOT/a.jsonl"
echo '{"id":2}' > "$ROOT/sub_1/b.jsonl"
echo '{"id":3}' > "$ROOT/sub_2/nested/c.jsonl"
echo 'ignore' > "$ROOT/sub_2/nested/d.txt"

OUT_FILE="$ROOT/out.txt"

bash "$SCRIPT_DIR/../../src/preprocessing/file_list_creation/list_all_jsonl_files.sh" "$ROOT" "$OUT_FILE" >/dev/null

if [[ ! -f "$OUT_FILE" ]]; then
  echo "FAIL: output file not created"
  exit 1
fi

expected=$(printf "%s\n" "./a.jsonl" "./sub_1/b.jsonl" "./sub_2/nested/c.jsonl" | sort)
actual=$(sort "$OUT_FILE")

if [[ "$expected" != "$actual" ]]; then
  echo "FAIL: output mismatch"
  echo "Expected:"
  echo "$expected"
  echo "Actual:"
  echo "$actual"
  exit 1
fi

# Regression test: relative output path should be resolved from caller cwd,
# not from inside ROOT after the script does cd "$ROOT".
WORK_DIR="$ROOT/work"
mkdir -p "$WORK_DIR"
pushd "$WORK_DIR" >/dev/null

REL_OUT="rel/out_relative.txt"
bash "$SCRIPT_DIR/../../src/preprocessing/file_list_creation/list_all_jsonl_files.sh" "$ROOT" "$REL_OUT" >/dev/null

if [[ ! -f "$WORK_DIR/$REL_OUT" ]]; then
  echo "FAIL: relative output file not created in caller cwd"
  popd >/dev/null
  exit 1
fi

actual_rel=$(sort "$WORK_DIR/$REL_OUT")
if [[ "$expected" != "$actual_rel" ]]; then
  echo "FAIL: relative output mismatch"
  echo "Expected:"
  echo "$expected"
  echo "Actual:"
  echo "$actual_rel"
  popd >/dev/null
  exit 1
fi

popd >/dev/null

echo "PASS: list_all_jsonl_files"
