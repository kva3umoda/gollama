#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Working tree is dirty. Commit or stash changes before updating llama.cpp." >&2
  exit 1
fi

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <llama.cpp tag or commit>" >&2
  exit 1
fi

REF="$1"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

git clone --depth 1 --branch "$REF" https://github.com/ggml-org/llama.cpp.git "$TMP_DIR/llama.cpp"
rm -rf "$TMP_DIR/llama.cpp/.git"

# module zip исключает вложенные vendor-файлы (x/mod/zip isVendoredPackage),
# поэтому vendor хранится как third_party; Makefile воссоздаёт vendor/ при сборке
mv "$TMP_DIR/llama.cpp/vendor" "$TMP_DIR/llama.cpp/third_party"

# Go 1.27+ рекурсивно сканирует -L каталоги (cmd/go scanLinkerSearchDir)
# и отвергает любой *.spec — RPM-спеки апстрима ломают cgo-сборку
find "$TMP_DIR/llama.cpp" -name '*.spec' -delete

rm -rf llama.cpp
mv "$TMP_DIR/llama.cpp" llama.cpp

echo "Updated llama.cpp subtree to ${REF} (vendor -> third_party, *.spec removed)"
