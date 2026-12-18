#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

: "${GOLLAMA_TARGET_MODEL:?set GOLLAMA_TARGET_MODEL to the target GGUF path}"
: "${GOLLAMA_DRAFT_MODEL:?set GOLLAMA_DRAFT_MODEL to the draft GGUF path}"

ARGS=(
  -target "$GOLLAMA_TARGET_MODEL"
  -draft "$GOLLAMA_DRAFT_MODEL"
  -batch "${GOLLAMA_BATCHES:-4,15}"
  -draft-tokens "${GOLLAMA_DRAFT_TOKENS:-3,5,8}"
  -max-tokens "${GOLLAMA_MAX_TOKENS:-128}"
  -ctx "${GOLLAMA_CTX:-4096}"
  -ngl-target "${GOLLAMA_NGL_TARGET:--1}"
  -ngl-draft "${GOLLAMA_NGL_DRAFT:--1}"
  -kv-cache "${GOLLAMA_KV_CACHE:-q8_0}"
  -temperature "${GOLLAMA_TEMPERATURE:-0}"
)

if [[ -n "${GOLLAMA_SEGMENTS:-}" ]]; then
  ARGS+=(-prompts-file "$GOLLAMA_SEGMENTS")
fi
if [[ -n "${GOLLAMA_DRAFT_CTX:-}" ]]; then
  ARGS+=(-ctx-draft "$GOLLAMA_DRAFT_CTX")
fi

exec go run ./examples/speculative-bench "${ARGS[@]}" "$@"
