# Speculative decoding

gollama implements draft-model speculative decoding on top of llama.cpp
`common_speculative_*` (vendored tree b13327). The Go API is unchanged:

```go
result, err := targetCtx.GenerateWithDraft(prompt, draftCtx,
    llama.WithMaxTokens(256),
    llama.WithTemperature(0),
    llama.WithDraftTokens(5),
)
stats, _ := targetCtx.SpeculativeStats()
rate := stats.AcceptanceRate()
```

`GenerateWithDraftStream` and `GenerateWithDraftChannel` use the same backend.
`WithDraftTokens` accepts values in `1..16`; the default is `5`
(`DefaultDraftTokens`). Values outside the range are rejected with an
`invalid draft tokens` error.

## Backend behaviour

- The target and draft `llama_model`/`llama_context` objects are created by Go
  (`LoadModel`/`NewContext`) and passed to the wrapper; the speculator does not
  load a second copy of either model.
- The wrapper initialises `common_params_speculative` with
  `COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE` and calls `common_speculative_init`
  once per generation. The speculator is freed on every exit path.
- Target and draft vocabularies are checked with
  `common_speculative_are_compatible` before touching KV caches. Mismatched
  vocabularies return an error mentioning incompatible vocabularies.
- The target and draft contexts must be distinct. `Context.Close` and
  concurrent generation are serialised by the Go context mutexes; generation
  holds both the target and draft locks for the whole call.
- The first `id_last` and the draft tokens are verified by the target in one
  batch. Target sampling uses `common_sampler_sample_and_accept_n`, so greedy
  output is token-for-token identical to `Generate`; stochastic sampling keeps
  the target distribution and seeded calls are deterministic.
- Stop words, stop tokens, EOG, `ignore_eos`, streaming callbacks, `MaxTokens`
  and partial stop-word holdback share the same output path as regular
  `Generate`.
- Prefix caching keeps separate `target_prefix_len` and `draft_prefix_len`
  matches per context, clears each KV cache from its own divergence point, and
  updates both caches only after a successful call. A failed call clears both
  cached prefixes so the next `Generate` or `GenerateWithDraft` rebuilds state
  safely.
- Draft count per round is clamped to the remaining token budget, `n_batch-1`
  for both contexts, and the remaining target/draft context space (`n_ctx`).
  The draft context must have enough `n_ctx` for the prompt plus `MaxTokens`;
  a smaller draft context returns `Draft context too small`. llama.cpp pads
  `n_ctx` to a multiple of 256, so the smallest effective context is 256.
- `Context.SpeculativeStats()` reports prompt/generated tokens, drafted and
  accepted tokens, draft rounds and `AcceptanceRate()`.

## Self-speculative n-gram mode

A draftless mode uses llama.cpp `ngram-simple` with zero extra VRAM:

```go
result, err := targetCtx.GenerateWithDraft(prompt, nil,
    llama.WithSpeculativeNgram(),
    llama.WithMaxTokens(256),
    llama.WithTemperature(0),
    llama.WithDraftTokens(5),
)
```

In this mode the draft context must be nil; combining
`WithSpeculativeNgram()` with a draft context is rejected. Drafts are taken
from repeated token n-grams in the prompt/history and are still verified by the
target model, so output quality is unchanged. The n-gram mode uses
`size_n=12` and `size_m=max(12, draftTokens)`. It is useful for repeated
phrases; it does not help prompts without repeats.

Out of scope: EAGLE-3, DFlash, MTP drafts and other draft formats that need
special weights.

## Tests

Integration tests in `speculative_test.go` are env-gated and skip without
model files:

```sh
TEST_CHAT_MODEL=Qwen3-0.6B-Q8_0.gguf go test -run TestSpeculative ./...

# Real pair, plus an optional incompatible model for the error test:
GOLLAMA_TARGET_MODEL=Hy-MT3-7B-Q4_K_M.gguf \
GOLLAMA_DRAFT_MODEL=Hy-MT3-1.8B-Q4_K_M.gguf \
GOLLAMA_INCOMPATIBLE_DRAFT_MODEL=Qwen3-Embedding-0.6B-Q8_0.gguf \
go test -run TestSpeculative ./...
```

Covered cases: greedy byte-for-byte equivalence with `Generate` (including
prefix cache repeats and extended prompts), stop words/tokens, `MaxTokens`,
single/empty/long prompts, draft token counts and bounds, incompatible vocab,
small `n_batch`, smaller draft context, streaming callbacks, closed
models/contexts, and concurrent calls. Unit tests for defaults and validation
run without weights.

## A/B benchmark stand

`examples/speculative-bench` runs the same prompts through baseline `Generate`
and speculative `GenerateWithDraft`, compares greedy outputs, and reports
elapsed time, generated tokens/s, acceptance rate (`accepted / drafted`), mean
accepted length, KV cache size and free VRAM. Prompts are read from a text file
with one segment per line (blank lines and `#` comments are ignored).

```sh
GOLLAMA_TARGET_MODEL=assets/model/hy-mt3-7b-gguf/Hy-MT3-7B-Q4_K_M.gguf \
GOLLAMA_DRAFT_MODEL=assets/model/hy-mt3-1.8b-gguf/Hy-MT3-1.8B-Q4_K_M.gguf \
GOLLAMA_SEGMENTS=segments.txt \
scripts/bench-speculative.sh
```

The script defaults to batch sizes `4,15` and draft token counts `3,5,8`, greed
sampling (`temperature=0`), context `4096`, `q8_0` KV cache and all layers on
GPU. Individual options can be overridden through `GOLLAMA_*` variables or
passed straight to `go run ./examples/speculative-bench -h` (`-json` emits
machine-readable results, `-limit N` runs only the first N segments). When
`-temperature 0` is used the tool fails if any segment output differs from the
baseline.

For the RTX 3060 12 GB pair Hy-MT3-7B Q4_K_M + Hy-MT3-1.8B Q4_K_M on the
12-page / 166-segment A Fragrance Called Love set, record per configuration:
wall time, tokens/s, acceptance rate, draft rounds, VRAM free/total and greedy
mismatches. Acceptance criterion: >= 1.3-1.5x decode speedup with identical
greedy output and no OOM.

## llama.cpp bumps

The wrapper uses `common_speculative_init`, `common_speculative_process`,
`common_speculative_begin`, `common_speculative_draft`,
`common_speculative_get_draft_params`, `common_speculative_accept`,
`common_speculative_free` and `common_speculative_are_compatible` from
`common/speculative.h`. After updating the vendored llama.cpp subtree, rebuild
with `make libbinding.a` / `scripts/build-prebuilt.sh` and run the tests above.
