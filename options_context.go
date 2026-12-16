package llama

import (
	"runtime"
)

// Context-level options
// (ContextOption type is defined in types.go)

// WithContext sets the context window size in tokens.
//
// The context size determines how many tokens (prompt + generation) the context
// can process. By default, the library uses the model's native maximum context
// length (e.g. 32768 for Qwen3, 128000 for Gemma 3 models >4B).
//
// Override this if you need to limit memory usage or have specific requirements.
//
// IMPORTANT: Very small context sizes (< 64 tokens) may cause llama.cpp to
// crash internally. The library provides defensive checks but cannot prevent
// all edge cases with absurdly small contexts.
//
// Default: 0 (uses model's native maximum from GGUF metadata)
//
// Examples:
//
//	// Use model's full capability (default)
//	ctx, err := model.NewContext()
//
//	// Limit to 8K for memory savings
//	ctx, err := model.NewContext(llama.WithContext(8192))
func WithContext(size int) ContextOption {
	return func(c *contextConfig) {
		c.contextSize = size
	}
}

// WithBatch sets the batch size for prompt processing.
//
// Larger batch sizes improve throughput for long prompts but increase memory
// usage. The batch size determines how many tokens are processed in parallel
// during the prompt evaluation phase.
//
// Default: 512
//
// Example:
//
//	// Process 1024 tokens at once for faster prompt handling
//	ctx, err := model.NewContext(llama.WithBatch(1024))
func WithBatch(size int) ContextOption {
	return func(c *contextConfig) {
		c.batchSize = size
	}
}

// WithUBatch sets the physical batch size used internally by llama.cpp.
//
// The logical batch size (WithBatch) controls how many tokens can be submitted
// to a single decode call, while n_ubatch controls how many tokens are processed
// in one physical micro-batch. A smaller ubatch reduces peak memory usage at
// the cost of throughput. It must not exceed n_batch or n_ctx.
//
// Default: 512
//
// Example:
//
//	// Logical batch 1024, physical batch 512
//	ctx, err := model.NewContext(
//	    llama.WithBatch(1024),
//	    llama.WithUBatch(512),
//	)
func WithUBatch(size int) ContextOption {
	return func(c *contextConfig) {
		c.ubatchSize = size
		c.ubatchExplicit = true
	}
}

// WithThreads sets the number of threads for token generation.
// If not specified, defaults to runtime.NumCPU().
// This also sets threadsBatch to the same value unless WithThreadsBatch is used.
func WithThreads(n int) ContextOption {
	return func(c *contextConfig) {
		c.threads = n
	}
}

// WithThreadsBatch sets the number of threads for batch/prompt processing.
// If not specified, defaults to the same value as threads.
// For most use cases, leaving this unset is recommended.
func WithThreadsBatch(n int) ContextOption {
	return func(c *contextConfig) {
		c.threadsBatch = n
	}
}

// WithF16Memory selects FP16 precision for the KV cache.
//
// Deprecated: use WithKVCacheType("f16") instead. This option is kept for
// backwards compatibility and maps to the same F16 KV cache type. Note that
// F16 is already the llama.cpp default; gollama's default KV cache type is
// q8_0 to save VRAM.
//
// Example:
//
//	ctx, err := model.NewContext(llama.WithKVCacheType("f16"))
func WithF16Memory() ContextOption {
	return func(c *contextConfig) {
		c.f16Memory = true
		c.kvCacheType = "f16"
	}
}

// WithEmbeddings enables embedding extraction mode.
//
// When enabled, the context can compute text embeddings via GetEmbeddings().
// This mode is required for semantic search, clustering, or similarity tasks.
// Note that not all models support embeddings - check model documentation.
//
// Default: false (text generation mode)
//
// Example:
//
//	ctx, err := model.NewContext(llama.WithEmbeddings())
//	embeddings, err := ctx.GetEmbeddings("Hello world")
func WithEmbeddings() ContextOption {
	return func(c *contextConfig) {
		c.embeddings = true
	}
}

// WithKVCacheType sets the quantization type for KV cache storage.
//
// The KV (key-value) cache stores attention states during generation and grows
// with context length. Quantizing this cache dramatically reduces VRAM usage
// with minimal quality impact:
//
//   - "q8_0" (default): 50% VRAM savings, ~0.1% quality loss (imperceptible)
//   - "f16": Full precision, no savings, maximum quality
//   - "q4_0": 75% VRAM savings, noticeable quality loss (models become forgetful)
//
// Memory scaling example for 131K context (DeepSeek-R1 trained capacity):
//   - f16:  18 GB
//   - q8_0:  9 GB (recommended)
//   - q4_0:  4.5 GB (use only for extreme VRAM constraints)
//
// Default: "q8_0" (best balance of memory and quality)
//
// Examples:
//
//	// Use default Q8 quantization (recommended)
//	ctx, err := model.NewContext()
//
//	// Maximum quality for VRAM-rich systems
//	ctx, err := model.NewContext(llama.WithKVCacheType("f16"))
//
//	// Extreme memory savings (accept quality loss)
//	ctx, err := model.NewContext(llama.WithKVCacheType("q4_0"))
//
// Invalid values are rejected by NewContext with an "unknown kv cache type"
// error.
func WithKVCacheType(cacheType string) ContextOption {
	return func(c *contextConfig) {
		c.kvCacheType = cacheType
	}
}

// WithFlashAttn controls Flash Attention kernel usage for attention computation.
//
// Flash Attention is a GPU-optimized attention implementation that significantly
// reduces VRAM usage and improves performance, especially for longer contexts.
// It's required when using quantized KV cache types (q8_0, q4_0).
//
// Available modes:
//   - "auto" (default): llama.cpp decides based on hardware and model config
//   - "enabled": Force Flash Attention on (fails if hardware doesn't support it)
//   - "disabled": Use traditional attention (incompatible with quantized KV cache)
//
// Technical details:
//   - Requires CUDA compute capability 7.0+ (Volta/Turing or newer)
//   - With GGML_CUDA_FA_ALL_QUANTS: Supports all KV cache quantization types
//   - Without flag: Only supports f16, q4_0, and q8_0 (matching K/V types)
//   - AUTO mode detects if backend scheduler supports the Flash Attention ops
//
// Default: "auto" (llama.cpp chooses optimal path)
//
// Examples:
//
//	// Use default auto-detection (recommended)
//	ctx, err := model.NewContext(llama.WithKVCacheType("q8_0"))
//
//	// Force Flash Attention on (errors if unsupported)
//	ctx, err := model.NewContext(llama.WithFlashAttn("enabled"))
//
//	// Disable Flash Attention (requires f16 KV cache)
//	ctx, err := model.NewContext(
//	    llama.WithKVCacheType("f16"),
//	    llama.WithFlashAttn("disabled"),
//	)
//
// Invalid values are rejected by NewContext with an "unknown flash attention
// mode" error.
func WithFlashAttn(mode string) ContextOption {
	return func(c *contextConfig) {
		c.flashAttn = mode
	}
}

// WithOffloadKQV controls whether KQV ops (including the KV cache) are
// offloaded to the GPU.
//
// Keeping this enabled is recommended when using GPU acceleration. Disabling it
// can reduce VRAM usage at the cost of slower attention computation.
//
// Default: true (matches llama.cpp defaults)
//
// Example:
//
//	ctx, err := model.NewContext(llama.WithOffloadKQV(false))
func WithOffloadKQV(enabled bool) ContextOption {
	return func(c *contextConfig) {
		c.offloadKQV = enabled
	}
}

// WithContextNoPerf controls whether llama.cpp collects context performance
// timings.
//
// When enabled, timing measurements are skipped. This is the llama.cpp default
// and avoids small timing overheads in production. Set to false if you need
// performance counters from the context.
//
// Default: true (timings disabled)
//
// Example:
//
//	ctx, err := model.NewContext(llama.WithContextNoPerf(false))
func WithContextNoPerf(enabled bool) ContextOption {
	return func(c *contextConfig) {
		c.contextNoPerf = enabled
	}
}

// WithParallel sets the number of parallel sequences for batch processing.
//
// This option controls how many independent sequences can be processed
// simultaneously in a single batch. Higher values enable larger batch sizes
// for operations like GetEmbeddingsBatch() but consume more VRAM.
//
// For embedding contexts, the library defaults to n_parallel=8 if not explicitly
// set. This option allows tuning this value for your specific VRAM constraints
// and batch sizes.
//
// VRAM usage scales approximately as:
//
//	base_model_size + (n_parallel × context_size × kv_cache_bytes)
//
// For example, a 4B Q8 embedding model with 8192 context and q8_0 cache:
//   - n_parallel=8: ~12 GB VRAM
//   - n_parallel=4: ~8 GB VRAM
//   - n_parallel=2: ~6 GB VRAM
//   - n_parallel=1: ~5 GB VRAM (disables batch processing)
//
// Trade-offs:
//   - Lower values: Less VRAM usage, slower batch processing, smaller max batch size
//   - Higher values: More VRAM usage, faster batch processing, larger max batch size
//
// Default: 1 for generation contexts, 8 for embedding contexts (auto-set)
//
// Examples:
//
//	// Use default (8 for embeddings, 1 for generation)
//	ctx, err := model.NewContext(llama.WithEmbeddings())
//
//	// Tune down for large embedding model with limited VRAM
//	ctx, err := model.NewContext(
//	    llama.WithEmbeddings(),
//	    llama.WithParallel(4),
//	)
//
//	// Single sequence (minimal VRAM, no batching)
//	ctx, err := model.NewContext(
//	    llama.WithEmbeddings(),
//	    llama.WithParallel(1),
//	)
func WithParallel(n int) ContextOption {
	return func(c *contextConfig) {
		if n < 1 {
			n = 1
		}
		c.nParallel = n
	}
}

// WithPrefixCaching enables or disables KV cache prefix reuse.
//
// When enabled (default), the context automatically reuses cached KV entries
// for matching prompt prefixes, significantly improving performance for
// conversation-style usage where prompts share common beginnings.
//
// Default: true (enabled)
//
// Example:
//
//	// Disable prefix caching (not recommended for most use cases)
//	ctx, err := model.NewContext(llama.WithPrefixCaching(false))
func WithPrefixCaching(enabled bool) ContextOption {
	return func(c *contextConfig) {
		c.prefixCaching = enabled
	}
}

// Default values set in defaultContextConfig:
// - contextSize: 0 (use model's native max)
// - batchSize: 512
// - ubatchSize: 512
// - threads: runtime.NumCPU()
// - threadsBatch: 0 (same as threads)
// - nParallel: 1 (8 for embeddings)
// - f16Memory: false
// - embeddings: false
// - offloadKQV: true
// - contextNoPerf: true
// - prefixCaching: true
// - kvCacheType: "q8_0"
// - flashAttn: "auto"
func init() {
	// Ensure defaultContextConfig is initialized with correct defaults
	defaultContextConfig.threads = runtime.NumCPU()
}
