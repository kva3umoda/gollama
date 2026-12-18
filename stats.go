package llama

/*
#include "wrapper.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"strings"
	"unsafe"
)

// GPUInfo contains information about a CUDA GPU device.
type GPUInfo struct {
	DeviceID      int    // CUDA device ID
	DeviceName    string // GPU model name (e.g., "NVIDIA GeForce RTX 3090")
	FreeMemoryMB  int    // Available VRAM in MB
	TotalMemoryMB int    // Total VRAM in MB
}

// ModelMetadata contains model information from GGUF metadata.
type ModelMetadata struct {
	Architecture string // Model architecture (e.g., "qwen3", "llama")
	Name         string // Full model name
	Basename     string // Base model name
	QuantizedBy  string // Who quantized the model
	SizeLabel    string // Model size (e.g., "8B", "70B")
	RepoURL      string // Hugging Face repo URL
}

// RuntimeInfo contains current runtime configuration and resource usage.
type RuntimeInfo struct {
	ContextSize     int    // Context window size in tokens
	BatchSize       int    // Logical batch size
	UBatchSize      int    // Physical batch size
	KVCacheType     string // KV cache type label ("f16", "q8_0", "q4_0")
	TypeK           string // K cache data type
	TypeV           string // V cache data type
	KVCacheSizeMB   int    // Allocated KV/state cache memory usage in MB
	GPULayersLoaded int    // Number of layers offloaded to GPU
	TotalLayers     int    // Total number of layers in model
	LoadMode        string // Model load mode ("auto", "none", "mmap", ...)
	OffloadKQV      bool   // Whether KQV ops are offloaded to GPU
	NoPerf          bool   // Whether context performance timings are disabled
}

// SpeculativeStats contains counters from the most recent generation call on
// a context. For plain Generate the draft counters are zero; for
// GenerateWithDraft* they describe the speculative draft rounds.
type SpeculativeStats struct {
	PromptTokens    int // Prompt tokens processed by the target model
	GeneratedTokens int // Target tokens produced during the call
	DraftedTokens   int // Draft tokens proposed by the draft model
	AcceptedTokens  int // Draft tokens accepted by the target model
	DraftRounds     int // Draft rounds that proposed at least one token
}

// AcceptanceRate returns AcceptedTokens / DraftedTokens, or 0 when no tokens
// were drafted.
func (s SpeculativeStats) AcceptanceRate() float64 {
	if s.DraftedTokens <= 0 {
		return 0
	}
	return float64(s.AcceptedTokens) / float64(s.DraftedTokens)
}

// SpeculativeStats returns counters from the most recent generation call on
// this context (Generate, GenerateWithDraft or GenerateStream variants).
// Contexts that have not generated anything return zero counters.
func (c *Context) SpeculativeStats() (SpeculativeStats, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if c.closed {
		return SpeculativeStats{}, fmt.Errorf("context is closed")
	}

	var cStats C.llama_wrapper_spec_stats
	C.llama_wrapper_get_last_spec_stats(c.contextPtr, &cStats)

	return SpeculativeStats{
		PromptTokens:    int(cStats.prompt_tokens),
		GeneratedTokens: int(cStats.generated_tokens),
		DraftedTokens:   int(cStats.drafted_tokens),
		AcceptedTokens:  int(cStats.accepted_tokens),
		DraftRounds:     int(cStats.draft_rounds),
	}, nil
}

// ModelStats contains comprehensive model statistics and metadata.
//
// This includes GPU information, model metadata from GGUF, and runtime
// configuration. Use Context.Stats() to populate Runtime for a specific
// context, or Model.Stats() for model-level information only.
type ModelStats struct {
	GPUs     []GPUInfo     // Information about available CUDA GPUs
	Metadata ModelMetadata // Model metadata from GGUF file
	Runtime  RuntimeInfo   // Runtime configuration and resource usage
}

// Stats returns comprehensive statistics about the model and runtime environment.
//
// This includes:
//   - GPU device information (name, VRAM)
//   - Model metadata from GGUF (architecture, name, size, etc.)
//   - Runtime configuration (context size, batch size, KV cache)
//
// The returned information is useful for:
//   - Displaying model details to users
//   - Debugging configuration issues
//   - Monitoring resource usage
//
// Example:
//
//	stats, err := model.Stats()
//	if err != nil {
//	    log.Fatal(err)
//	}
//	fmt.Println(stats)
func (m *Model) Stats() (*ModelStats, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.closed {
		return nil, fmt.Errorf("model is closed")
	}

	stats := &ModelStats{}

	// Get GPU information
	gpuCount := int(C.llama_wrapper_get_gpu_count())
	stats.GPUs = make([]GPUInfo, 0, gpuCount)

	for i := 0; i < gpuCount; i++ {
		var cInfo C.llama_wrapper_gpu_info
		if C.llama_wrapper_get_gpu_info(C.int(i), &cInfo) {
			stats.GPUs = append(stats.GPUs, GPUInfo{
				DeviceID:      int(cInfo.device_id),
				DeviceName:    C.GoString(&cInfo.device_name[0]),
				FreeMemoryMB:  int(cInfo.free_memory_mb),
				TotalMemoryMB: int(cInfo.total_memory_mb),
			})
		}
	}

	// Get model metadata from GGUF
	stats.Metadata = ModelMetadata{
		Architecture: m.getMetaString("general.architecture"),
		Name:         m.getMetaString("general.name"),
		Basename:     m.getMetaString("general.basename"),
		QuantizedBy:  m.getMetaString("general.quantized_by"),
		SizeLabel:    m.getMetaString("general.size_label"),
		RepoURL:      m.getMetaString("general.repo_url"),
	}

	// Runtime information is context-specific. Use Context.Stats() or
	// Context.RuntimeInfo() to populate it.

	return stats, nil
}

// RuntimeInfo returns the applied runtime configuration for this context.
//
// It reports the actual context size, logical/physical batch sizes, KV cache
// types, cache memory usage, GPU layer count, and model load mode.
//
// Example:
//
//	info, err := ctx.RuntimeInfo()
//	if err != nil {
//	    log.Fatal(err)
//	}
//	fmt.Printf("n_ctx=%d n_batch=%d n_ubatch=%d type_k=%s type_v=%s\n",
//	    info.ContextSize, info.BatchSize, info.UBatchSize, info.TypeK, info.TypeV)
func (c *Context) RuntimeInfo() (*RuntimeInfo, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if c.closed {
		return nil, fmt.Errorf("context is closed")
	}

	c.model.mu.RLock()
	defer c.model.mu.RUnlock()

	if c.model.closed {
		return nil, fmt.Errorf("model is closed")
	}

	var cInfo C.llama_wrapper_runtime_info
	C.llama_wrapper_get_runtime_info(c.model.modelPtr, c.contextPtr, &cInfo)

	typeK := C.GoString(&cInfo.type_k[0])
	typeV := C.GoString(&cInfo.type_v[0])
	kvType := typeK
	if typeK != typeV {
		kvType = typeK + "/" + typeV
	}

	return &RuntimeInfo{
		ContextSize:     int(cInfo.n_ctx),
		BatchSize:       int(cInfo.n_batch),
		UBatchSize:      int(cInfo.n_ubatch),
		KVCacheType:     kvType,
		TypeK:           typeK,
		TypeV:           typeV,
		KVCacheSizeMB:   int(cInfo.kv_cache_size_mb),
		GPULayersLoaded: int(cInfo.gpu_layers),
		TotalLayers:     int(cInfo.total_layers),
		LoadMode:        C.GoString(&cInfo.load_mode[0]),
		OffloadKQV:      bool(cInfo.offload_kqv),
		NoPerf:          bool(cInfo.no_perf),
	}, nil
}

// Stats returns model statistics together with runtime configuration for this
// context. The returned Runtime field is populated from Context.RuntimeInfo().
//
// See also: Model.Stats, Context.RuntimeInfo.
func (c *Context) Stats() (*ModelStats, error) {
	info, err := c.RuntimeInfo()
	if err != nil {
		return nil, err
	}

	stats, err := c.model.Stats()
	if err != nil {
		return nil, err
	}
	stats.Runtime = *info
	return stats, nil
}

// getMetaString retrieves a string value from model metadata.
func (m *Model) getMetaString(key string) string {
	cKey := C.CString(key)
	defer C.free(unsafe.Pointer(cKey))

	cValue := C.llama_wrapper_model_meta_string(m.modelPtr, cKey)
	if cValue == nil {
		return ""
	}

	return C.GoString(cValue)
}

// String returns a formatted summary of model statistics.
//
// The output includes GPU information, model details, and runtime configuration
// in a human-readable format suitable for display.
//
// Example output:
//
//	=== Model Statistics ===
//
//	GPU Devices:
//	  GPU 0: NVIDIA GeForce RTX 3090
//	    VRAM: 23733 MB free / 24576 MB total
//
//	Model Details:
//	  Name: DeepSeek-R1-0528-Qwen3-8B
//	  Architecture: qwen3 (8B)
//	  Quantized by: Unsloth
//	  Repository: https://huggingface.co/unsloth
//
//	Runtime Configuration:
//	  Context: 131,072 tokens | Batch: 512 tokens
//	  KV Cache: q8_0 (9,216 MB)
//	  GPU Layers: 28/28
func (s *ModelStats) String() string {
	var b strings.Builder

	b.WriteString("=== Model Statistics ===\n\n")

	// GPU information
	if len(s.GPUs) > 0 {
		b.WriteString("GPU Devices:\n")
		for _, gpu := range s.GPUs {
			fmt.Fprintf(&b, "  GPU %d: %s\n", gpu.DeviceID, gpu.DeviceName)
			fmt.Fprintf(&b, "    VRAM: %d MB free / %d MB total\n", gpu.FreeMemoryMB, gpu.TotalMemoryMB)
		}
		b.WriteString("\n")
	}

	// Model metadata
	b.WriteString("Model Details:\n")
	if s.Metadata.Name != "" {
		fmt.Fprintf(&b, "  Name: %s\n", s.Metadata.Name)
	}
	if s.Metadata.Architecture != "" {
		arch := s.Metadata.Architecture
		if s.Metadata.SizeLabel != "" {
			arch += " (" + s.Metadata.SizeLabel + ")"
		}
		fmt.Fprintf(&b, "  Architecture: %s\n", arch)
	}
	if s.Metadata.QuantizedBy != "" {
		fmt.Fprintf(&b, "  Quantized by: %s\n", s.Metadata.QuantizedBy)
	}
	if s.Metadata.RepoURL != "" {
		fmt.Fprintf(&b, "  Repository: %s\n", s.Metadata.RepoURL)
	}
	b.WriteString("\n")

	// Runtime configuration
	b.WriteString("Runtime Configuration:\n")
	if s.Runtime.UBatchSize > 0 {
		fmt.Fprintf(&b, "  Context: %s tokens | Batch: %d tokens | UBatch: %d tokens\n",
			formatNumber(s.Runtime.ContextSize), s.Runtime.BatchSize, s.Runtime.UBatchSize)
	} else {
		fmt.Fprintf(&b, "  Context: %s tokens | Batch: %d tokens\n",
			formatNumber(s.Runtime.ContextSize), s.Runtime.BatchSize)
	}
	if s.Runtime.TypeK != "" || s.Runtime.TypeV != "" {
		fmt.Fprintf(&b, "  KV Cache: %s K=%s V=%s (%s MB)\n",
			s.Runtime.KVCacheType, s.Runtime.TypeK, s.Runtime.TypeV, formatNumber(s.Runtime.KVCacheSizeMB))
	} else {
		fmt.Fprintf(&b, "  KV Cache: %s (%s MB)\n",
			s.Runtime.KVCacheType, formatNumber(s.Runtime.KVCacheSizeMB))
	}
	if s.Runtime.LoadMode != "" {
		fmt.Fprintf(&b, "  Load Mode: %s\n", s.Runtime.LoadMode)
	}
	if s.Runtime.OffloadKQV || s.Runtime.NoPerf {
		fmt.Fprintf(&b, "  GPU Layers: %d/%d (offload_kqv=%t, no_perf=%t)\n",
			s.Runtime.GPULayersLoaded, s.Runtime.TotalLayers, s.Runtime.OffloadKQV, s.Runtime.NoPerf)
	} else {
		fmt.Fprintf(&b, "  GPU Layers: %d/%d\n", s.Runtime.GPULayersLoaded, s.Runtime.TotalLayers)
	}

	return b.String()
}

// formatNumber formats an integer with thousand separators for readability.
func formatNumber(n int) string {
	if n < 1000 {
		return fmt.Sprintf("%d", n)
	}

	// Simple thousand separator implementation
	s := fmt.Sprintf("%d", n)
	var result strings.Builder
	for i, c := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			result.WriteRune(',')
		}
		result.WriteRune(c)
	}
	return result.String()
}
