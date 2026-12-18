// Speculative decoding A/B benchmark.
//
// Runs the same prompts through plain Generate (baseline) and
// GenerateWithDraft (speculative) and reports elapsed time, tokens/s,
// acceptance rate and VRAM usage. With greedy sampling it also checks that
// speculative output matches baseline byte-for-byte.
//
// Example (RTX 3060, Hy-MT3 translation pair):
//
//	go run ./examples/speculative-bench \
//	  -target assets/model/hy-mt3-7b-gguf/Hy-MT3-7B-Q4_K_M.gguf \
//	  -draft  assets/model/hy-mt3-1.8b-gguf/Hy-MT3-1.8B-Q4_K_M.gguf \
//	  -prompts-file segments.txt \
//	  -max-tokens 256 -ctx 4096 -batch 4,15 -draft-tokens 3,5,8
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	llama "github.com/kva3umoda/gollama"
)

type result struct {
	Batch            int     `json:"batch"`
	Mode             string  `json:"mode"`
	DraftTokens      int     `json:"draft_tokens"`
	Segments         int     `json:"segments"`
	ElapsedSeconds   float64 `json:"elapsed_seconds"`
	PromptTokens     int     `json:"prompt_tokens"`
	GeneratedTokens  int     `json:"generated_tokens"`
	DraftedTokens    int     `json:"drafted_tokens"`
	AcceptedTokens   int     `json:"accepted_tokens"`
	AcceptanceRate   float64 `json:"acceptance_rate"`
	DraftRounds      int     `json:"draft_rounds"`
	MeanAcceptLen    float64 `json:"mean_accept_len"`
	GenTokPerSec     float64 `json:"gen_tok_per_sec"`
	TotalTokPerSec   float64 `json:"total_tok_per_sec"`
	VRAMFreeMB       int     `json:"vram_free_mb"`
	VRAMTotalMB      int     `json:"vram_total_mb"`
	TargetKVMb       int     `json:"target_kv_mb"`
	DraftKVMb        int     `json:"draft_kv_mb"`
	TargetModelMB    float64 `json:"target_model_mb"`
	DraftModelMB     float64 `json:"draft_model_mb"`
	GreedyMismatches int     `json:"greedy_mismatches"`
}

func parseList(s string, name string) ([]int, error) {
	var out []int
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		v, err := strconv.Atoi(part)
		if err != nil {
			return nil, fmt.Errorf("invalid %s value %q: %w", name, part, err)
		}
		out = append(out, v)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("empty %s list", name)
	}
	return out, nil
}

func loadPrompts(prompt, file string) ([]string, error) {
	if file == "" {
		return []string{prompt}, nil
	}
	f, err := os.Open(file)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var prompts []string
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		prompts = append(prompts, line)
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if len(prompts) == 0 {
		return nil, fmt.Errorf("no prompts found in %s", file)
	}
	return prompts, nil
}

func fileSizeMB(path string) float64 {
	info, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return float64(info.Size()) / (1024 * 1024)
}

func contextOptions(ctxSize, batch, threads int, kvCache, flashAttn string) []llama.ContextOption {
	return []llama.ContextOption{
		llama.WithContext(ctxSize),
		llama.WithBatch(batch),
		llama.WithUBatch(batch),
		llama.WithThreads(threads),
		llama.WithKVCacheType(kvCache),
		llama.WithFlashAttn(flashAttn),
	}
}

func generateStats(ctx *llama.Context) llama.SpeculativeStats {
	stats, err := ctx.SpeculativeStats()
	if err != nil {
		return llama.SpeculativeStats{}
	}
	return stats
}

func runBaseline(
	targetModel *llama.Model,
	prompts []string,
	maxTokens int,
	ctxSize, batch, threads int,
	kvCache, flashAttn string,
	temperature float32,
	seed int,
	warmup int,
	targetMB float64,
) (result, []string, error) {
	ctx, err := targetModel.NewContext(contextOptions(ctxSize, batch, threads, kvCache, flashAttn)...)
	if err != nil {
		return result{}, nil, err
	}
	defer ctx.Close()

	for i := 0; i < warmup; i++ {
		if _, err := ctx.Generate("Hello", llama.WithMaxTokens(2), llama.WithTemperature(0)); err != nil {
			return result{}, nil, fmt.Errorf("warmup: %w", err)
		}
	}

	outputs := make([]string, len(prompts))
	var totalPrompt, totalGenerated int

	start := time.Now()
	for i, prompt := range prompts {
		out, err := ctx.Generate(prompt,
			llama.WithMaxTokens(maxTokens),
			llama.WithTemperature(temperature),
			llama.WithSeed(seed),
		)
		if err != nil {
			return result{}, nil, fmt.Errorf("segment %d: %w", i, err)
		}
		outputs[i] = out
		st := generateStats(ctx)
		totalPrompt += st.PromptTokens
		totalGenerated += st.GeneratedTokens
	}
	elapsed := time.Since(start).Seconds()

	runtimeInfo, _ := ctx.RuntimeInfo()
	modelStats, _ := ctx.Stats()
	res := result{
		Batch:           batch,
		Mode:            "baseline",
		DraftTokens:     0,
		Segments:        len(prompts),
		ElapsedSeconds:  elapsed,
		PromptTokens:    totalPrompt,
		GeneratedTokens: totalGenerated,
		TargetModelMB:   targetMB,
	}
	if elapsed > 0 {
		res.GenTokPerSec = float64(totalGenerated) / elapsed
		res.TotalTokPerSec = float64(totalGenerated+totalPrompt) / elapsed
	}
	if runtimeInfo != nil {
		res.TargetKVMb = runtimeInfo.KVCacheSizeMB
	}
	applyGPUStats(&res, modelStats)
	return res, outputs, nil
}

func applyGPUStats(res *result, stats *llama.ModelStats) {
	if stats == nil || len(stats.GPUs) == 0 {
		return
	}
	res.VRAMFreeMB = stats.GPUs[0].FreeMemoryMB
	res.VRAMTotalMB = stats.GPUs[0].TotalMemoryMB
}

func runSpeculative(
	targetModel, draftModel *llama.Model,
	prompts []string,
	baselineOutputs []string,
	draftTokens int,
	maxTokens int,
	ctxSize, draftCtxSize, batch, draftBatch, threads int,
	kvCache, flashAttn string,
	temperature float32,
	seed int,
	warmup int,
	checkGreedy bool,
	targetMB, draftMB float64,
) (result, error) {
	targetCtx, err := targetModel.NewContext(contextOptions(ctxSize, batch, threads, kvCache, flashAttn)...)
	if err != nil {
		return result{}, err
	}
	defer targetCtx.Close()

	if draftCtxSize <= 0 {
		draftCtxSize = ctxSize
	}
	if draftBatch <= 0 {
		draftBatch = batch
	}
	draftCtx, err := draftModel.NewContext(contextOptions(draftCtxSize, draftBatch, threads, kvCache, flashAttn)...)
	if err != nil {
		return result{}, err
	}
	defer draftCtx.Close()

	for i := 0; i < warmup; i++ {
		if _, err := targetCtx.GenerateWithDraft("Hello", draftCtx,
			llama.WithMaxTokens(2),
			llama.WithTemperature(0),
			llama.WithDraftTokens(draftTokens),
		); err != nil {
			return result{}, fmt.Errorf("warmup: %w", err)
		}
	}

	var totalPrompt, totalGenerated, totalDrafted, totalAccepted, totalRounds, mismatches int

	start := time.Now()
	for i, prompt := range prompts {
		out, err := targetCtx.GenerateWithDraft(prompt, draftCtx,
			llama.WithMaxTokens(maxTokens),
			llama.WithTemperature(temperature),
			llama.WithSeed(seed),
			llama.WithDraftTokens(draftTokens),
		)
		if err != nil {
			return result{}, fmt.Errorf("segment %d: %w", i, err)
		}
		st := generateStats(targetCtx)
		totalPrompt += st.PromptTokens
		totalGenerated += st.GeneratedTokens
		totalDrafted += st.DraftedTokens
		totalAccepted += st.AcceptedTokens
		totalRounds += st.DraftRounds

		if checkGreedy && baselineOutputs != nil && i < len(baselineOutputs) && out != baselineOutputs[i] {
			mismatches++
			if mismatches == 1 {
				fmt.Fprintf(os.Stderr, "greedy mismatch on segment %d:\nspec %q\nbase %q\n", i, out, baselineOutputs[i])
			}
		}
	}
	elapsed := time.Since(start).Seconds()

	targetInfo, _ := targetCtx.RuntimeInfo()
	draftInfo, _ := draftCtx.RuntimeInfo()
	modelStats, _ := targetCtx.Stats()

	res := result{
		Batch:            batch,
		Mode:             "speculative",
		DraftTokens:      draftTokens,
		Segments:         len(prompts),
		ElapsedSeconds:   elapsed,
		PromptTokens:     totalPrompt,
		GeneratedTokens:  totalGenerated,
		DraftedTokens:    totalDrafted,
		AcceptedTokens:   totalAccepted,
		DraftRounds:      totalRounds,
		TargetModelMB:    targetMB,
		DraftModelMB:     draftMB,
		GreedyMismatches: mismatches,
	}
	if totalDrafted > 0 {
		res.AcceptanceRate = float64(totalAccepted) / float64(totalDrafted)
	}
	if totalRounds > 0 {
		res.MeanAcceptLen = float64(totalAccepted+totalRounds) / float64(totalRounds)
	}
	if elapsed > 0 {
		res.GenTokPerSec = float64(totalGenerated) / elapsed
		res.TotalTokPerSec = float64(totalGenerated+totalPrompt) / elapsed
	}
	if targetInfo != nil {
		res.TargetKVMb = targetInfo.KVCacheSizeMB
	}
	if draftInfo != nil {
		res.DraftKVMb = draftInfo.KVCacheSizeMB
	}
	applyGPUStats(&res, modelStats)
	return res, nil
}

func printTable(results []result) {
	fmt.Printf("%-4s %-11s %-5s %-6s %-7s %-9s %-8s %-8s %-7s %-9s %-11s %-9s %-9s %-8s %-9s %s\n",
		"b", "mode", "draft", "segs", "time_s", "gen_tok", "gen_t/s", "tot_t/s",
		"draft", "accept", "rate", "mean_len", "vram_fr", "kv_mb", "mismatch", "model_mb")
	for _, r := range results {
		kv := r.TargetKVMb + r.DraftKVMb
		fmt.Printf("%-4d %-11s %-5d %-6d %-7.2f %-9d %-8.1f %-8.1f %-7d %-9d %-11.4f %-9.2f %-9d %-8d %-9d %.0f\n",
			r.Batch, r.Mode, r.DraftTokens, r.Segments, r.ElapsedSeconds,
			r.GeneratedTokens, r.GenTokPerSec, r.TotalTokPerSec,
			r.DraftedTokens, r.AcceptedTokens, r.AcceptanceRate, r.MeanAcceptLen,
			r.VRAMFreeMB, kv, r.GreedyMismatches, r.TargetModelMB+r.DraftModelMB)
	}
}

func main() {
	var (
		targetPath   = flag.String("target", "", "path to target model (default: GOLLAMA_TARGET_MODEL)")
		draftPath    = flag.String("draft", "", "path to draft model (default: GOLLAMA_DRAFT_MODEL)")
		prompt       = flag.String("prompt", "The capital of France is", "single prompt to benchmark")
		promptsFile  = flag.String("prompts-file", "", "file with one prompt/segment per line")
		limit        = flag.Int("limit", 0, "use only the first N prompts (0 = all)")
		maxTokens    = flag.Int("max-tokens", 128, "max tokens to generate per segment")
		ctxSize      = flag.Int("ctx", 4096, "target context size")
		draftCtxSize = flag.Int("ctx-draft", 0, "draft context size (0 = same as -ctx)")
		batchList    = flag.String("batch", "4,15", "comma-separated target batch sizes")
		draftBatch   = flag.Int("batch-draft", 0, "draft batch size (0 = same as -batch)")
		draftList    = flag.String("draft-tokens", "3,5,8", "comma-separated draft token counts")
		temperature  = flag.Float64("temperature", 0, "sampling temperature (0 = greedy equivalence check)")
		seed         = flag.Int("seed", 42, "sampling seed")
		threads      = flag.Int("threads", runtime.NumCPU(), "CPU threads")
		nglTarget    = flag.Int("ngl-target", -1, "target GPU layers (-1 = all)")
		nglDraft     = flag.Int("ngl-draft", -1, "draft GPU layers (-1 = all)")
		kvCache      = flag.String("kv-cache", "q8_0", "KV cache type: f16, q8_0, q4_0")
		flashAttn    = flag.String("flash-attn", "auto", "flash attention: auto, enabled, disabled")
		warmup       = flag.Int("warmup", 1, "warmup runs per configuration outside timing")
		jsonOut      = flag.Bool("json", false, "print machine-readable JSON")
		requireEqual = flag.Bool("require-equal-greedy", true, "fail if greedy speculative output differs from baseline")
	)

	flag.Parse()

	if *targetPath == "" {
		*targetPath = os.Getenv("GOLLAMA_TARGET_MODEL")
	}
	if *draftPath == "" {
		*draftPath = os.Getenv("GOLLAMA_DRAFT_MODEL")
	}
	if *targetPath == "" || *draftPath == "" {
		fmt.Fprintln(os.Stderr, "usage: speculative-bench -target <gguf> -draft <gguf> [options]")
		os.Exit(2)
	}

	prompts, err := loadPrompts(*prompt, *promptsFile)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
	if *limit > 0 && *limit < len(prompts) {
		prompts = prompts[:*limit]
	}

	batches, err := parseList(*batchList, "batch")
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
	draftCounts, err := parseList(*draftList, "draft-tokens")
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
	targetMB := fileSizeMB(*targetPath)
	draftMB := fileSizeMB(*draftPath)

	targetModel, err := llama.LoadModel(*targetPath, llama.WithGPULayers(*nglTarget))
	if err != nil {
		fmt.Fprintf(os.Stderr, "load target model: %v\n", err)
		os.Exit(1)
	}
	defer targetModel.Close()

	// Run baselines before loading the draft model so baseline VRAM stats do
	// not include draft weights.
	baselineOutputs := make(map[int][]string, len(batches))
	var results []result

	for _, batch := range batches {
		baseline, outputs, err := runBaseline(
			targetModel, prompts, *maxTokens,
			*ctxSize, batch, *threads, *kvCache, *flashAttn,
			float32(*temperature), *seed, *warmup, targetMB,
		)
		if err != nil {
			fmt.Fprintf(os.Stderr, "baseline failed: %v\n", err)
			os.Exit(1)
		}
		baselineOutputs[batch] = outputs
		results = append(results, baseline)
	}

	draftModel, err := llama.LoadModel(*draftPath, llama.WithGPULayers(*nglDraft))
	if err != nil {
		fmt.Fprintf(os.Stderr, "load draft model: %v\n", err)
		os.Exit(1)
	}
	defer draftModel.Close()

	var greedyFailed bool
	for _, batch := range batches {
		for _, n := range draftCounts {
			spec, err := runSpeculative(
				targetModel, draftModel, prompts, baselineOutputs[batch],
				n, *maxTokens,
				*ctxSize, *draftCtxSize, batch, *draftBatch, *threads,
				*kvCache, *flashAttn,
				float32(*temperature), *seed, *warmup,
				*temperature == 0, targetMB, draftMB,
			)
			if err != nil {
				fmt.Fprintf(os.Stderr, "speculative (batch=%d draft=%d) failed: %v\n", batch, n, err)
				os.Exit(1)
			}
			if spec.GreedyMismatches > 0 {
				greedyFailed = true
			}
			results = append(results, spec)
		}
	}

	sort.SliceStable(results, func(i, j int) bool {
		if results[i].Batch != results[j].Batch {
			return results[i].Batch < results[j].Batch
		}
		if results[i].Mode != results[j].Mode {
			return results[i].Mode == "baseline"
		}
		return results[i].DraftTokens < results[j].DraftTokens
	})

	if *jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(results); err != nil {
			fmt.Fprintf(os.Stderr, "json: %v\n", err)
			os.Exit(1)
		}
	} else {
		printTable(results)
	}

	if greedyFailed && *requireEqual {
		fmt.Fprintln(os.Stderr, "greedy output mismatch between baseline and speculative generation")
		os.Exit(1)
	}
}
