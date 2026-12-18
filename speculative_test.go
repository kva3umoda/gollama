package llama_test

import (
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"

	llama "github.com/kva3umoda/gollama"
)

// Speculative decoding integration tests.
//
// They are env-gated and skip without weights:
//   GOLLAMA_TARGET_MODEL - target model path (falls back to TEST_CHAT_MODEL)
//   GOLLAMA_DRAFT_MODEL  - draft model path (falls back to the target model)
//   GOLLAMA_INCOMPATIBLE_DRAFT_MODEL - optional model with a different vocab
//                                      (falls back to TEST_EMBEDDING_MODEL)

type specPair struct {
	modelPath string
	draftPath string
	target    *llama.Model
	draft     *llama.Model
}

func loadSpecModels(t *testing.T) *specPair {
	t.Helper()

	targetPath := os.Getenv("GOLLAMA_TARGET_MODEL")
	if targetPath == "" {
		targetPath = os.Getenv("TEST_CHAT_MODEL")
	}
	if targetPath == "" {
		t.Skip("GOLLAMA_TARGET_MODEL / TEST_CHAT_MODEL not set - skipping speculative integration test")
	}

	draftPath := os.Getenv("GOLLAMA_DRAFT_MODEL")
	if draftPath == "" {
		draftPath = targetPath
	}

	target, err := llama.LoadModel(targetPath, llama.WithGPULayers(-1))
	if err != nil {
		t.Fatalf("load target model: %v", err)
	}
	t.Cleanup(func() { target.Close() })

	draft, err := llama.LoadModel(draftPath, llama.WithGPULayers(-1))
	if err != nil {
		t.Fatalf("load draft model: %v", err)
	}
	t.Cleanup(func() { draft.Close() })

	return &specPair{
		modelPath: targetPath,
		draftPath: draftPath,
		target:    target,
		draft:     draft,
	}
}

func (p *specPair) newContexts(t *testing.T, targetOpts, draftOpts []llama.ContextOption) (*llama.Context, *llama.Context) {
	t.Helper()

	tOpts := []llama.ContextOption{
		llama.WithContext(512),
		llama.WithBatch(64),
		llama.WithThreads(4),
	}
	tOpts = append(tOpts, targetOpts...)
	targetCtx, err := p.target.NewContext(tOpts...)
	if err != nil {
		t.Fatalf("create target context: %v", err)
	}
	t.Cleanup(func() { targetCtx.Close() })

	dOpts := []llama.ContextOption{
		llama.WithContext(512),
		llama.WithBatch(64),
		llama.WithThreads(4),
	}
	dOpts = append(dOpts, draftOpts...)
	draftCtx, err := p.draft.NewContext(dOpts...)
	if err != nil {
		t.Fatalf("create draft context: %v", err)
	}
	t.Cleanup(func() { draftCtx.Close() })

	return targetCtx, draftCtx
}

func (p *specPair) newReferenceContext(t *testing.T, opts ...llama.ContextOption) *llama.Context {
	t.Helper()

	base := []llama.ContextOption{
		llama.WithContext(512),
		llama.WithBatch(64),
		llama.WithThreads(4),
		llama.WithPrefixCaching(false),
	}
	base = append(base, opts...)
	ctx, err := p.target.NewContext(base...)
	if err != nil {
		t.Fatalf("create reference context: %v", err)
	}
	t.Cleanup(func() { ctx.Close() })
	return ctx
}

func generateOK(t *testing.T, ctx *llama.Context, prompt string, opts ...llama.GenerateOption) string {
	t.Helper()
	result, err := ctx.Generate(prompt, opts...)
	if err != nil {
		t.Fatalf("Generate(%q): %v", prompt, err)
	}
	return result
}

func generateDraftOK(t *testing.T, target, draft *llama.Context, prompt string, opts ...llama.GenerateOption) string {
	t.Helper()
	result, err := target.GenerateWithDraft(prompt, draft, opts...)
	if err != nil {
		t.Fatalf("GenerateWithDraft(%q): %v", prompt, err)
	}
	return result
}

func checkSpecStats(t *testing.T, ctx *llama.Context, prompt string, maxDraftPerRound int) {
	t.Helper()

	stats, err := ctx.SpeculativeStats()
	if err != nil {
		t.Fatalf("SpeculativeStats: %v", err)
	}
	if stats.PromptTokens <= 0 {
		t.Fatalf("expected positive PromptTokens, got %+v", stats)
	}
	if stats.AcceptedTokens > stats.DraftedTokens {
		t.Fatalf("accepted %d > drafted %d", stats.AcceptedTokens, stats.DraftedTokens)
	}
	if stats.DraftedTokens > 0 && stats.DraftRounds <= 0 {
		t.Fatalf("drafted tokens without rounds: %+v", stats)
	}
	if maxDraftPerRound > 0 && stats.DraftedTokens > maxDraftPerRound*stats.DraftRounds {
		t.Fatalf("drafted %d tokens in %d rounds, per-round cap is %d: %+v",
			stats.DraftedTokens, stats.DraftRounds, maxDraftPerRound, stats)
	}
	if rate := stats.AcceptanceRate(); rate < 0 || rate > 1 {
		t.Fatalf("acceptance rate out of range: %v (%+v)", rate, stats)
	}
}

func TestSpeculativeGreedyMatchesGenerate(t *testing.T) {
	pair := loadSpecModels(t)
	refCtx := pair.newReferenceContext(t)
	targetCtx, draftCtx := pair.newContexts(t, nil, nil)

	prompts := []string{
		"The capital of France is",
		"Count from one: 1, 2,",
	}

	for _, prompt := range prompts {
		t.Run(fmt.Sprintf("prompt=%q", prompt), func(t *testing.T) {
			const maxTokens = 12

			expected := generateOK(t, refCtx, prompt,
				llama.WithMaxTokens(maxTokens),
				llama.WithTemperature(0),
				llama.WithSeed(42),
			)

			base := generateOK(t, targetCtx, prompt,
				llama.WithMaxTokens(maxTokens),
				llama.WithTemperature(0),
				llama.WithSeed(42),
			)
			if base != expected {
				t.Fatalf("normal Generate mismatch:\ngot  %q\nwant %q", base, expected)
			}

			spec := generateDraftOK(t, targetCtx, draftCtx, prompt,
				llama.WithMaxTokens(maxTokens),
				llama.WithTemperature(0),
				llama.WithSeed(42),
				llama.WithDraftTokens(5),
			)
			if spec != expected {
				t.Fatalf("speculative Generate mismatch:\ngot  %q\nwant %q", spec, expected)
			}
			checkSpecStats(t, targetCtx, prompt, 5)

			// Full prefix cache hit on both contexts.
			specRepeat := generateDraftOK(t, targetCtx, draftCtx, prompt,
				llama.WithMaxTokens(maxTokens),
				llama.WithTemperature(0),
				llama.WithSeed(42),
				llama.WithDraftTokens(5),
			)
			if specRepeat != expected {
				t.Fatalf("repeated speculative Generate mismatch:\ngot  %q\nwant %q", specRepeat, expected)
			}

			// Normal Generate must still work after speculative calls updated both KV caches.
			baseAgain := generateOK(t, targetCtx, prompt,
				llama.WithMaxTokens(maxTokens),
				llama.WithTemperature(0),
				llama.WithSeed(42),
			)
			if baseAgain != expected {
				t.Fatalf("normal Generate after speculative mismatch:\ngot  %q\nwant %q", baseAgain, expected)
			}

			// Partial prefix reuse with an extended prompt.
			extended := prompt + " and the next part is"
			expectedExtended := generateOK(t, refCtx, extended,
				llama.WithMaxTokens(8),
				llama.WithTemperature(0),
				llama.WithSeed(42),
			)
			specExtended := generateDraftOK(t, targetCtx, draftCtx, extended,
				llama.WithMaxTokens(8),
				llama.WithTemperature(0),
				llama.WithSeed(42),
				llama.WithDraftTokens(5),
			)
			if specExtended != expectedExtended {
				t.Fatalf("extended prompt speculative mismatch:\ngot  %q\nwant %q", specExtended, expectedExtended)
			}
			baseExtended := generateOK(t, targetCtx, extended,
				llama.WithMaxTokens(8),
				llama.WithTemperature(0),
				llama.WithSeed(42),
			)
			if baseExtended != expectedExtended {
				t.Fatalf("extended prompt normal after speculative mismatch:\ngot  %q\nwant %q", baseExtended, expectedExtended)
			}
		})
	}

	t.Run("speculative after target-only prefix cache", func(t *testing.T) {
		prompt := "Once upon a time"
		expected := generateOK(t, refCtx, prompt,
			llama.WithMaxTokens(8),
			llama.WithTemperature(0),
		)
		// Update only the target context cache, leaving the draft cache stale.
		if got := generateOK(t, targetCtx, prompt,
			llama.WithMaxTokens(8),
			llama.WithTemperature(0),
		); got != expected {
			t.Fatalf("normal Generate mismatch:\ngot  %q\nwant %q", got, expected)
		}
		got := generateDraftOK(t, targetCtx, draftCtx, prompt,
			llama.WithMaxTokens(8),
			llama.WithTemperature(0),
			llama.WithDraftTokens(5),
		)
		if got != expected {
			t.Fatalf("speculative after target-only cache mismatch:\ngot  %q\nwant %q", got, expected)
		}
	})

	t.Run("GenerateWithTokens resets prefix cache", func(t *testing.T) {
		prompt := "The capital of France is"
		expected := generateOK(t, refCtx, prompt,
			llama.WithMaxTokens(8),
			llama.WithTemperature(0),
		)
		tokens, err := targetCtx.Tokenize("Once upon a time")
		if err != nil {
			t.Fatalf("Tokenize: %v", err)
		}
		if _, err := targetCtx.GenerateWithTokens(tokens,
			llama.WithMaxTokens(4),
			llama.WithTemperature(0),
		); err != nil {
			t.Fatalf("GenerateWithTokens: %v", err)
		}
		got := generateOK(t, targetCtx, prompt,
			llama.WithMaxTokens(8),
			llama.WithTemperature(0),
		)
		if got != expected {
			t.Fatalf("Generate after GenerateWithTokens mismatch:\ngot  %q\nwant %q", got, expected)
		}
	})

	t.Run("prefix caching disabled", func(t *testing.T) {
		noCacheTarget, noCacheDraft := pair.newContexts(t,
			[]llama.ContextOption{llama.WithPrefixCaching(false)},
			[]llama.ContextOption{llama.WithPrefixCaching(false)},
		)
		prompt := "The capital of France is"
		expected := generateOK(t, refCtx, prompt,
			llama.WithMaxTokens(10),
			llama.WithTemperature(0),
		)
		spec := generateDraftOK(t, noCacheTarget, noCacheDraft, prompt,
			llama.WithMaxTokens(10),
			llama.WithTemperature(0),
			llama.WithDraftTokens(5),
		)
		if spec != expected {
			t.Fatalf("no-cache speculative mismatch:\ngot  %q\nwant %q", spec, expected)
		}
		base := generateOK(t, noCacheTarget, prompt,
			llama.WithMaxTokens(10),
			llama.WithTemperature(0),
		)
		if base != expected {
			t.Fatalf("no-cache normal after speculative mismatch:\ngot  %q\nwant %q", base, expected)
		}
	})
}

func TestSpeculativeStopWordsTokensAndLimits(t *testing.T) {
	pair := loadSpecModels(t)
	refCtx := pair.newReferenceContext(t)
	targetCtx, draftCtx := pair.newContexts(t, nil, nil)
	prompt := "The capital of France is"

	t.Run("stop words", func(t *testing.T) {
		for _, stop := range []string{".", "France", "also the", "Paris."} {
			normal := generateOK(t, refCtx, prompt,
				llama.WithMaxTokens(20),
				llama.WithTemperature(0),
				llama.WithStopWords(stop),
			)
			spec := generateDraftOK(t, targetCtx, draftCtx, prompt,
				llama.WithMaxTokens(20),
				llama.WithTemperature(0),
				llama.WithStopWords(stop),
				llama.WithDraftTokens(5),
			)
			if spec != normal {
				t.Fatalf("stop word %q mismatch:\nspec  %q\nwant  %q", stop, spec, normal)
			}
		}
	})

	t.Run("stop tokens", func(t *testing.T) {
		for _, text := range []string{" Paris", "."} {
			tokens, err := targetCtx.Tokenize(text)
			if err != nil || len(tokens) == 0 {
				t.Fatalf("Tokenize(%q): tokens=%v err=%v", text, tokens, err)
			}
			stop := tokens[0]
			normal := generateOK(t, refCtx, prompt,
				llama.WithMaxTokens(20),
				llama.WithTemperature(0),
				llama.WithStopTokens(stop),
			)
			spec := generateDraftOK(t, targetCtx, draftCtx, prompt,
				llama.WithMaxTokens(20),
				llama.WithTemperature(0),
				llama.WithStopTokens(stop),
				llama.WithDraftTokens(5),
			)
			if spec != normal {
				t.Fatalf("stop token %d mismatch:\nspec  %q\nwant  %q", stop, spec, normal)
			}
		}
	})

	t.Run("max tokens", func(t *testing.T) {
		for _, maxTokens := range []int{1, 5, 16} {
			normal := generateOK(t, refCtx, prompt,
				llama.WithMaxTokens(maxTokens),
				llama.WithTemperature(0),
			)
			spec := generateDraftOK(t, targetCtx, draftCtx, prompt,
				llama.WithMaxTokens(maxTokens),
				llama.WithTemperature(0),
				llama.WithDraftTokens(5),
			)
			if spec != normal {
				t.Fatalf("max tokens %d mismatch:\nspec  %q\nwant  %q", maxTokens, spec, normal)
			}
		}
	})

	t.Run("single token prompt", func(t *testing.T) {
		normal := generateOK(t, refCtx, "Hello",
			llama.WithMaxTokens(5),
			llama.WithTemperature(0),
		)
		spec := generateDraftOK(t, targetCtx, draftCtx, "Hello",
			llama.WithMaxTokens(5),
			llama.WithTemperature(0),
			llama.WithDraftTokens(5),
		)
		if spec != normal {
			t.Fatalf("single token prompt mismatch:\nspec  %q\nwant  %q", spec, normal)
		}
	})

	t.Run("empty prompt", func(t *testing.T) {
		normal, normalErr := targetCtx.Generate("",
			llama.WithMaxTokens(5),
			llama.WithTemperature(0),
		)
		spec, specErr := targetCtx.GenerateWithDraft("", draftCtx,
			llama.WithMaxTokens(5),
			llama.WithTemperature(0),
			llama.WithDraftTokens(5),
		)
		if (normalErr != nil) != (specErr != nil) {
			t.Fatalf("empty prompt error mismatch: normalErr=%v specErr=%v", normalErr, specErr)
		}
		if normalErr == nil && normal != spec {
			t.Fatalf("empty prompt output mismatch: spec=%q normal=%q", spec, normal)
		}
	})

	t.Run("prompt too long", func(t *testing.T) {
		long := strings.Repeat("word ", 600)
		_, normalErr := targetCtx.Generate(long,
			llama.WithMaxTokens(5),
			llama.WithTemperature(0),
		)
		_, specErr := targetCtx.GenerateWithDraft(long, draftCtx,
			llama.WithMaxTokens(5),
			llama.WithTemperature(0),
			llama.WithDraftTokens(5),
		)
		if normalErr == nil || specErr == nil {
			t.Fatalf("expected prompt-too-long errors, normalErr=%v specErr=%v", normalErr, specErr)
		}
		if !strings.Contains(normalErr.Error(), "too long") || !strings.Contains(specErr.Error(), "too long") {
			t.Fatalf("unexpected prompt-too-long errors: normalErr=%v specErr=%v", normalErr, specErr)
		}
	})
}

func TestSpeculativeDraftTokensAndStats(t *testing.T) {
	pair := loadSpecModels(t)
	refCtx := pair.newReferenceContext(t)
	targetCtx, draftCtx := pair.newContexts(t, nil, nil)
	prompt := "The capital of France is"

	expected := generateOK(t, refCtx, prompt,
		llama.WithMaxTokens(10),
		llama.WithTemperature(0),
		llama.WithSeed(7),
	)

	for _, n := range []int{1, 4, 8} {
		spec := generateDraftOK(t, targetCtx, draftCtx, prompt,
			llama.WithMaxTokens(10),
			llama.WithTemperature(0),
			llama.WithSeed(7),
			llama.WithDraftTokens(n),
		)
		if spec != expected {
			t.Fatalf("draft tokens %d: mismatch\ngot  %q\nwant %q", n, spec, expected)
		}
		stats, err := targetCtx.SpeculativeStats()
		if err != nil {
			t.Fatalf("SpeculativeStats: %v", err)
		}
		if stats.DraftRounds == 0 || stats.DraftedTokens == 0 {
			t.Fatalf("draft tokens %d produced no drafts: %+v", n, stats)
		}
		checkSpecStats(t, targetCtx, prompt, n)
	}

	t.Run("default draft tokens", func(t *testing.T) {
		spec := generateDraftOK(t, targetCtx, draftCtx, prompt,
			llama.WithMaxTokens(12),
			llama.WithTemperature(0),
			llama.WithSeed(7),
		)
		expectedDefault := generateOK(t, refCtx, prompt,
			llama.WithMaxTokens(12),
			llama.WithTemperature(0),
			llama.WithSeed(7),
		)
		if spec != expectedDefault {
			t.Fatalf("default draft tokens mismatch\ngot  %q\nwant %q", spec, expectedDefault)
		}
		stats, err := targetCtx.SpeculativeStats()
		if err != nil {
			t.Fatalf("SpeculativeStats: %v", err)
		}
		if stats.DraftRounds == 0 || stats.DraftedTokens == 0 {
			t.Fatalf("default draft tokens produced no drafts: %+v", stats)
		}
		checkSpecStats(t, targetCtx, prompt, llama.DefaultDraftTokens)
	})

	for _, n := range []int{0, -1, 17} {
		_, err := targetCtx.GenerateWithDraft(prompt, draftCtx,
			llama.WithMaxTokens(2),
			llama.WithDraftTokens(n),
		)
		if err == nil {
			t.Fatalf("expected error for draft tokens %d", n)
		}
		if !strings.Contains(err.Error(), "invalid draft tokens") {
			t.Fatalf("unexpected error for draft tokens %d: %v", n, err)
		}
	}
}

func TestSpeculativeSmallBatchAndDraftContext(t *testing.T) {
	pair := loadSpecModels(t)
	prompt := "The capital of France is"

	t.Run("draft clamped to batch size", func(t *testing.T) {
		refCtx := pair.newReferenceContext(t,
			llama.WithBatch(4),
		)
		targetCtx, draftCtx := pair.newContexts(t,
			[]llama.ContextOption{llama.WithBatch(4)},
			[]llama.ContextOption{llama.WithBatch(4)},
		)

		expected := generateOK(t, refCtx, prompt,
			llama.WithMaxTokens(10),
			llama.WithTemperature(0),
		)
		spec := generateDraftOK(t, targetCtx, draftCtx, prompt,
			llama.WithMaxTokens(10),
			llama.WithTemperature(0),
			llama.WithDraftTokens(8),
		)
		if spec != expected {
			t.Fatalf("small batch mismatch:\ngot  %q\nwant %q", spec, expected)
		}
		stats, err := targetCtx.SpeculativeStats()
		if err != nil {
			t.Fatalf("SpeculativeStats: %v", err)
		}
		if stats.DraftRounds == 0 || stats.PromptTokens <= 0 {
			t.Fatalf("expected speculative rounds with valid stats, got %+v", stats)
		}
		if stats.DraftedTokens > 3*stats.DraftRounds {
			t.Fatalf("draft not clamped to n_batch-1: %+v", stats)
		}
	})

	t.Run("smaller draft context", func(t *testing.T) {
		refCtx := pair.newReferenceContext(t)
		targetCtx, draftCtx := pair.newContexts(t,
			nil,
			[]llama.ContextOption{llama.WithContext(64)},
		)

		expected := generateOK(t, refCtx, prompt,
			llama.WithMaxTokens(8),
			llama.WithTemperature(0),
		)
		spec := generateDraftOK(t, targetCtx, draftCtx, prompt,
			llama.WithMaxTokens(8),
			llama.WithTemperature(0),
			llama.WithDraftTokens(5),
		)
		if spec != expected {
			t.Fatalf("smaller draft context mismatch:\ngot  %q\nwant %q", spec, expected)
		}
	})

	t.Run("draft context too small", func(t *testing.T) {
		targetCtx, draftCtx := pair.newContexts(t,
			nil,
			[]llama.ContextOption{llama.WithContext(32)},
		)
		// llama.cpp pads n_ctx to a multiple of 256, so the draft context
		// below has 256 tokens while the target context has 512.
		promptForDraft := strings.Repeat("word ", 300)
		_, err := targetCtx.GenerateWithDraft(promptForDraft, draftCtx,
			llama.WithMaxTokens(10),
			llama.WithTemperature(0),
		)
		if err == nil {
			t.Fatal("expected draft context too small error")
		}
		if !strings.Contains(err.Error(), "Draft context too small") {
			t.Fatalf("unexpected error: %v", err)
		}
	})
}

func TestSpeculativeStreamingAndCallbacks(t *testing.T) {
	pair := loadSpecModels(t)
	targetCtx, draftCtx := pair.newContexts(t, nil, nil)
	prompt := "The capital of France is"

	for _, stop := range [][]string{nil, {"."}, {"also the"}} {
		name := "no stop"
		if len(stop) > 0 {
			name = "stop=" + stop[0]
		}
		t.Run(name, func(t *testing.T) {
			opts := []llama.GenerateOption{
				llama.WithMaxTokens(16),
				llama.WithTemperature(0),
				llama.WithDraftTokens(5),
			}
			if len(stop) > 0 {
				opts = append(opts, llama.WithStopWords(stop...))
			}
			nonStream, err := targetCtx.GenerateWithDraft(prompt, draftCtx, opts...)
			if err != nil {
				t.Fatalf("GenerateWithDraft: %v", err)
			}

			var accumulated strings.Builder
			err = targetCtx.GenerateWithDraftStream(prompt, draftCtx, func(token string) bool {
				accumulated.WriteString(token)
				return true
			}, opts...)
			if err != nil {
				t.Fatalf("GenerateWithDraftStream: %v", err)
			}
			if accumulated.String() != nonStream {
				t.Fatalf("streamed text mismatch:\nstream %q\nnon    %q", accumulated.String(), nonStream)
			}
		})
	}

	t.Run("callback false stops", func(t *testing.T) {
		calls := 0
		err := targetCtx.GenerateWithDraftStream(prompt, draftCtx, func(token string) bool {
			calls++
			return false
		},
			llama.WithMaxTokens(20),
			llama.WithTemperature(0),
			llama.WithDraftTokens(5),
		)
		if err != nil {
			t.Fatalf("GenerateWithDraftStream: %v", err)
		}
		if calls != 1 {
			t.Fatalf("expected callback called once, got %d", calls)
		}
	})
}

func TestSpeculativeErrorsAndClosed(t *testing.T) {
	pair := loadSpecModels(t)
	prompt := "The capital of France is"

	t.Run("closed draft context", func(t *testing.T) {
		targetCtx, draftCtx := pair.newContexts(t, nil, nil)
		if err := draftCtx.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
		_, err := targetCtx.GenerateWithDraft(prompt, draftCtx, llama.WithMaxTokens(2))
		if err == nil || err.Error() != "draft context is closed" {
			t.Fatalf("unexpected error: %v", err)
		}
	})

	t.Run("closed target context", func(t *testing.T) {
		targetCtx, draftCtx := pair.newContexts(t, nil, nil)
		if err := targetCtx.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
		_, err := targetCtx.GenerateWithDraft(prompt, draftCtx, llama.WithMaxTokens(2))
		if err == nil || err.Error() != "context is closed" {
			t.Fatalf("unexpected error: %v", err)
		}
	})

	t.Run("nil and same context", func(t *testing.T) {
		targetCtx, _ := pair.newContexts(t, nil, nil)
		if _, err := targetCtx.GenerateWithDraft(prompt, nil, llama.WithMaxTokens(2)); err == nil {
			t.Fatal("expected nil draft error")
		}
		if _, err := targetCtx.GenerateWithDraft(prompt, targetCtx, llama.WithMaxTokens(2)); err == nil {
			t.Fatal("expected same-context error")
		}
	})

	t.Run("closed models", func(t *testing.T) {
		models := loadSpecModels(t)
		targetCtx, draftCtx := models.newContexts(t, nil, nil)
		if err := models.draft.Close(); err != nil {
			t.Fatalf("Close draft model: %v", err)
		}
		if _, err := targetCtx.GenerateWithDraft(prompt, draftCtx, llama.WithMaxTokens(2)); err == nil || err.Error() != "draft model is closed" {
			t.Fatalf("unexpected draft model closed error: %v", err)
		}
		if err := models.target.Close(); err != nil {
			t.Fatalf("Close target model: %v", err)
		}
		if _, err := targetCtx.GenerateWithDraft(prompt, draftCtx, llama.WithMaxTokens(2)); err == nil || err.Error() != "model is closed" {
			t.Fatalf("unexpected target model closed error: %v", err)
		}
	})

	t.Run("incompatible draft model", func(t *testing.T) {
		incompatible := os.Getenv("GOLLAMA_INCOMPATIBLE_DRAFT_MODEL")
		if incompatible == "" {
			incompatible = os.Getenv("TEST_EMBEDDING_MODEL")
		}
		if incompatible == "" {
			t.Skip("GOLLAMA_INCOMPATIBLE_DRAFT_MODEL / TEST_EMBEDDING_MODEL not set")
		}
		incompatibleModel, err := llama.LoadModel(incompatible, llama.WithGPULayers(-1))
		if err != nil {
			t.Fatalf("load incompatible model: %v", err)
		}
		defer incompatibleModel.Close()
		incompatibleCtx, err := incompatibleModel.NewContext(
			llama.WithContext(512),
			llama.WithBatch(64),
			llama.WithThreads(4),
		)
		if err != nil {
			t.Fatalf("create incompatible context: %v", err)
		}
		defer incompatibleCtx.Close()

		targetCtx, _ := pair.newContexts(t, nil, nil)
		_, err = targetCtx.GenerateWithDraft(prompt, incompatibleCtx,
			llama.WithMaxTokens(2),
			llama.WithTemperature(0),
		)
		if err == nil {
			t.Fatal("expected incompatible vocab error")
		}
		if !strings.Contains(err.Error(), "incompatible vocabularies") {
			t.Fatalf("unexpected error: %v", err)
		}
	})
}

func TestSpeculativeConcurrentSerialization(t *testing.T) {
	pair := loadSpecModels(t)
	refCtx := pair.newReferenceContext(t)
	targetCtx, draftCtx := pair.newContexts(t, nil, nil)
	prompt := "The capital of France is"

	expected := generateOK(t, refCtx, prompt,
		llama.WithMaxTokens(6),
		llama.WithTemperature(0),
		llama.WithSeed(11),
	)

	const workers = 4
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	results := make(chan string, workers)

	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			result, err := targetCtx.GenerateWithDraft(prompt, draftCtx,
				llama.WithMaxTokens(6),
				llama.WithTemperature(0),
				llama.WithSeed(11),
				llama.WithDraftTokens(5),
			)
			if err != nil {
				errs <- err
				return
			}
			results <- result
		}()
	}
	wg.Wait()
	close(errs)
	close(results)

	for err := range errs {
		t.Fatalf("concurrent GenerateWithDraft: %v", err)
	}
	count := 0
	for result := range results {
		count++
		if result != expected {
			t.Fatalf("concurrent result mismatch:\ngot  %q\nwant %q", result, expected)
		}
	}
	if count != workers {
		t.Fatalf("expected %d results, got %d", workers, count)
	}
}

func TestSpeculativeStochasticDeterminism(t *testing.T) {
	pair := loadSpecModels(t)
	targetCtx, draftCtx := pair.newContexts(t, nil, nil)
	prompt := "The capital of France is"

	first := generateDraftOK(t, targetCtx, draftCtx, prompt,
		llama.WithMaxTokens(10),
		llama.WithTemperature(0.7),
		llama.WithSeed(12345),
		llama.WithDraftTokens(5),
	)
	second := generateDraftOK(t, targetCtx, draftCtx, prompt,
		llama.WithMaxTokens(10),
		llama.WithTemperature(0.7),
		llama.WithSeed(12345),
		llama.WithDraftTokens(5),
	)
	if first == "" {
		t.Fatal("expected non-empty stochastic output")
	}
	if first != second {
		t.Fatalf("same seed produced different output:\nfirst  %q\nsecond %q", first, second)
	}
	checkSpecStats(t, targetCtx, prompt, 5)
}

func TestSpeculativeNgramSelfDraft(t *testing.T) {
	pair := loadSpecModels(t)
	refCtx := pair.newReferenceContext(t)
	targetCtx := pair.newReferenceContext(t)
	prompt := "Repeat exactly: alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. " +
		"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. alpha"

	expected := generateOK(t, refCtx, prompt,
		llama.WithMaxTokens(20),
		llama.WithTemperature(0),
	)
	result, err := targetCtx.GenerateWithDraft(prompt, nil,
		llama.WithSpeculativeNgram(),
		llama.WithMaxTokens(20),
		llama.WithTemperature(0),
		llama.WithDraftTokens(5),
	)
	if err != nil {
		t.Fatalf("GenerateWithDraft ngram: %v", err)
	}
	if result != expected {
		t.Fatalf("ngram speculative output mismatch:\ngot  %q\nwant %q", result, expected)
	}
	checkSpecStats(t, targetCtx, prompt, 5)
	if stats, err := targetCtx.SpeculativeStats(); err == nil && stats.DraftRounds == 0 {
		t.Log("ngram draft found no repeated pattern for this model/tokenizer")
	}

	if _, err := targetCtx.GenerateWithDraft(prompt, targetCtx,
		llama.WithSpeculativeNgram(),
		llama.WithMaxTokens(2),
		llama.WithTemperature(0),
	); err == nil {
		t.Fatal("expected error when combining ngram mode with a draft context")
	}
}
