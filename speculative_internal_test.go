package llama

import (
	"strings"
	"testing"
)

func TestSpeculativeDefaultsAndValidation(t *testing.T) {
	if DefaultDraftTokens != 5 {
		t.Fatalf("DefaultDraftTokens = %d, want 5", DefaultDraftTokens)
	}
	if MinDraftTokens != 1 || MaxDraftTokens != 16 {
		t.Fatalf("draft token bounds = %d..%d, want 1..16", MinDraftTokens, MaxDraftTokens)
	}

	cfg := defaultGenerateConfig
	if cfg.draftTokens != DefaultDraftTokens {
		t.Fatalf("default draftTokens = %d, want %d", cfg.draftTokens, DefaultDraftTokens)
	}
	WithDraftTokens(8)(&cfg)
	if cfg.draftTokens != 8 {
		t.Fatalf("WithDraftTokens(8) did not apply: %d", cfg.draftTokens)
	}

	for _, n := range []int{MinDraftTokens, 4, DefaultDraftTokens, MaxDraftTokens} {
		if err := validateDraftTokens(n); err != nil {
			t.Fatalf("validateDraftTokens(%d) failed: %v", n, err)
		}
	}
	for _, n := range []int{0, -1, MaxDraftTokens + 1} {
		err := validateDraftTokens(n)
		if err == nil {
			t.Fatalf("validateDraftTokens(%d) unexpectedly succeeded", n)
		}
		if !strings.Contains(err.Error(), "invalid draft tokens") {
			t.Fatalf("validateDraftTokens(%d) error = %v", n, err)
		}
	}
}
