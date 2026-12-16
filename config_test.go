package llama

import (
	"strings"
	"testing"
)

func TestResolveModelLoadMode(t *testing.T) {
	tests := []struct {
		name string
		cfg  modelConfig
		want LoadMode
	}{
		{
			name: "default mmap enabled",
			cfg:  defaultModelConfig,
			want: LoadModeMMap,
		},
		{
			name: "mmap disabled",
			cfg:  modelConfig{mmap: false, mlock: false, loadMode: LoadModeUnset},
			want: LoadModeNone,
		},
		{
			name: "mlock with default mmap",
			cfg:  modelConfig{mmap: true, mlock: true, loadMode: LoadModeUnset},
			want: LoadModeMMapMLock,
		},
		{
			name: "mlock without mmap",
			cfg:  modelConfig{mmap: false, mlock: true, loadMode: LoadModeUnset},
			want: LoadModeMLock,
		},
		{
			name: "explicit mode overrides flags",
			cfg:  modelConfig{mmap: true, mlock: true, loadMode: LoadModeDirectIO},
			want: LoadModeDirectIO,
		},
		{
			name: "explicit auto",
			cfg:  modelConfig{loadMode: LoadModeAuto},
			want: LoadModeAuto,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := resolveModelLoadMode(tt.cfg); got != tt.want {
				t.Fatalf("resolveModelLoadMode() = %v (%s), want %v (%s)", got, got, tt.want, tt.want)
			}
		})
	}
}

func TestLoadModeString(t *testing.T) {
	want := map[LoadMode]string{
		LoadModeAuto:        "auto",
		LoadModeNone:        "none",
		LoadModeMMap:        "mmap",
		LoadModeMLock:       "mlock",
		LoadModeMMapMLock:   "mmap_mlock",
		LoadModeDirectIO:    "direct_io",
		LoadModeUnset:       "unknown",
		LoadMode(-12345678): "unknown",
	}
	for mode, expected := range want {
		if got := mode.String(); got != expected {
			t.Errorf("LoadMode(%d).String() = %q, want %q", mode, got, expected)
		}
	}
}

func TestSplitModeValue(t *testing.T) {
	valid := map[string]int{
		"none":   0,
		"layer":  1,
		"row":    2,
		"tensor": 3,
	}
	for mode, want := range valid {
		got, err := splitModeValue(mode)
		if err != nil {
			t.Fatalf("splitModeValue(%q) returned error: %v", mode, err)
		}
		if got != want {
			t.Fatalf("splitModeValue(%q) = %d, want %d", mode, got, want)
		}
	}
	if _, err := splitModeValue("bogus"); err == nil || !strings.Contains(err.Error(), "unknown split mode") {
		t.Fatalf("splitModeValue(bogus) error = %v, want unknown split mode", err)
	}
}

func TestResolveModelConfigValidation(t *testing.T) {
	if _, _, err := resolveModelConfig(&modelConfig{gpuLayers: -2, splitMode: "layer"}); err == nil || !strings.Contains(err.Error(), "invalid GPU layers") {
		t.Fatalf("expected invalid GPU layers error, got %v", err)
	}
	if _, _, err := resolveModelConfig(&modelConfig{gpuLayers: 0, loadMode: LoadModeUnset, splitMode: "bogus"}); err == nil || !strings.Contains(err.Error(), "unknown split mode") {
		t.Fatalf("expected unknown split mode error, got %v", err)
	}
}

func TestValidateContextConfig(t *testing.T) {
	valid := defaultContextConfig
	if err := validateContextConfig(&valid); err != nil {
		t.Fatalf("default config should be valid: %v", err)
	}

	badKV := defaultContextConfig
	badKV.kvCacheType = "q2_k"
	if err := validateContextConfig(&badKV); err == nil || !strings.Contains(err.Error(), "unknown kv cache type") {
		t.Fatalf("expected unknown kv cache type error, got %v", err)
	}

	badFA := defaultContextConfig
	badFA.flashAttn = "sometimes"
	if err := validateContextConfig(&badFA); err == nil || !strings.Contains(err.Error(), "unknown flash attention mode") {
		t.Fatalf("expected unknown flash attention mode error, got %v", err)
	}

	badUbatch := defaultContextConfig
	badUbatch.batchSize = 512
	badUbatch.ubatchSize = 1024
	badUbatch.ubatchExplicit = true
	if err := validateContextConfig(&badUbatch); err == nil || !strings.Contains(err.Error(), "must not exceed n_batch") {
		t.Fatalf("expected ubatch > batch error, got %v", err)
	}

	zeroUbatch := defaultContextConfig
	zeroUbatch.ubatchSize = 0
	if err := validateContextConfig(&zeroUbatch); err == nil || !strings.Contains(err.Error(), "invalid n_ubatch") {
		t.Fatalf("expected invalid n_ubatch error, got %v", err)
	}
}

func TestResolveContextBatchLimits(t *testing.T) {
	cfg := contextConfig{
		contextSize: 32,
		batchSize:   512,
		ubatchSize:  512,
	}
	if err := resolveContextBatchLimits(&cfg); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if cfg.batchSize != 32 || cfg.ubatchSize != 32 {
		t.Fatalf("expected batch and ubatch clamped to 32, got batch=%d ubatch=%d", cfg.batchSize, cfg.ubatchSize)
	}

	explicit := contextConfig{
		contextSize:    2048,
		batchSize:      512,
		ubatchSize:     512,
		ubatchExplicit: true,
	}
	if err := resolveContextBatchLimits(&explicit); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	tooBig := defaultContextConfig
	tooBig.contextSize = 512
	tooBig.batchSize = 2048
	tooBig.ubatchSize = 1024
	tooBig.ubatchExplicit = true
	if err := validateContextConfig(&tooBig); err == nil || !strings.Contains(err.Error(), "must not exceed n_ctx") {
		t.Fatalf("expected ubatch > n_ctx error, got %v", err)
	}
}

func TestOptionSetters(t *testing.T) {
	ctxCfg := defaultContextConfig
	WithUBatch(256)(&ctxCfg)
	if ctxCfg.ubatchSize != 256 || !ctxCfg.ubatchExplicit {
		t.Fatalf("WithUBatch did not set explicit size: %+v", ctxCfg)
	}
	WithF16Memory()(&ctxCfg)
	if !ctxCfg.f16Memory || ctxCfg.kvCacheType != "f16" {
		t.Fatalf("WithF16Memory did not select f16: %+v", ctxCfg)
	}
	WithOffloadKQV(false)(&ctxCfg)
	if ctxCfg.offloadKQV {
		t.Fatal("WithOffloadKQV(false) did not apply")
	}
	WithContextNoPerf(false)(&ctxCfg)
	if ctxCfg.contextNoPerf {
		t.Fatal("WithContextNoPerf(false) did not apply")
	}

	genCfg := defaultGenerateConfig
	WithStopTokens(7, 8)(&genCfg)
	if len(genCfg.stopTokens) != 2 || genCfg.stopTokens[1] != 8 {
		t.Fatalf("WithStopTokens did not apply: %+v", genCfg.stopTokens)
	}
	WithSamplerNoPerf(true)(&genCfg)
	if !genCfg.samplerNoPerf {
		t.Fatal("WithSamplerNoPerf(true) did not apply")
	}

	modelCfg := defaultModelConfig
	WithLoadMode(LoadModeDirectIO)(&modelCfg)
	if resolveModelLoadMode(modelCfg) != LoadModeDirectIO {
		t.Fatal("WithLoadMode did not override derived mode")
	}
	WithSplitMode("row")(&modelCfg)
	if modelCfg.splitMode != "row" {
		t.Fatalf("WithSplitMode did not apply: %q", modelCfg.splitMode)
	}
}
