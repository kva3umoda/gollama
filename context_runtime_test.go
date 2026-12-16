package llama_test

import (
	"os"

	llama "github.com/kva3umoda/gollama"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("Context Options and Runtime Info", Label("integration"), func() {
	var (
		modelPath string
		model     *llama.Model
		ctx       *llama.Context
	)

	BeforeEach(func() {
		modelPath = os.Getenv("TEST_CHAT_MODEL")
		if modelPath == "" {
			Skip("TEST_CHAT_MODEL not set - skipping integration tests")
		}

		var err error
		model, err = llama.LoadModel(modelPath, llama.WithGPULayers(0))
		Expect(err).NotTo(HaveOccurred())
	})

	AfterEach(func() {
		if ctx != nil {
			ctx.Close()
			ctx = nil
		}
		if model != nil {
			model.Close()
			model = nil
		}
	})

	It("reports applied default runtime configuration", func() {
		var err error
		ctx, err = model.NewContext(llama.WithContext(2048))
		Expect(err).NotTo(HaveOccurred())

		info, err := ctx.RuntimeInfo()
		Expect(err).NotTo(HaveOccurred())
		Expect(info.ContextSize).To(Equal(2048))
		Expect(info.BatchSize).To(Equal(512))
		Expect(info.UBatchSize).To(Equal(512))
		Expect(info.TypeK).To(Equal("q8_0"))
		Expect(info.TypeV).To(Equal("q8_0"))
		Expect(info.KVCacheType).To(Equal("q8_0"))
		Expect(info.KVCacheSizeMB).To(BeNumerically(">", 0))
		Expect(info.TotalLayers).To(BeNumerically(">", 0))
		Expect(info.GPULayersLoaded).To(Equal(0))
		Expect(info.LoadMode).To(Equal("mmap"))
		Expect(info.OffloadKQV).To(BeTrue())
		Expect(info.NoPerf).To(BeTrue())
	})

	It("applies WithUBatch", func() {
		var err error
		ctx, err = model.NewContext(
			llama.WithContext(4096),
			llama.WithBatch(1024),
			llama.WithUBatch(512),
		)
		Expect(err).NotTo(HaveOccurred())

		info, err := ctx.RuntimeInfo()
		Expect(err).NotTo(HaveOccurred())
		Expect(info.BatchSize).To(Equal(1024))
		Expect(info.UBatchSize).To(Equal(512))
	})

	It("clamps implicit ubatch to a small context", func() {
		var err error
		ctx, err = model.NewContext(llama.WithContext(256))
		Expect(err).NotTo(HaveOccurred())

		info, err := ctx.RuntimeInfo()
		Expect(err).NotTo(HaveOccurred())
		Expect(info.BatchSize).To(Equal(256))
		Expect(info.UBatchSize).To(Equal(256))
	})

	It("rejects n_ubatch greater than n_batch", func() {
		var err error
		_, err = model.NewContext(
			llama.WithContext(2048),
			llama.WithBatch(512),
			llama.WithUBatch(1024),
		)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("n_ubatch"))
		Expect(err.Error()).To(ContainSubstring("n_batch"))
	})

	It("rejects n_ubatch greater than n_ctx", func() {
		var err error
		_, err = model.NewContext(
			llama.WithContext(512),
			llama.WithBatch(2048),
			llama.WithUBatch(1024),
		)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("n_ubatch"))
		Expect(err.Error()).To(ContainSubstring("n_ctx"))
	})

	It("rejects unknown KV cache types", func() {
		var err error
		_, err = model.NewContext(
			llama.WithContext(2048),
			llama.WithKVCacheType("q2_k"),
		)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("unknown kv cache type"))
	})

	It("rejects unknown flash attention modes", func() {
		var err error
		_, err = model.NewContext(
			llama.WithContext(2048),
			llama.WithFlashAttn("sometimes"),
		)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("unknown flash attention mode"))
	})

	It("maps deprecated WithF16Memory to F16 KV cache types", func() {
		var err error
		ctx, err = model.NewContext(
			llama.WithContext(2048),
			llama.WithF16Memory(),
		)
		Expect(err).NotTo(HaveOccurred())

		info, err := ctx.RuntimeInfo()
		Expect(err).NotTo(HaveOccurred())
		Expect(info.TypeK).To(Equal("f16"))
		Expect(info.TypeV).To(Equal("f16"))
		Expect(info.KVCacheType).To(Equal("f16"))
	})

	It("applies offload_kqv and no_perf settings", func() {
		var err error
		ctx, err = model.NewContext(
			llama.WithContext(2048),
			llama.WithOffloadKQV(false),
			llama.WithContextNoPerf(false),
		)
		Expect(err).NotTo(HaveOccurred())

		info, err := ctx.RuntimeInfo()
		Expect(err).NotTo(HaveOccurred())
		Expect(info.OffloadKQV).To(BeFalse())
		Expect(info.NoPerf).To(BeFalse())
	})

	It("populates Runtime through Context.Stats", func() {
		var err error
		ctx, err = model.NewContext(
			llama.WithContext(2048),
			llama.WithBatch(1024),
			llama.WithUBatch(256),
		)
		Expect(err).NotTo(HaveOccurred())

		stats, err := ctx.Stats()
		Expect(err).NotTo(HaveOccurred())
		Expect(stats.Runtime.ContextSize).To(Equal(2048))
		Expect(stats.Runtime.BatchSize).To(Equal(1024))
		Expect(stats.Runtime.UBatchSize).To(Equal(256))
		Expect(stats.Runtime.TypeK).To(Equal("q8_0"))
		Expect(stats.Runtime.KVCacheSizeMB).To(BeNumerically(">", 0))
		Expect(stats.Metadata.Architecture).NotTo(BeEmpty())
	})

	It("returns an error from RuntimeInfo after close", func() {
		var err error
		ctx, err = model.NewContext(llama.WithContext(2048))
		Expect(err).NotTo(HaveOccurred())
		Expect(ctx.Close()).To(Succeed())

		_, err = ctx.RuntimeInfo()
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(Equal("context is closed"))
		ctx = nil
	})
})

var _ = Describe("Model Load Mode and Tensor Split", func() {
	It("rejects negative GPU layers other than -1", func() {
		_, err := llama.LoadModel("/nonexistent/model.gguf", llama.WithGPULayers(-2))
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("invalid GPU layers"))
	})

	It("rejects invalid main_gpu values", func() {
		_, err := llama.LoadModel("/nonexistent/model.gguf", llama.WithMainGPU("abc"))
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("invalid main_gpu"))

		_, err = llama.LoadModel("/nonexistent/model.gguf", llama.WithMainGPU("-1"))
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("invalid main_gpu"))
	})

	It("rejects unknown split modes", func() {
		_, err := llama.LoadModel("/nonexistent/model.gguf", llama.WithSplitMode("diagonal"))
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("unknown split mode"))
	})

	It("rejects malformed tensor splits", func() {
		_, err := llama.LoadModel("/nonexistent/model.gguf", llama.WithTensorSplit("0.6,bad"))
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("invalid tensor_split"))

		_, err = llama.LoadModel("/nonexistent/model.gguf", llama.WithTensorSplit("-0.5,1.5"))
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("invalid tensor_split"))
	})

	Context("with a valid model", func() {
		var modelPath string

		BeforeEach(func() {
			modelPath = os.Getenv("TEST_CHAT_MODEL")
			if modelPath == "" {
				Skip("TEST_CHAT_MODEL not set - skipping integration tests")
			}
		})

		It("applies WithMMap(false) as load mode none", func() {
			model, err := llama.LoadModel(modelPath,
				llama.WithGPULayers(0),
				llama.WithMMap(false),
			)
			Expect(err).NotTo(HaveOccurred())
			defer model.Close()

			ctx, err := model.NewContext(llama.WithContext(2048))
			Expect(err).NotTo(HaveOccurred())
			defer ctx.Close()

			info, err := ctx.RuntimeInfo()
			Expect(err).NotTo(HaveOccurred())
			Expect(info.LoadMode).To(Equal("none"))
		})

		It("applies an explicit WithLoadMode", func() {
			model, err := llama.LoadModel(modelPath,
				llama.WithGPULayers(0),
				llama.WithLoadMode(llama.LoadModeAuto),
			)
			Expect(err).NotTo(HaveOccurred())
			defer model.Close()

			ctx, err := model.NewContext(llama.WithContext(2048))
			Expect(err).NotTo(HaveOccurred())
			defer ctx.Close()

			info, err := ctx.RuntimeInfo()
			Expect(err).NotTo(HaveOccurred())
			Expect(info.LoadMode).To(Equal("auto"))
		})

		It("accepts a valid WithTensorSplit", func() {
			model, err := llama.LoadModel(modelPath,
				llama.WithGPULayers(0),
				llama.WithSplitMode("layer"),
				llama.WithTensorSplit("0.6,0.4"),
			)
			Expect(err).NotTo(HaveOccurred())
			defer model.Close()

			ctx, err := model.NewContext(llama.WithContext(2048))
			Expect(err).NotTo(HaveOccurred())
			defer ctx.Close()

			info, err := ctx.RuntimeInfo()
			Expect(err).NotTo(HaveOccurred())
			Expect(info.ContextSize).To(Equal(2048))
		})
	})
})
