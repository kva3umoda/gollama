package llama_test

import (
	"os"
	"strings"

	llama "github.com/kva3umoda/gollama"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("Stop Sequences", Label("integration"), func() {
	var (
		modelPath string
		model     *llama.Model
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
		if model != nil {
			model.Close()
			model = nil
		}
	})

	generateFull := func(ctx *llama.Context) string {
		full, err := ctx.Generate("Hello",
			llama.WithMaxTokens(4),
			llama.WithTemperature(0),
		)
		Expect(err).NotTo(HaveOccurred())
		Expect(full).NotTo(BeEmpty())
		return full
	}

	It("trims stop word from generated output", func() {
		ctx1, err := model.NewContext(llama.WithContext(2048), llama.WithThreads(4))
		Expect(err).NotTo(HaveOccurred())
		defer ctx1.Close()
		full := generateFull(ctx1)

		ctx2, err := model.NewContext(llama.WithContext(2048), llama.WithThreads(4))
		Expect(err).NotTo(HaveOccurred())
		defer ctx2.Close()

		trimmed, err := ctx2.Generate("Hello",
			llama.WithMaxTokens(4),
			llama.WithTemperature(0),
			llama.WithStopWords(full),
		)
		Expect(err).NotTo(HaveOccurred())
		Expect(trimmed).NotTo(ContainSubstring(full))
		Expect(trimmed).To(BeEmpty())
	})

	It("keeps text before a later stop word", func() {
		ctx1, err := model.NewContext(llama.WithContext(2048), llama.WithThreads(4))
		Expect(err).NotTo(HaveOccurred())
		defer ctx1.Close()
		full := generateFull(ctx1)
		if len(full) < 5 {
			Skip("generated text too short to pick a suffix stop word")
		}
		stop := full[len(full)-3:]

		ctx2, err := model.NewContext(llama.WithContext(2048), llama.WithThreads(4))
		Expect(err).NotTo(HaveOccurred())
		defer ctx2.Close()

		trimmed, err := ctx2.Generate("Hello",
			llama.WithMaxTokens(4),
			llama.WithTemperature(0),
			llama.WithStopWords(stop),
		)
		Expect(err).NotTo(HaveOccurred())
		Expect(trimmed).NotTo(ContainSubstring(stop))
		Expect(strings.HasPrefix(full, trimmed)).To(BeTrue())
	})

	It("holds back stop words in streaming output", func() {
		ctx1, err := model.NewContext(llama.WithContext(2048), llama.WithThreads(4))
		Expect(err).NotTo(HaveOccurred())
		defer ctx1.Close()
		full := generateFull(ctx1)
		if len(full) < 5 {
			Skip("generated text too short to pick a suffix stop word")
		}
		stop := full[len(full)-3:]

		ctx2, err := model.NewContext(llama.WithContext(2048), llama.WithThreads(4))
		Expect(err).NotTo(HaveOccurred())
		defer ctx2.Close()

		var streamed strings.Builder
		err = ctx2.GenerateStream("Hello", func(token string) bool {
			streamed.WriteString(token)
			return true
		},
			llama.WithMaxTokens(4),
			llama.WithTemperature(0),
			llama.WithStopWords(stop),
		)
		Expect(err).NotTo(HaveOccurred())
		Expect(streamed.String()).NotTo(ContainSubstring(stop))
		Expect(strings.HasPrefix(full, streamed.String())).To(BeTrue())
	})

	It("stops before emitting a stop token", func() {
		ctx1, err := model.NewContext(llama.WithContext(2048), llama.WithThreads(4))
		Expect(err).NotTo(HaveOccurred())
		defer ctx1.Close()
		full := generateFull(ctx1)

		tokens, err := ctx1.Tokenize(full)
		Expect(err).NotTo(HaveOccurred())
		Expect(len(tokens)).To(BeNumerically(">", 1))
		// Drop BOS token added by tokenisation.
		stopTokens := tokens[1:]

		ctx2, err := model.NewContext(llama.WithContext(2048), llama.WithThreads(4))
		Expect(err).NotTo(HaveOccurred())
		defer ctx2.Close()

		result, err := ctx2.Generate("Hello",
			llama.WithMaxTokens(4),
			llama.WithTemperature(0),
			llama.WithStopTokens(stopTokens...),
		)
		Expect(err).NotTo(HaveOccurred())
		Expect(result).NotTo(Equal(full))
	})
})
