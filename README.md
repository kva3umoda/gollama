# gollama: Run LLMs locally with Go

[![Go Reference](https://pkg.go.dev/badge/github.com/kva3umoda/gollama.svg)](https://pkg.go.dev/github.com/kva3umoda/gollama)

Go bindings for [llama.cpp](https://github.com/ggml-org/llama.cpp), enabling you to run large
language models locally with GPU acceleration. Production-ready library with thread-safe concurrent
inference and comprehensive test coverage. Integrate LLM inference directly into Go applications
with a clean, idiomatic API.

This repository is an independently maintained fork of
[gollama](https://github.com/godeps/gollama) (which itself descends from
[go-skynet/go-llama.cpp](https://github.com/go-skynet/go-llama.cpp)). The fork tracks
[llama.cpp](https://github.com/ggml-org/llama.cpp) directly and uses its own semantic versioning
(tags such as `v0.2.0`), independent of upstream gollama versions or `-patch.N` suffixes.

**Documentation**:

- **Getting started**: [Installation guide](docs/getting-started.md) |
  [API guide](docs/api-guide.md) | [Build options](docs/building.md)
- **Migration**: [v1 to v2 migration guide](MIGRATION.md) for upgrading from the old API
- **API reference**: [pkg.go.dev](https://pkg.go.dev/github.com/kva3umoda/gollama) (complete godoc
  with examples)
- **Examples**: [Working code examples](examples/) for chat, streaming, embeddings, speculative
  decoding
- **Upstream**: [llama.cpp](https://github.com/ggml-org/llama.cpp) for model formats and engine
  details
- **中文文档**: [README.zh-CN.md](README.zh-CN.md)

## Quick start

```bash
# Clone
git clone https://github.com/kva3umoda/gollama
cd gollama

# Build the native libraries (requires cmake and a C/C++ toolchain).
# For a CUDA build see "Prebuilt libraries" below.
make libbinding.a

# Download a test model
wget https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf

# Run an example (Linux). On macOS use DYLD_LIBRARY_PATH instead.
export LD_LIBRARY_PATH=$PWD
go run ./examples/simple -m Qwen3-0.6B-Q8_0.gguf -p "Hello world" -n 50
```

## Prebuilt libraries

Binary artifacts are published as [GitHub Release](https://github.com/kva3umoda/gollama/releases)
assets (they are not committed to git). Each archive contains `libbinding.a`,
`libcommon.a` and the shared llama.cpp libraries (`libllama.so*`, `libggml*.so*`)
for linux/amd64:

- `gollama-<tag>-linux_amd64-cpu.tar.gz` — CPU build (OpenMP)
- `gollama-<tag>-linux_amd64-cuda_sm86.tar.gz` — CUDA build for Ampere sm_86
  (RTX 30xx) plus `libggml-cuda.so`; requires an NVIDIA driver with CUDA 13 runtime

To link a consumer project against them, extract into `prebuilt/linux_amd64/`
and point the toolchain at it:

```bash
mkdir -p prebuilt/linux_amd64
tar xzf gollama-<tag>-linux_amd64-cuda_sm86.tar.gz -C prebuilt/linux_amd64

export LIBRARY_PATH=$PWD/prebuilt/linux_amd64      # link time
export LD_LIBRARY_PATH=$PWD/prebuilt/linux_amd64   # runtime (needed for go run)
go build ./...
```

The cgo flags embed `-L${SRCDIR}/prebuilt/<os>_<arch>` and rpath
`$ORIGIN/prebuilt/<os>_<arch>`, so a compiled binary finds the shared libraries
automatically when they sit in `prebuilt/linux_amd64/` next to the executable.

To build and stage the artifacts for the current platform yourself:

```bash
./scripts/build-prebuilt.sh                                   # CPU
BUILD_TYPE=cublas CUDA_ARCHITECTURES=86 ./scripts/build-prebuilt.sh   # CUDA sm_86
```

Other platforms (darwin, windows, other CUDA architectures) are not published;
build them from source with `make libbinding.a` (`BUILD_TYPE=cublas|metal|...`).

## Basic usage

```go
package main

import (
    "context"
    "fmt"
    llama "github.com/kva3umoda/gollama"
)

func main() {
    // Load model weights (ModelOption: WithGPULayers, WithMLock, etc.)
    model, err := llama.LoadModel(
        "/path/to/model.gguf",
        llama.WithGPULayers(-1), // Offload all layers to GPU
    )
    if err != nil {
        panic(err)
    }
    defer model.Close()

    // Create execution context (ContextOption: WithContext, WithBatch, etc.)
    ctx, err := model.NewContext(
        llama.WithContext(2048),
        llama.WithKVCacheType("f16"),
    )
    if err != nil {
        panic(err)
    }
    defer ctx.Close()

    // Chat completion (uses model's chat template)
    messages := []llama.ChatMessage{
        {Role: "system", Content: "You are a helpful assistant."},
        {Role: "user", Content: "What is the capital of France?"},
    }
    response, err := ctx.Chat(context.Background(), messages, llama.ChatOptions{
        MaxTokens: llama.Int(100),
    })
    if err != nil {
        panic(err)
    }
    fmt.Println(response.Content)

    // Or raw text generation
    text, err := ctx.Generate("Hello world", llama.WithMaxTokens(50))
    if err != nil {
        panic(err)
    }
    fmt.Println(text)
}
```

When building, set these environment variables:

```bash
export LIBRARY_PATH=$PWD C_INCLUDE_PATH=$PWD LD_LIBRARY_PATH=$PWD
```

## Key capabilities

**Text generation and chat**: Generate text with LLMs using native chat completion (with automatic
chat template formatting) or raw text generation. Extract embeddings for semantic search,
clustering, and similarity tasks.

**GPU acceleration**: Supports NVIDIA (CUDA), AMD (ROCm), Apple Silicon (Metal), Intel (SYCL), and
cross-platform acceleration (Vulkan, OpenCL). Eight backend options cover virtually all modern GPU
hardware, plus distributed inference via RPC.

**Production ready**: Comprehensive test suite with almost 400 test cases and CI validation
including CUDA builds. Active development tracking llama.cpp releases - maintained for production
use, not a demo project.

**Advanced features**: Model/Context separation enables efficient VRAM usage - load model weights
once, create multiple contexts with different configurations. Cache common prompt prefixes to avoid
recomputing system prompts across thousands of generations. Serve multiple concurrent requests with
a single model loaded in VRAM (no weight duplication). Stream tokens via callbacks or buffered
channels (decouples GPU inference from slow processing). Speculative decoding for 2-3× generation
speedup.

## Architecture

The library bridges Go and C++ using CGO, keeping the heavy computation in llama.cpp's optimised
C++ code whilst providing a clean Go API. This minimises CGO overhead whilst maximising
performance.

**Model/Context separation**: The API separates model weights (Model) from execution state
(Context). Load model weights once, create multiple contexts with different configurations. Each
context maintains its own KV cache and state for independent inference operations.

Key components:

- `wrapper.cpp`/`wrapper.h` - CGO interface to llama.cpp
- `model.go` - Model loading and weight management (thread-safe)
- `context.go` - Execution contexts for inference (one per goroutine)
- Clean Go API with comprehensive godoc comments
- `llama.cpp/` - Vendored upstream (git subtree) tracking llama.cpp releases

The design uses functional options for configuration (ModelOption vs ContextOption), explicit
context creation for thread safety, automatic KV cache prefix reuse for performance, resource
management with finalizers, and streaming callbacks via cgo.Handle for safe Go-C interaction.

## Licence

MIT
