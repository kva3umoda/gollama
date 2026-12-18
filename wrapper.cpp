#include "wrapper.h"
#include "llama.cpp/include/llama.h"
#include "llama.cpp/ggml/include/ggml.h"
#include "llama.cpp/common/common.h"
#include "llama.cpp/common/sampling.h"
#include "llama.cpp/common/speculative.h"
#include "llama.cpp/common/chat.h"
#include "llama.cpp/third_party/nlohmann/json.hpp"
#include "llama.cpp/src/llama-ext.h"

#include <string>
#include <vector>
#include <initializer_list>
#include <memory>
#include <cstring>
#include <cmath>
#include <cerrno>
#include <cstdlib>
#include <algorithm>

// CUDA backend header for GPU info
#ifdef GGML_USE_CUDA
#include "llama.cpp/ggml/include/ggml-cuda.h"
#endif

// Global error handling
static std::string g_last_error;

// Local replacements for the removed common_batch_clear/common_batch_add
// helpers (llama.cpp b13306): the legacy llama_batch struct and llama_decode
// remain available as deprecated compatibility API.
static void mt_batch_clear(llama_batch & batch) {
    batch.n_tokens = 0;
}

static void mt_batch_add(llama_batch & batch, llama_token id, llama_pos pos,
                         std::initializer_list<llama_seq_id> seq_ids, bool logits) {
    const int32_t i = batch.n_tokens++;
    batch.token[i] = id;
    batch.pos[i] = pos;
    batch.n_seq_id[i] = static_cast<int32_t>(seq_ids.size());
    int32_t j = 0;
    for (llama_seq_id seq : seq_ids) {
        batch.seq_id[i][j++] = seq;
    }
    batch.logits[i] = logits ? 1 : 0;
}

// Global log level control
static ggml_log_level g_min_log_level = GGML_LOG_LEVEL_INFO;

// Log callback that respects LLAMA_LOG environment variable
static void llama_log_callback(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level >= g_min_log_level) {
        fprintf(stderr, "%s", text);
    }
}

extern "C" {

// Initialise logging based on LLAMA_LOG environment variable
// Supported values: none, debug, info (default), warn, error
void llama_wrapper_init_logging() {
    const char* log_level = std::getenv("LLAMA_LOG");
    if (log_level != nullptr) {
        std::string level_str(log_level);
        if (level_str == "none") {
            g_min_log_level = GGML_LOG_LEVEL_NONE;
        } else if (level_str == "debug") {
            g_min_log_level = GGML_LOG_LEVEL_DEBUG;
        } else if (level_str == "info") {
            g_min_log_level = GGML_LOG_LEVEL_INFO;
        } else if (level_str == "warn") {
            g_min_log_level = GGML_LOG_LEVEL_WARN;
        } else if (level_str == "error") {
            g_min_log_level = GGML_LOG_LEVEL_ERROR;
        }
    }
    llama_log_set(llama_log_callback, nullptr);
}

// Forward declarations of Go callback functions
extern bool goTokenCallback(uintptr_t handle, const char* token);
extern bool goProgressCallback(float progress, void* user_data);

// Separate wrappers for model and context
struct llama_wrapper_model_t {
    llama_model* model;
    int n_gpu_layers;              // Number of GPU layers requested (for stats reporting)
    llama_load_mode load_mode;     // Load mode passed to llama.cpp
};

struct llama_wrapper_context_t {
    llama_context* ctx;
    llama_model* model;            // Reference to parent model
    ggml_type type_k;              // Applied K cache type
    ggml_type type_v;              // Applied V cache type
    bool offload_kqv;              // Applied KQV offload setting
    bool no_perf;                  // Applied performance timing setting
    std::vector<int> cached_tokens;  // Cache for prefix matching optimisation

    // Statistics from the most recent generation call (normal or speculative).
    int spec_prompt_tokens = 0;
    int spec_generated_tokens = 0;
    int spec_drafted_tokens = 0;
    int spec_accepted_tokens = 0;
    int spec_draft_rounds = 0;
};

const char* llama_wrapper_last_error() {
    return g_last_error.c_str();
}

void llama_wrapper_free_result(char* result) {
    if (result) {
        free(result);
    }
}

// Static no-op callback for silent loading
static bool silent_progress_callback(float progress, void* user_data) {
    (void)progress;
    (void)user_data;
    return true;  // Continue loading
}

// Trim leading and trailing ASCII whitespace.
static std::string trim_copy(const std::string & value) {
    const char * ws = " \t\r\n";
    size_t begin = value.find_first_not_of(ws);
    if (begin == std::string::npos) {
        return "";
    }
    size_t end = value.find_last_not_of(ws);
    return value.substr(begin, end - begin + 1);
}

// Parse comma-separated tensor split proportions into a fixed-size device array.
static bool parse_tensor_split(const char * raw, std::vector<float> & out, std::string & error) {
    out.assign(llama_max_devices(), 0.0f);
    if (raw == nullptr || raw[0] == '\0') {
        return true;
    }

    std::string input(raw);
    size_t start = 0;
    size_t index = 0;
    while (true) {
        size_t separator = input.find(',', start);
        std::string item = trim_copy(input.substr(start, separator == std::string::npos ? std::string::npos : separator - start));
        if (item.empty()) {
            error = "empty entry in tensor_split";
            return false;
        }
        if (index >= out.size()) {
            error = "too many entries in tensor_split (max " + std::to_string(out.size()) + ")";
            return false;
        }

        errno = 0;
        char * end = nullptr;
        float value = std::strtof(item.c_str(), &end);
        if (end == item.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(value) || value < 0.0f) {
            error = "invalid tensor_split value '" + item + "'";
            return false;
        }
        out[index++] = value;

        if (separator == std::string::npos) {
            break;
        }
        start = separator + 1;
    }

    return true;
}

// Convert our params to llama.cpp model params
static struct llama_model_params convert_model_params(llama_wrapper_model_params params, const float * tensor_split) {
    struct llama_model_params model_params = llama_model_default_params();

    // -1 means "all layers" and is also the llama.cpp default
    if (params.n_gpu_layers != -1) {
        model_params.n_gpu_layers = params.n_gpu_layers;
    }

    model_params.load_mode = static_cast<llama_load_mode>(params.load_mode);
    model_params.split_mode = static_cast<llama_split_mode>(params.split_mode);
    model_params.main_gpu = params.main_gpu;
    model_params.no_host = false;

    if (tensor_split != nullptr) {
        model_params.tensor_split = tensor_split;
        if (model_params.split_mode == LLAMA_SPLIT_MODE_NONE) {
            model_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }
    }

    // Configure progress callback
    if (params.disable_progress_callback) {
        model_params.progress_callback = silent_progress_callback;
        model_params.progress_callback_user_data = nullptr;
    } else if (params.progress_callback) {
        model_params.progress_callback = params.progress_callback;
        model_params.progress_callback_user_data = params.progress_callback_user_data;
    }
    // Otherwise NULL -> llama.cpp installs default dot printer

    return model_params;
}

// Convert our params to llama.cpp context params
static bool convert_context_params(llama_wrapper_context_params params, struct llama_context_params & ctx_params, std::string & error) {
    ctx_params = llama_context_default_params();
    ctx_params.n_ctx = params.n_ctx > 0 ? params.n_ctx : 2048;
    ctx_params.n_batch = params.n_batch > 0 ? params.n_batch : 512;
    if (params.n_ubatch > 0) {
        if (params.n_ubatch > (int) ctx_params.n_batch) {
            error = "n_ubatch (" + std::to_string(params.n_ubatch) + ") must not exceed n_batch (" + std::to_string(ctx_params.n_batch) + ")";
            return false;
        }
        if (params.n_ubatch > (int) ctx_params.n_ctx) {
            error = "n_ubatch (" + std::to_string(params.n_ubatch) + ") must not exceed n_ctx (" + std::to_string(ctx_params.n_ctx) + ")";
            return false;
        }
        ctx_params.n_ubatch = static_cast<uint32_t>(params.n_ubatch);
    }
    ctx_params.n_threads = params.n_threads > 0 ? params.n_threads : 4;
    ctx_params.n_threads_batch = params.n_threads_batch > 0 ? params.n_threads_batch : ctx_params.n_threads;
    ctx_params.n_seq_max = params.n_parallel > 0 ? params.n_parallel : 1;
    ctx_params.embeddings = params.embeddings;
    ctx_params.offload_kqv = params.offload_kqv;
    ctx_params.no_perf = params.no_perf;

    bool kv_type_set = false;
    if (params.kv_cache_type != nullptr && params.kv_cache_type[0] != '\0') {
        std::string cache_type(params.kv_cache_type);
        if (cache_type == "f16") {
            ctx_params.type_k = GGML_TYPE_F16;
            ctx_params.type_v = GGML_TYPE_F16;
        } else if (cache_type == "q8_0") {
            ctx_params.type_k = GGML_TYPE_Q8_0;
            ctx_params.type_v = GGML_TYPE_Q8_0;
        } else if (cache_type == "q4_0") {
            ctx_params.type_k = GGML_TYPE_Q4_0;
            ctx_params.type_v = GGML_TYPE_Q4_0;
        } else {
            error = "unknown kv cache type: '" + cache_type + "'";
            return false;
        }
        kv_type_set = true;
    }
    if (!kv_type_set && params.f16_memory) {
        ctx_params.type_k = GGML_TYPE_F16;
        ctx_params.type_v = GGML_TYPE_F16;
    }

    if (params.flash_attn != nullptr && params.flash_attn[0] != '\0') {
        std::string fa_mode(params.flash_attn);
        if (fa_mode == "enabled") {
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        } else if (fa_mode == "disabled") {
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        } else if (fa_mode == "auto") {
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        } else {
            error = "unknown flash attention mode: '" + fa_mode + "'";
            return false;
        }
    }

    return true;
}

void* llama_wrapper_model_load(const char* model_path, llama_wrapper_model_params params) {
    if (!model_path) {
        g_last_error = "Model path cannot be null";
        return nullptr;
    }
    if (params.n_gpu_layers < -1) {
        g_last_error = "invalid n_gpu_layers: " + std::to_string(params.n_gpu_layers) + " (must be >= 0 or -1)";
        return nullptr;
    }
    if (params.main_gpu < 0) {
        g_last_error = "invalid main_gpu: " + std::to_string(params.main_gpu) + " (must be >= 0)";
        return nullptr;
    }
    if (params.load_mode < LLAMA_LOAD_MODE_AUTO || params.load_mode > LLAMA_LOAD_MODE_DIRECT_IO) {
        g_last_error = "invalid load_mode: " + std::to_string(params.load_mode);
        return nullptr;
    }
    if (params.split_mode < LLAMA_SPLIT_MODE_NONE || params.split_mode > LLAMA_SPLIT_MODE_TENSOR) {
        g_last_error = "invalid split_mode: " + std::to_string(params.split_mode);
        return nullptr;
    }

    try {
        // Parse tensor split before touching the model so errors are clear.
        std::vector<float> tensor_split_storage;
        const bool has_tensor_split = params.tensor_split != nullptr && params.tensor_split[0] != '\0';
        if (has_tensor_split) {
            std::string parse_error;
            if (!parse_tensor_split(params.tensor_split, tensor_split_storage, parse_error)) {
                g_last_error = "invalid tensor_split: " + parse_error;
                return nullptr;
            }
        }

        // Initialize llama backend
        llama_backend_init();

        // Load model (weights only)
        auto model_params = convert_model_params(params, has_tensor_split ? tensor_split_storage.data() : nullptr);
        llama_model* model = llama_model_load_from_file(model_path, model_params);
        if (!model) {
            g_last_error = "Failed to load model from: " + std::string(model_path);
            return nullptr;
        }

        // Create wrapper (model only, no context)
        auto wrapper = new llama_wrapper_model_t();
        wrapper->model = model;
        // Store GPU layers for stats reporting (-1 means all layers)
        wrapper->n_gpu_layers = (params.n_gpu_layers == -1) ? llama_model_n_layer(model) : params.n_gpu_layers;
        wrapper->load_mode = model_params.load_mode;

        return wrapper;
    } catch (const std::exception& e) {
        g_last_error = "Exception loading model: " + std::string(e.what());
        return nullptr;
    }
}

void llama_wrapper_model_free(void* model) {
    if (!model) return;

    auto wrapper = static_cast<llama_wrapper_model_t*>(model);
    if (wrapper->model) {
        llama_model_free(wrapper->model);
        wrapper->model = nullptr;  // Prevent double-free
    }
    delete wrapper;
}

void* llama_wrapper_context_create(void* model, llama_wrapper_context_params params) {
    if (!model) {
        g_last_error = "Model cannot be null";
        return nullptr;
    }

    try {
        auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);

        // Create context from model
        struct llama_context_params ctx_params;
        std::string error;
        if (!convert_context_params(params, ctx_params, error)) {
            g_last_error = error;
            return nullptr;
        }
        llama_context* ctx = llama_init_from_model(model_wrapper->model, ctx_params);
        if (!ctx) {
            g_last_error = "Failed to create context";
            return nullptr;
        }

        // Create context wrapper
        auto ctx_wrapper = new llama_wrapper_context_t();
        ctx_wrapper->ctx = ctx;
        ctx_wrapper->model = model_wrapper->model;  // Keep reference to parent model
        ctx_wrapper->type_k = ctx_params.type_k;
        ctx_wrapper->type_v = ctx_params.type_v;
        ctx_wrapper->offload_kqv = ctx_params.offload_kqv;
        ctx_wrapper->no_perf = ctx_params.no_perf;

        return ctx_wrapper;
    } catch (const std::exception& e) {
        g_last_error = "Exception creating context: " + std::string(e.what());
        return nullptr;
    }
}

void llama_wrapper_context_free(void* ctx) {
    if (!ctx) return;

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    if (wrapper->ctx) {
        llama_free(wrapper->ctx);
        wrapper->ctx = nullptr;  // Prevent double-free
    }
    delete wrapper;
}

// Get model's native maximum context length from GGUF metadata
int llama_wrapper_get_model_context_length(void* model) {
    if (!model) {
        return 32768;  // Fallback if model is null
    }

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);

    // Query model's native context length from GGUF metadata
    int n_ctx_train = llama_model_n_ctx_train(model_wrapper->model);

    // Return model's training context, or reasonable fallback
    return (n_ctx_train > 0) ? n_ctx_train : 32768;
}

// Get model's embedding dimension
int llama_wrapper_model_n_embd(void* model) {
    if (!model) {
        return -1;  // Error if model is null
    }

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);
    return llama_model_n_embd(model_wrapper->model);
}

// Helper function to find common prefix length between two token vectors
static int findCommonPrefix(const std::vector<int>& a, const std::vector<int>& b) {
    int commonLen = 0;
    size_t minLen = std::min(a.size(), b.size());
    for (size_t i = 0; i < minLen; i++) {
        if (a[i] != b[i]) {
            break;
        }
        commonLen++;
    }
    return commonLen;
}

// Find the earliest stop word in text, or npos if none match.
static size_t find_stop_word_pos(const std::string & text, const llama_wrapper_generate_params & params) {
    size_t best = std::string::npos;
    for (int i = 0; i < params.stop_words_count; i++) {
        const char * stop = params.stop_words[i];
        if (stop == nullptr || stop[0] == '\0') {
            continue;
        }
        size_t pos = text.find(stop);
        if (pos != std::string::npos && (best == std::string::npos || pos < best)) {
            best = pos;
        }
    }
    return best;
}

// Length of the longest suffix that is a proper prefix of a stop word.
static size_t partial_stop_suffix_len(const std::string & text, const llama_wrapper_generate_params & params) {
    size_t keep = 0;
    for (int i = 0; i < params.stop_words_count; i++) {
        const char * stop = params.stop_words[i];
        if (stop == nullptr) {
            continue;
        }
        size_t stop_len = strlen(stop);
        if (stop_len < 2) {
            continue;
        }
        size_t max_len = std::min(stop_len - 1, text.size());
        for (size_t len = max_len; len > keep; --len) {
            if (memcmp(text.data() + text.size() - len, stop, len) == 0) {
                keep = len;
                break;
            }
        }
    }
    return keep;
}

static void fill_sampling_params(
        const llama_wrapper_generate_params & params,
        const llama_model * model,
        common_params_sampling & sampling_params) {
    sampling_params.seed = params.seed;
    sampling_params.temp = params.temperature;
    sampling_params.top_k = params.top_k;
    sampling_params.top_p = params.top_p;
    sampling_params.min_p = params.min_p;
    sampling_params.typ_p = params.typ_p;
    sampling_params.top_n_sigma = params.top_n_sigma;
    sampling_params.min_keep = params.min_keep;

    sampling_params.penalty_last_n = params.penalty_last_n;
    sampling_params.penalty_repeat = params.penalty_repeat;
    sampling_params.penalty_freq = params.penalty_freq;
    sampling_params.penalty_present = params.penalty_present;

    sampling_params.dry_multiplier = params.dry_multiplier;
    sampling_params.dry_base = params.dry_base;
    sampling_params.dry_allowed_length = params.dry_allowed_length;
    sampling_params.dry_penalty_last_n = params.dry_penalty_last_n;
    sampling_params.dry_sequence_breakers.clear();
    for (int i = 0; i < params.dry_sequence_breakers_count; i++) {
        sampling_params.dry_sequence_breakers.push_back(std::string(params.dry_sequence_breakers[i]));
    }

    sampling_params.dynatemp_range = params.dynatemp_range;
    sampling_params.dynatemp_exponent = params.dynatemp_exponent;

    sampling_params.xtc_probability = params.xtc_probability;
    sampling_params.xtc_threshold = params.xtc_threshold;

    sampling_params.mirostat = params.mirostat;
    sampling_params.mirostat_tau = params.mirostat_tau;
    sampling_params.mirostat_eta = params.mirostat_eta;

    sampling_params.n_prev = params.n_prev;
    sampling_params.n_probs = params.n_probs;
    sampling_params.ignore_eos = params.ignore_eos;
    sampling_params.no_perf = params.no_perf;
    sampling_params.backend_sampling = false;

    if (params.ignore_eos && model != nullptr) {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        for (llama_token id = 0; id < n_vocab; ++id) {
            if (llama_vocab_is_eog(vocab, id)) {
                sampling_params.logit_bias.push_back({id, -INFINITY});
            }
        }
    }
}

// Accumulates generated tokens with the same stop/callback semantics for
// regular and speculative generation.
struct wrapper_output_state {
    const llama_wrapper_generate_params & params;
    llama_context * ctx;
    const llama_vocab * vocab;
    std::string result;
    size_t emitted_len = 0;
    int generated_tokens = 0;
    bool stop_word_hit = false;
    bool callback_stopped = false;

    wrapper_output_state(const llama_wrapper_generate_params & params, llama_context * ctx)
        : params(params), ctx(ctx), vocab(llama_model_get_vocab(llama_get_model(ctx))) {}

    bool process_token(llama_token id) {
        if (llama_vocab_is_eog(vocab, id) && !params.ignore_eos) {
            if (params.debug) {
                fprintf(stderr, "INFO: End of generation token encountered\n");
            }
            return false;
        }

        for (int j = 0; j < params.stop_tokens_count; j++) {
            if (params.stop_tokens[j] == id) {
                if (params.debug) {
                    fprintf(stderr, "INFO: Stop token encountered\n");
                }
                return false;
            }
        }

        std::string token_str = common_token_to_piece(ctx, id);
        result += token_str;
        generated_tokens++;

        size_t stop_pos = find_stop_word_pos(result, params);
        if (stop_pos != std::string::npos) {
            if (params.debug) {
                fprintf(stderr, "INFO: Stop word found, ending generation\n");
            }
            result.resize(stop_pos);
            stop_word_hit = true;
            if (params.callback_handle != 0) {
                if (emitted_len > result.size()) {
                    emitted_len = result.size();
                }
                if (result.size() > emitted_len) {
                    std::string chunk = result.substr(emitted_len);
                    emitted_len = result.size();
                    if (!goTokenCallback(params.callback_handle, chunk.c_str())) {
                        callback_stopped = true;
                    }
                }
            }
            return false;
        }

        if (params.callback_handle != 0) {
            size_t keep = partial_stop_suffix_len(result, params);
            size_t emit_end = result.size() - keep;
            if (emit_end > emitted_len) {
                std::string chunk = result.substr(emitted_len, emit_end - emitted_len);
                emitted_len = emit_end;
                if (!goTokenCallback(params.callback_handle, chunk.c_str())) {
                    if (params.debug) {
                        fprintf(stderr, "INFO: Generation stopped by callback\n");
                    }
                    callback_stopped = true;
                    return false;
                }
            }
        }

        return true;
    }

    void flush_tail() {
        if (params.callback_handle != 0 && !stop_word_hit && !callback_stopped && emitted_len < result.size()) {
            std::string tail = result.substr(emitted_len);
            goTokenCallback(params.callback_handle, tail.c_str());
        }
    }
};

char* llama_wrapper_generate_with_tokens(void* ctx, const int* tokens, int n_tokens, int prefix_len, llama_wrapper_generate_params params) {
    if (!ctx || !tokens) {
        g_last_error = "Context and tokens cannot be null";
        return nullptr;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);

    try {
        // Convert C tokens to vector
        std::vector<llama_token> prompt_tokens(tokens, tokens + n_tokens);

        if (prompt_tokens.empty()) {
            g_last_error = "Token array is empty";
            return nullptr;
        }

        // Check context size with safety margin BEFORE manipulating KV cache
        int available_ctx = llama_n_ctx(wrapper->ctx);
        if (available_ctx <= 0) {
            g_last_error = "Invalid context size";
            return nullptr;
        }
        // Check if prompt fits with room for at least a few generated tokens
        int tokens_needed = (int)prompt_tokens.size() + params.max_tokens;
        if (tokens_needed > available_ctx) {
            char err_msg[256];
            snprintf(err_msg, sizeof(err_msg),
                    "Prompt too long for context size: need %d tokens (%d prompt + %d generation) but context is only %d tokens",
                    tokens_needed, (int)prompt_tokens.size(), params.max_tokens > 0 ? params.max_tokens : 128, available_ctx);
            g_last_error = err_msg;
            return nullptr;
        }
        if ((int)prompt_tokens.size() >= available_ctx - 1) {
            g_last_error = "Prompt too long for context size (need at least 1 token for generation)";
            return nullptr;
        }

        // Clear KV cache from divergence point onwards
        // For full cache hits, we'll refresh the last prompt token, so clear from prefix_len - 1
        // For partial matches, clear from prefix_len as usual
        int clear_from = (prefix_len == n_tokens && n_tokens > 0) ? prefix_len - 1 : prefix_len;
        // Only clear if clear_from is valid and within context bounds
        if (clear_from >= 0 && clear_from < available_ctx) {
            llama_memory_seq_rm(llama_get_memory(wrapper->ctx), 0, clear_from, -1);
        }

        // Create sampling parameters - use the struct directly instead of calling a function
        common_params_sampling sampling_params;
        fill_sampling_params(params, wrapper->model, sampling_params);

        // Initialise sampler
        common_sampler* sampler = common_sampler_init(wrapper->model, sampling_params);
        if (!sampler) {
            g_last_error = "Failed to initialise sampler";
            return nullptr;
        }

        // Validate generation parameters
        // Reject negative max_tokens (0 is allowed and means "use default")
        if (params.max_tokens < 0) {
            common_sampler_free(sampler);
            g_last_error = "Invalid max_tokens value (must be >= 0)";
            return nullptr;
        }
        int n_predict = params.max_tokens > 0 ? params.max_tokens : 128;

        // After clearing cache from prefix_len onwards, cache ends at prefix_len - 1
        // Next position to use is prefix_len
        int n_past = prefix_len;

        // Process prompt tokens from prefix_len onwards using explicit positions
        if (prefix_len < n_tokens) {
            int tokens_to_process = n_tokens - prefix_len;
            int n_batch = llama_n_batch(wrapper->ctx);

            // Process tokens in chunks that respect n_batch limit
            for (int chunk_start = 0; chunk_start < tokens_to_process; chunk_start += n_batch) {
                int chunk_size = std::min(n_batch, tokens_to_process - chunk_start);
                llama_batch batch = llama_batch_init(chunk_size, 0, 1);
                mt_batch_clear(batch);

                // Add tokens for this chunk with explicit positions
                for (int i = 0; i < chunk_size; i++) {
                    int token_idx = prefix_len + chunk_start + i;
                    int position = prefix_len + chunk_start + i;
                    // Only the very last token of the entire prompt needs logits
                    bool needs_logits = (chunk_start + i == tokens_to_process - 1);
                    mt_batch_add(batch, prompt_tokens[token_idx], position, { 0 }, needs_logits);
                }

                if (llama_decode(wrapper->ctx, batch) != 0) {
                    if (params.debug) {
                        fprintf(stderr, "WARNING: prompt decode failed for chunk starting at %d\n", chunk_start);
                    }
                    llama_batch_free(batch);
                    common_sampler_free(sampler);
                    g_last_error = "Failed to decode prompt";
                    return nullptr;
                }

                llama_batch_free(batch);
            }

            n_past = n_tokens;  // Position now at end of prompt
        } else if (prefix_len == n_tokens && n_tokens > 0) {
            // Full cache hit - refresh last token's logits to ensure determinism
            // This is critical: without this, we sample from stale logits from the previous generation
            // The last prompt token is at position n_tokens - 1 (0-indexed positions)
            llama_batch batch = llama_batch_init(512, 0, 1);
            mt_batch_clear(batch);
            mt_batch_add(batch, prompt_tokens[n_tokens - 1], n_tokens - 1, { 0 }, true);

            if (llama_decode(wrapper->ctx, batch) != 0) {
                if (params.debug) {
                    fprintf(stderr, "WARNING: logit refresh failed\n");
                }
                llama_batch_free(batch);
                common_sampler_free(sampler);
                g_last_error = "Failed to refresh logits for cached prompt";
                return nullptr;
            }

            llama_batch_free(batch);
            n_past = n_tokens;  // Set position to end of prompt for generation
        }
        // If n_tokens == 0, nothing to decode

        // Generation loop
        wrapper_output_state output(params, wrapper->ctx);

        if (params.debug) {
            fprintf(stderr, "DEBUG: Starting generation loop, n_predict=%d, n_past=%d\n", n_predict, n_past);
        }

        // Main generation loop - decode first, then sample
        for (int n_gen = 0; n_gen < n_predict; n_gen++) {
            if (params.debug && n_gen == 0) {
                fprintf(stderr, "DEBUG: First iteration, about to sample\n");
            }

            // Sample the next token (using logits from previous decode or prompt)
            llama_token new_token_id = common_sampler_sample(sampler, wrapper->ctx, -1);

            if (params.debug && n_gen == 0) {
                fprintf(stderr, "DEBUG: Sampled token: %d\n", new_token_id);
            }

            if (!output.process_token(new_token_id)) {
                break;
            }

            if (params.debug && n_gen == 0) {
                fprintf(stderr, "DEBUG: About to convert token to text\n");
            }

            // Decode the sampled token to get logits for next iteration
            llama_batch gen_batch = llama_batch_init(512, 0, 1);
            mt_batch_clear(gen_batch);
            mt_batch_add(gen_batch, new_token_id, n_past, { 0 }, true);
            n_past++;

            if (llama_decode(wrapper->ctx, gen_batch) != 0) {
                if (params.debug) {
                    fprintf(stderr, "WARNING: decode failed, stopping generation\n");
                }
                llama_batch_free(gen_batch);
                break;
            }

            llama_batch_free(gen_batch);
        }

        output.flush_tail();
        common_sampler_free(sampler);

        wrapper->spec_prompt_tokens = n_tokens;
        wrapper->spec_generated_tokens = output.generated_tokens;
        wrapper->spec_drafted_tokens = 0;
        wrapper->spec_accepted_tokens = 0;
        wrapper->spec_draft_rounds = 0;

        // Return allocated string (caller must free)
        char* c_result = (char*)malloc(output.result.length() + 1);
        if (c_result) {
            memcpy(c_result, output.result.c_str(), output.result.length());
            c_result[output.result.length()] = '\0';
        } else {
            g_last_error = "Failed to allocate memory for result";
        }
        return c_result;

    } catch (const std::exception& e) {
        g_last_error = "Exception during generation: " + std::string(e.what());
        return nullptr;
    }
}

// Simple wrapper that tokenises the prompt and handles prefix caching automatically
char* llama_wrapper_generate(void* ctx, llama_wrapper_generate_params params) {
    if (!ctx) {
        g_last_error = "Context cannot be null";
        return nullptr;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);

    try {
        // Tokenise the prompt
        std::vector<llama_token> prompt_tokens = common_tokenize(wrapper->ctx, params.prompt, true, true);

        if (prompt_tokens.empty()) {
            g_last_error = "Failed to tokenize prompt";
            return nullptr;
        }

        // Convert to int vector for comparison
        std::vector<int> tokens_int(prompt_tokens.begin(), prompt_tokens.end());

        // Find common prefix with cached tokens (only if prefix caching enabled)
        int prefix_len = params.enable_prefix_caching
            ? findCommonPrefix(wrapper->cached_tokens, tokens_int)
            : 0;

        // Call token-based generation with prefix caching
        char* result = llama_wrapper_generate_with_tokens(ctx, tokens_int.data(), tokens_int.size(), prefix_len, params);

        // Update cache only after a successful call so that a failed prompt decode
        // cannot leave a stale prefix for the next generation.
        if (result != nullptr) {
            if (params.enable_prefix_caching) {
                wrapper->cached_tokens = tokens_int;
            } else {
                wrapper->cached_tokens.clear();
            }
        } else {
            wrapper->cached_tokens.clear();
        }
        return result;

    } catch (const std::exception& e) {
        g_last_error = "Exception during generation: " + std::string(e.what());
        return nullptr;
    }
}

char* llama_wrapper_generate_draft_with_tokens(void* ctx_target, void* ctx_draft, const int* tokens, int n_tokens, int target_prefix_len, int draft_prefix_len, llama_wrapper_generate_params params) {
    if (!ctx_target) {
        g_last_error = "Target context cannot be null";
        return nullptr;
    }
    if (!ctx_draft && !params.speculative_ngram) {
        g_last_error = "Target and draft contexts cannot be null";
        return nullptr;
    }
    if (ctx_draft && params.speculative_ngram) {
        g_last_error = "speculative ngram mode cannot be combined with a draft context";
        return nullptr;
    }
    if (!tokens || n_tokens <= 0) {
        g_last_error = "Token array is empty";
        return nullptr;
    }

    auto wrapper_tgt = static_cast<llama_wrapper_context_t*>(ctx_target);
    auto wrapper_dft = static_cast<llama_wrapper_context_t*>(ctx_draft);
    const bool has_draft = wrapper_dft != nullptr;

    auto fail = [&](const std::string & message) -> char* {
        // KV state is not guaranteed to match the old cached prefix after a failure.
        wrapper_tgt->cached_tokens.clear();
        if (wrapper_dft) {
            wrapper_dft->cached_tokens.clear();
        }
        g_last_error = message;
        return nullptr;
    };

    if (has_draft && (wrapper_tgt == wrapper_dft || wrapper_tgt->ctx == wrapper_dft->ctx)) {
        return fail("Target and draft contexts must be distinct");
    }
    if (params.max_tokens < 0) {
        return fail("Invalid max_tokens value (must be >= 0)");
    }
    if (params.n_draft <= 0 || params.n_draft > 16) {
        return fail("invalid draft tokens: " + std::to_string(params.n_draft) + " (must be between 1 and 16)");
    }

    try {
        if (!params.enable_prefix_caching) {
            target_prefix_len = 0;
            draft_prefix_len = 0;
        }
        target_prefix_len = std::max(0, std::min(target_prefix_len, n_tokens));
        draft_prefix_len = std::max(0, std::min(draft_prefix_len, n_tokens));

        const int n_predict = params.max_tokens > 0 ? params.max_tokens : 128;
        const int n_ctx_tgt = llama_n_ctx(wrapper_tgt->ctx);
        const int n_batch_tgt = std::max(1, (int) llama_n_batch(wrapper_tgt->ctx));
        const int n_ctx_dft = has_draft ? llama_n_ctx(wrapper_dft->ctx) : n_ctx_tgt;
        const int n_batch_dft = has_draft ? std::max(1, (int) llama_n_batch(wrapper_dft->ctx)) : n_batch_tgt;

        if (n_ctx_tgt <= 0) {
            return fail("Invalid context size");
        }
        if (has_draft && n_ctx_dft <= 0) {
            return fail("Invalid draft context size");
        }

        const int tokens_needed = n_tokens + n_predict;
        if (tokens_needed > n_ctx_tgt) {
            char err_msg[256];
            snprintf(err_msg, sizeof(err_msg),
                    "Prompt too long for context size: need %d tokens (%d prompt + %d generation) but context is only %d tokens",
                    tokens_needed, n_tokens, n_predict, n_ctx_tgt);
            return fail(err_msg);
        }
        if (n_tokens >= n_ctx_tgt - 1) {
            return fail("Prompt too long for context size (need at least 1 token for generation)");
        }
        if (has_draft && tokens_needed > n_ctx_dft) {
            char err_msg[256];
            snprintf(err_msg, sizeof(err_msg),
                    "Draft context too small: need %d tokens (%d prompt + %d generation) but draft context is only %d tokens",
                    tokens_needed, n_tokens, n_predict, n_ctx_dft);
            return fail(err_msg);
        }

        common_params_speculative spec_params;
        uint32_t n_seq = 1;
        if (has_draft) {
            if (!common_speculative_are_compatible(wrapper_tgt->model, wrapper_dft->model)) {
                return fail("Failed to initialize speculative sampling: target and draft models have incompatible vocabularies");
            }
            spec_params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
            spec_params.draft.ctx_tgt = wrapper_tgt->ctx;
            spec_params.draft.ctx_dft = wrapper_dft->ctx;
            spec_params.draft.n_max = params.n_draft;
            spec_params.draft.n_min = 0;
            spec_params.draft.probabilistic = false;
            n_seq = std::max<uint32_t>(1, llama_n_seq_max(wrapper_dft->ctx));
        } else {
            spec_params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
            spec_params.ngram_simple.size_n = 12;
            spec_params.ngram_simple.size_m = std::max<uint16_t>(12, (uint16_t) params.n_draft);
            spec_params.ngram_simple.min_hits = 1;
            n_seq = std::max<uint32_t>(1, llama_n_seq_max(wrapper_tgt->ctx));
        }

        common_speculative_ptr spec;
        try {
            spec.reset(common_speculative_init(spec_params, n_seq));
        } catch (const std::exception & e) {
            return fail("Failed to initialize speculative sampling: " + std::string(e.what()));
        }
        if (!spec) {
            return fail("Failed to initialize speculative sampling");
        }

        common_params_sampling sampling_params;
        fill_sampling_params(params, wrapper_tgt->model, sampling_params);
        common_sampler_ptr sampler(common_sampler_init(wrapper_tgt->model, sampling_params));
        if (!sampler) {
            return fail("Failed to initialise sampler");
        }

        const std::vector<llama_token> prompt_tokens(tokens, tokens + n_tokens);
        const int n_prompt_keep = n_tokens - 1;
        const int t_reuse = std::min(target_prefix_len, n_prompt_keep);
        const int d_reuse = std::min(draft_prefix_len, n_prompt_keep);

        llama_memory_t mem_tgt = llama_get_memory(wrapper_tgt->ctx);
        llama_memory_t mem_dft = has_draft ? llama_get_memory(wrapper_dft->ctx) : nullptr;

        if (!llama_memory_seq_rm(mem_tgt, 0, t_reuse, -1)) {
            return fail("Failed to clear target KV cache for speculative decoding");
        }
        if (has_draft && !llama_memory_seq_rm(mem_dft, 0, d_reuse, -1)) {
            return fail("Failed to clear draft KV cache for speculative decoding");
        }

        common_batch batch_tgt(wrapper_tgt->ctx);
        std::unique_ptr<common_batch> batch_dft;
        if (has_draft) {
            batch_dft = std::make_unique<common_batch>(wrapper_dft->ctx);
        }

        // Prefill the target context up to (but not including) the last prompt token.
        for (int start = t_reuse; start < n_prompt_keep; ) {
            const int chunk = std::min(n_batch_tgt, n_prompt_keep - start);
            batch_tgt.clear();
            for (int i = 0; i < chunk; ++i) {
                batch_tgt.add(prompt_tokens[start + i], start + i, 0, false);
            }
            if (llama_process(wrapper_tgt->ctx, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
                return fail("Failed to decode prompt");
            }
            start += chunk;
        }

        // Bring the draft context KV cache to the same prompt prefix.
        if (has_draft) {
            for (int start = d_reuse; start < n_prompt_keep; ) {
                const int chunk = std::min(n_batch_dft, n_prompt_keep - start);
                batch_dft->clear();
                for (int i = 0; i < chunk; ++i) {
                    batch_dft->add(prompt_tokens[start + i], start + i, 0, false);
                }
                if (!common_speculative_process(spec.get(), *batch_dft)) {
                    return fail("Failed to process prompt for draft model");
                }
                start += chunk;
            }
        }

        llama_tokens prompt_tgt(prompt_tokens.begin(), prompt_tokens.end() - 1);
        prompt_tgt.reserve(n_ctx_tgt);
        common_speculative_begin(spec.get(), 0, prompt_tgt);

        wrapper_tgt->spec_prompt_tokens = n_tokens;
        wrapper_tgt->spec_generated_tokens = 0;
        wrapper_tgt->spec_drafted_tokens = 0;
        wrapper_tgt->spec_accepted_tokens = 0;
        wrapper_tgt->spec_draft_rounds = 0;

        wrapper_output_state output(params, wrapper_tgt->ctx);

        int n_past = n_prompt_keep;
        llama_token id_last = prompt_tokens.back();
        std::vector<llama_token> draft;
        common_batch batch_verify(wrapper_tgt->ctx);

        int n_generated = 0;
        int n_drafted = 0;
        int n_accepted = 0;
        int n_rounds = 0;

        while (true) {
            const int remaining = n_predict - n_generated;
            if (remaining <= 0) {
                break;
            }

            int n_draft_max = params.n_draft;
            n_draft_max = std::min(n_draft_max, remaining - 1);
            n_draft_max = std::min(n_draft_max, n_batch_tgt - 1);
            n_draft_max = std::min(n_draft_max, n_batch_dft - 1);
            n_draft_max = std::min(n_draft_max, n_ctx_tgt - n_past - 1);
            n_draft_max = std::min(n_draft_max, n_ctx_dft - n_past - 1);
            if (n_draft_max < 1) {
                n_draft_max = 0;
            }

            draft.clear();
            if (n_draft_max > 0) {
                auto & dp = common_speculative_get_draft_params(spec.get(), 0);
                dp = common_speculative_draft_params{};
                dp.drafting = true;
                dp.n_max = n_draft_max;
                dp.pos0 = n_past;
                dp.id_last = id_last;
                dp.prompt = &prompt_tgt;
                dp.result = &draft;
                common_speculative_draft(spec.get());
                if ((int) draft.size() > n_draft_max) {
                    draft.resize(n_draft_max);
                }
            }

            // Drop tokens produced by drafting from the draft KV cache; the verify
            // batch writes id_last and all draft tokens back at the same positions.
            if (has_draft && !llama_memory_seq_rm(mem_dft, 0, n_past, -1)) {
                return fail("Failed to reset draft KV cache before verification");
            }

            batch_verify.clear();
            batch_verify.add(id_last, n_past, 0, true);
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_verify.add(draft[i], n_past + 1 + (llama_pos) i, 0, true);
            }

            if (llama_process(wrapper_tgt->ctx, LLAMA_PROCESS_TYPE_DECODE, batch_verify.get()) != 0) {
                return fail("Failed to decode target batch during speculative generation");
            }
            if (!common_speculative_process(spec.get(), batch_verify)) {
                return fail("Failed to process speculative batch");
            }

            std::vector<llama_token> ids = common_sampler_sample_and_accept_n(sampler.get(), wrapper_tgt->ctx, draft);
            if (ids.empty()) {
                return fail("Failed to sample target token during speculative generation");
            }

            const size_t n_draft = draft.size();
            const size_t n_accept = ids.size() - 1;
            if (n_draft > 0) {
                n_rounds++;
                n_drafted += (int) n_draft;
            }
            n_accepted += (int) n_accept;
            common_speculative_accept(spec.get(), 0, (uint16_t) n_accept);

            const int new_n_past = n_past + (int) ids.size();
            if (!llama_memory_seq_rm(mem_tgt, 0, new_n_past, -1)) {
                return fail("Failed to roll back target KV cache after speculative batch");
            }
            if (has_draft && !llama_memory_seq_rm(mem_dft, 0, new_n_past, -1)) {
                return fail("Failed to roll back draft KV cache after speculative batch");
            }

            prompt_tgt.push_back(id_last);
            for (size_t i = 0; i < n_accept; ++i) {
                prompt_tgt.push_back(ids[i]);
            }
            id_last = ids.back();
            n_past = new_n_past;

            bool stopped = false;
            for (size_t i = 0; i < ids.size(); ++i) {
                if (n_generated >= n_predict) {
                    stopped = true;
                    break;
                }
                n_generated++;
                if (!output.process_token(ids[i])) {
                    stopped = true;
                    break;
                }
            }
            if (stopped) {
                break;
            }
        }

        output.flush_tail();

        char* c_result = (char*)malloc(output.result.length() + 1);
        if (!c_result) {
            return fail("Failed to allocate memory for result");
        }
        memcpy(c_result, output.result.c_str(), output.result.length());
        c_result[output.result.length()] = '\0';

        wrapper_tgt->spec_generated_tokens = output.generated_tokens;
        wrapper_tgt->spec_drafted_tokens = n_drafted;
        wrapper_tgt->spec_accepted_tokens = n_accepted;
        wrapper_tgt->spec_draft_rounds = n_rounds;

        if (params.enable_prefix_caching) {
            wrapper_tgt->cached_tokens.assign(tokens, tokens + n_tokens);
            if (wrapper_dft) {
                wrapper_dft->cached_tokens.assign(tokens, tokens + n_tokens);
            }
        } else {
            wrapper_tgt->cached_tokens.clear();
            if (wrapper_dft) {
                wrapper_dft->cached_tokens.clear();
            }
        }

        return c_result;

    } catch (const std::exception& e) {
        return fail("Exception during speculative generation: " + std::string(e.what()));
    }
}

// Simple wrapper that tokenises the prompt and handles prefix caching automatically for both models
char* llama_wrapper_generate_draft(void* ctx_target, void* ctx_draft, llama_wrapper_generate_params params) {
    if (!ctx_target) {
        g_last_error = "Target context cannot be null";
        return nullptr;
    }
    if (!ctx_draft && !params.speculative_ngram) {
        g_last_error = "Target and draft contexts cannot be null";
        return nullptr;
    }
    if (ctx_draft && params.speculative_ngram) {
        g_last_error = "speculative ngram mode cannot be combined with a draft context";
        return nullptr;
    }
    if (!params.prompt) {
        g_last_error = "Prompt cannot be null";
        return nullptr;
    }

    auto wrapper_tgt = static_cast<llama_wrapper_context_t*>(ctx_target);
    auto wrapper_dft = static_cast<llama_wrapper_context_t*>(ctx_draft);

    try {
        // Tokenise the prompt once on the target vocabulary.
        std::vector<llama_token> prompt_tokens = common_tokenize(wrapper_tgt->ctx, params.prompt, true, true);

        if (prompt_tokens.empty()) {
            g_last_error = "Failed to tokenize prompt";
            return nullptr;
        }

        // Convert to int vector for comparison
        std::vector<int> tokens_int(prompt_tokens.begin(), prompt_tokens.end());

        // Find common prefix for both contexts (only if prefix caching enabled)
        int target_prefix_len = params.enable_prefix_caching
            ? findCommonPrefix(wrapper_tgt->cached_tokens, tokens_int)
            : 0;
        int draft_prefix_len = 0;
        if (wrapper_dft != nullptr) {
            draft_prefix_len = params.enable_prefix_caching
                ? findCommonPrefix(wrapper_dft->cached_tokens, tokens_int)
                : 0;
        }

        // Call token-based speculative generation with prefix caching
        return llama_wrapper_generate_draft_with_tokens(ctx_target, ctx_draft, tokens_int.data(), tokens_int.size(), target_prefix_len, draft_prefix_len, params);

    } catch (const std::exception& e) {
        g_last_error = "Exception during speculative generation: " + std::string(e.what());
        return nullptr;
    }
}

int llama_wrapper_tokenize(void* ctx, const char* text, int* tokens, int max_tokens) {
    if (!ctx || !text || !tokens) {
        g_last_error = "Invalid parameters for tokenization";
        return -1;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);

    try {
        std::vector<llama_token> token_vec = common_tokenize(wrapper->ctx, text, true, true);

        int count = std::min((int)token_vec.size(), max_tokens);
        for (int i = 0; i < count; i++) {
            tokens[i] = token_vec[i];
        }

        return count;
    } catch (const std::exception& e) {
        g_last_error = "Exception during tokenization: " + std::string(e.what());
        return -1;
    }
}

// Tokenise with dynamic allocation (C manages memory)
// Caller must free the returned tokens array with llama_wrapper_free_tokens
void llama_wrapper_tokenize_alloc(void* ctx, const char* text, int** tokens, int* count) {
    // Initialise outputs to safe defaults
    if (tokens) *tokens = nullptr;
    if (count) *count = -1;

    if (!ctx || !text || !tokens || !count) {
        g_last_error = "Invalid parameters for tokenization";
        return;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);

    try {
        // Tokenise text (no truncation)
        std::vector<llama_token> token_vec = common_tokenize(wrapper->ctx, text, true, true);

        // Allocate exact size needed
        int n_tokens = token_vec.size();
        int* allocated_tokens = (int*)malloc(n_tokens * sizeof(int));
        if (!allocated_tokens) {
            g_last_error = "Failed to allocate memory for tokens";
            return;
        }

        // Copy tokens from vector to allocated array
        for (int i = 0; i < n_tokens; i++) {
            allocated_tokens[i] = token_vec[i];
        }

        // Return pointer and count
        *tokens = allocated_tokens;
        *count = n_tokens;

    } catch (const std::exception& e) {
        g_last_error = "Exception during tokenization: " + std::string(e.what());
        if (tokens && *tokens) {
            free(*tokens);
            *tokens = nullptr;
        }
        if (count) *count = -1;
    }
}

// Free tokens allocated by llama_wrapper_tokenize_alloc
void llama_wrapper_free_tokens(int* tokens) {
    if (tokens) {
        free(tokens);
    }
}

int llama_wrapper_embeddings(void* ctx, const char* text, float* embeddings, int max_embeddings) {
    if (!ctx || !text || !embeddings) {
        g_last_error = "Invalid parameters for embeddings";
        return -1;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);

    try {
        // Clear KV cache to ensure clean state
        llama_memory_seq_rm(llama_get_memory(wrapper->ctx), 0, -1, -1);

        // Tokenize text
        std::vector<llama_token> tokens = common_tokenize(wrapper->ctx, text, true, true);

        if (tokens.empty()) {
            g_last_error = "Failed to tokenize text for embeddings";
            return -1;
        }

        // Evaluate tokens in chunks that respect n_batch limit
        int n_batch = llama_n_batch(wrapper->ctx);
        int n_tokens = tokens.size();

        for (int i = 0; i < n_tokens; i += n_batch) {
            int chunk_size = std::min(n_batch, n_tokens - i);
            llama_batch batch = llama_batch_init(chunk_size, 0, 1);
            mt_batch_clear(batch);

            // Add tokens for this chunk
            for (int j = 0; j < chunk_size; j++) {
                // All tokens need logits for embeddings
                mt_batch_add(batch, tokens[i + j], i + j, { 0 }, true);
            }

            if (llama_decode(wrapper->ctx, batch) != 0) {
                llama_batch_free(batch);
                g_last_error = "Failed to decode tokens for embeddings";
                return -1;
            }

            llama_batch_free(batch);
        }

        // Get embeddings from sequence 0 (works for both single and multi-sequence contexts)
        const float* embd = llama_get_embeddings_seq(wrapper->ctx, 0);
        if (!embd) {
            g_last_error = "Failed to get embeddings from context";
            return -1;
        }

        // Copy embeddings
        int n_embd = llama_model_n_embd(wrapper->model);
        int count = std::min(n_embd, max_embeddings);

        memcpy(embeddings, embd, count * sizeof(float));

        return count;
    } catch (const std::exception& e) {
        g_last_error = "Exception during embedding generation: " + std::string(e.what());
        return -1;
    }
}

int llama_wrapper_embeddings_batch(void* ctx, const char** texts, int n_texts, float* embeddings, int n_embd) {
    if (!ctx || !texts || !embeddings || n_texts <= 0 || n_embd <= 0) {
        g_last_error = "Invalid parameters for batch embeddings";
        return -1;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);

    try {
        // Clear KV cache to ensure clean state
        llama_memory_clear(llama_get_memory(wrapper->ctx), true);

        // Tokenize all texts
        std::vector<std::vector<llama_token>> all_tokens;
        all_tokens.reserve(n_texts);

        for (int i = 0; i < n_texts; i++) {
            if (!texts[i]) {
                g_last_error = "Null text in batch at index " + std::to_string(i);
                return -1;
            }
            std::vector<llama_token> tokens = common_tokenize(wrapper->ctx, texts[i], true, true);
            if (tokens.empty()) {
                g_last_error = "Failed to tokenize text at index " + std::to_string(i);
                return -1;
            }
            all_tokens.push_back(std::move(tokens));
        }

        // Get batch size and max sequences
        int n_batch = llama_n_batch(wrapper->ctx);
        int n_seq_max = llama_n_seq_max(wrapper->ctx);

        // Initialize batch
        llama_batch batch = llama_batch_init(n_batch, 0, n_seq_max);

        int embeddings_stored = 0;  // Track how many embeddings we've extracted

        // Process texts in batches
        int s = 0;  // Current sequence ID in batch
        for (int k = 0; k < n_texts; k++) {
            const auto& tokens = all_tokens[k];
            int n_tokens = tokens.size();

            // Check if adding this text would exceed batch size or sequence limit
            if (batch.n_tokens + n_tokens > n_batch || s >= n_seq_max) {
                // Decode current batch
                if (llama_decode(wrapper->ctx, batch) != 0) {
                    llama_batch_free(batch);
                    g_last_error = "Failed to decode batch";
                    return -1;
                }

                // Extract embeddings for all sequences in this batch
                for (int seq = 0; seq < s; seq++) {
                    const float* embd = llama_get_embeddings_seq(wrapper->ctx, seq);
                    if (!embd) {
                        llama_batch_free(batch);
                        g_last_error = "Failed to get embeddings for sequence " + std::to_string(seq);
                        return -1;
                    }
                    // Copy embedding to output buffer
                    memcpy(embeddings + embeddings_stored * n_embd, embd, n_embd * sizeof(float));
                    embeddings_stored++;
                }

                // Clear KV cache for processed sequences before resetting
                for (int seq = 0; seq < s; seq++) {
                    llama_memory_seq_rm(llama_get_memory(wrapper->ctx), seq, -1, -1);
                }

                // Reset for next batch
                s = 0;
                mt_batch_clear(batch);
            }

            // Add tokens for this text with unique seq_id
            for (int j = 0; j < n_tokens; j++) {
                // Position is relative to this sequence (starts at 0)
                // All tokens need logits for embeddings
                mt_batch_add(batch, tokens[j], j, { s }, true);
            }

            s++;  // Move to next sequence ID
        }

        // Process final batch if there are remaining sequences
        if (s > 0) {
            if (llama_decode(wrapper->ctx, batch) != 0) {
                llama_batch_free(batch);
                g_last_error = "Failed to decode final batch";
                return -1;
            }

            // Extract embeddings for remaining sequences
            for (int seq = 0; seq < s; seq++) {
                const float* embd = llama_get_embeddings_seq(wrapper->ctx, seq);
                if (!embd) {
                    llama_batch_free(batch);
                    g_last_error = "Failed to get embeddings for final sequence " + std::to_string(seq);
                    return -1;
                }
                memcpy(embeddings + embeddings_stored * n_embd, embd, n_embd * sizeof(float));
                embeddings_stored++;
            }
        }

        llama_batch_free(batch);

        // Verify we got all embeddings
        if (embeddings_stored != n_texts) {
            g_last_error = "Embedding count mismatch: expected " + std::to_string(n_texts) +
                          ", got " + std::to_string(embeddings_stored);
            return -1;
        }

        return embeddings_stored;

    } catch (const std::exception& e) {
        g_last_error = "Exception during batch embedding generation: " + std::string(e.what());
        return -1;
    }
}

int llama_wrapper_get_cached_token_count(void* ctx) {
    if (!ctx) {
        g_last_error = "Context cannot be null";
        return -1;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    return static_cast<int>(wrapper->cached_tokens.size());
}

void llama_wrapper_clear_cached_tokens(void* ctx) {
    if (!ctx) {
        return;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    wrapper->cached_tokens.clear();
}

void llama_wrapper_get_last_spec_stats(void* ctx, llama_wrapper_spec_stats* stats) {
    if (!stats) {
        return;
    }
    memset(stats, 0, sizeof(*stats));
    if (!ctx) {
        return;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    stats->prompt_tokens = wrapper->spec_prompt_tokens;
    stats->generated_tokens = wrapper->spec_generated_tokens;
    stats->drafted_tokens = wrapper->spec_drafted_tokens;
    stats->accepted_tokens = wrapper->spec_accepted_tokens;
    stats->draft_rounds = wrapper->spec_draft_rounds;
}

// Get the chat template from model metadata
// Returns nullptr if no template is available
const char* llama_wrapper_get_chat_template(void* model) {
    if (!model) {
        return nullptr;
    }

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);

    // Get default chat template (name = nullptr)
    const char* tmpl = llama_model_chat_template(model_wrapper->model, nullptr);

    return tmpl;  // May be nullptr if model has no template
}

// Apply chat template to messages
// Returns allocated string with formatted prompt (caller must free with llama_wrapper_free_result)
// Returns nullptr on error
char* llama_wrapper_apply_chat_template(const char* tmpl, const char** roles, const char** contents, int n_messages, bool add_assistant) {
    if (!tmpl || !roles || !contents || n_messages < 0) {
        g_last_error = "Invalid parameters for chat template application";
        return nullptr;
    }

    try {
        // Build array of llama_chat_message structs
        std::vector<llama_chat_message> messages;
        messages.reserve(n_messages);

        for (int i = 0; i < n_messages; i++) {
            if (!roles[i] || !contents[i]) {
                g_last_error = "Role or content cannot be null";
                return nullptr;
            }
            messages.push_back({roles[i], contents[i]});
        }

        // Start with a reasonable buffer size (8KB)
        std::vector<char> buffer(8192);

        // Try to apply template
        int32_t result_len = llama_chat_apply_template(
            tmpl,
            messages.data(),
            n_messages,
            add_assistant,
            buffer.data(),
            buffer.size()
        );

        // If buffer was too small, resize and retry
        if (result_len > (int32_t)buffer.size()) {
            buffer.resize(result_len);
            result_len = llama_chat_apply_template(
                tmpl,
                messages.data(),
                n_messages,
                add_assistant,
                buffer.data(),
                buffer.size()
            );
        }

        // Check for errors
        if (result_len < 0) {
            g_last_error = "Failed to apply chat template (template detection or application error)";
            return nullptr;
        }

        // Allocate result and copy
        char* c_result = (char*)malloc(result_len + 1);
        if (c_result) {
            memcpy(c_result, buffer.data(), result_len);
            c_result[result_len] = '\0';
        } else {
            g_last_error = "Failed to allocate memory for chat template result";
            return nullptr;
        }

        return c_result;
    } catch (const std::exception& e) {
        g_last_error = "Exception during chat template application: " + std::string(e.what());
        return nullptr;
    }
}

// Parse model output to extract reasoning/thinking content
// Returns NULL on error. Free result with llama_wrapper_free_parsed_message()
llama_wrapper_parsed_message* llama_wrapper_parse_reasoning(
    const char* text,
    bool is_partial,
    llama_wrapper_reasoning_format format,
    int chat_format
) {
    if (!text) {
        g_last_error = "Text cannot be null for reasoning parsing";
        return nullptr;
    }

    try {
        // Configure syntax for parsing. In b13306 the parser arena is carried
        // by common_chat_parser_params (from common_chat_templates_apply); an
        // empty arena falls back to the content-only parser, which is enough
        // for the legacy reasoning-parse entry point.
        (void)format;
        common_chat_parser_params syntax;
        syntax.format = static_cast<common_chat_format>(chat_format);

        // Parse the text
        common_chat_msg msg = common_chat_parse(common_chat_input(std::string(text)), is_partial, syntax);

        // Allocate result struct
        auto* result = new llama_wrapper_parsed_message;
        result->content = strdup(msg.content.c_str());
        result->reasoning_content = msg.reasoning_content.empty()
            ? nullptr
            : strdup(msg.reasoning_content.c_str());

        return result;
    } catch (const std::exception& e) {
        g_last_error = "Exception during reasoning parsing: " + std::string(e.what());
        return nullptr;
    }
}

void llama_wrapper_free_parsed_message(llama_wrapper_parsed_message* msg) {
    if (!msg) return;

    if (msg->content) {
        free(const_cast<char*>(msg->content));
    }
    if (msg->reasoning_content) {
        free(const_cast<char*>(msg->reasoning_content));
    }
    delete msg;
}

void* llama_wrapper_chat_templates_init(void* model, const char* template_override) {
    if (!model) return nullptr;

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);
    std::string tmpl_override = template_override ? template_override : "";

    auto templates = common_chat_templates_init(model_wrapper->model, tmpl_override);
    return templates.release();  // Transfer ownership
}

void llama_wrapper_chat_templates_free(void* templates) {
    if (!templates) return;
    common_chat_templates_free(static_cast<common_chat_templates*>(templates));
}

int llama_wrapper_chat_templates_get_format(void* templates) {
    if (!templates) return 0;  // COMMON_CHAT_FORMAT_CONTENT_ONLY = 0

    auto tmpl = static_cast<common_chat_templates*>(templates);

    try {
        // Apply with minimal dummy messages just to trigger format detection
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;

        // Create a minimal dummy message to satisfy template application
        common_chat_msg dummy_msg;
        dummy_msg.role = "user";
        dummy_msg.content = "test";  // Non-empty to avoid potential issues
        inputs.messages.push_back(dummy_msg);

        auto params = common_chat_templates_apply(tmpl, inputs);
        return static_cast<int>(params.format);
    } catch (const std::exception& e) {
        // If template application fails, return CONTENT_ONLY as fallback
        g_last_error = "Format detection failed: " + std::string(e.what());
        return 0;  // COMMON_CHAT_FORMAT_CONTENT_ONLY
    }
}

// Get model metadata string value by key
const char* llama_wrapper_model_meta_string(void* model, const char* key) {
    if (!model || !key) return nullptr;

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);

    // Use llama.cpp's metadata API with buffer
    static char buffer[2048];  // Static buffer for metadata strings
    int32_t result = llama_model_meta_val_str(model_wrapper->model, key, buffer, sizeof(buffer));

    if (result < 0) {
        return nullptr;  // Key doesn't exist
    }

    return buffer;
}

// Get count of metadata key-value pairs
int llama_wrapper_model_meta_count(void* model) {
    if (!model) return 0;

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);
    return llama_model_meta_count(model_wrapper->model);
}

// Get number of CUDA devices
int llama_wrapper_get_gpu_count() {
#ifdef GGML_USE_CUDA
    return ggml_backend_cuda_get_device_count();
#else
    return 0;
#endif
}

// Get GPU device information
bool llama_wrapper_get_gpu_info(int device_id, llama_wrapper_gpu_info* info) {
    if (!info) return false;

#ifdef GGML_USE_CUDA
    int count = ggml_backend_cuda_get_device_count();
    if (device_id < 0 || device_id >= count) return false;

    // Get device description
    ggml_backend_cuda_get_device_description(device_id, info->device_name, sizeof(info->device_name));
    info->device_id = device_id;

    // Get memory info
    size_t free_mem, total_mem;
    ggml_backend_cuda_get_device_memory(device_id, &free_mem, &total_mem);
    info->free_memory_mb = free_mem / (1024 * 1024);
    info->total_memory_mb = total_mem / (1024 * 1024);

    return true;
#else
    return false;
#endif
}

// Get runtime information about model and context
void llama_wrapper_get_runtime_info(void* model, void* ctx, llama_wrapper_runtime_info* info) {
    if (!info) return;
    memset(info, 0, sizeof(*info));
    if (!model) return;

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);

    info->total_layers = llama_model_n_layer(model_wrapper->model);
    info->gpu_layers = std::max(0, std::min(model_wrapper->n_gpu_layers, info->total_layers));
    snprintf(info->load_mode, sizeof(info->load_mode), "%s", llama_load_mode_name(model_wrapper->load_mode));

    if (ctx) {
        auto ctx_wrapper = static_cast<llama_wrapper_context_t*>(ctx);
        info->n_ctx = llama_n_ctx(ctx_wrapper->ctx);
        info->n_batch = llama_n_batch(ctx_wrapper->ctx);
        info->n_ubatch = llama_n_ubatch(ctx_wrapper->ctx);
        snprintf(info->type_k, sizeof(info->type_k), "%s", ggml_type_name(ctx_wrapper->type_k));
        snprintf(info->type_v, sizeof(info->type_v), "%s", ggml_type_name(ctx_wrapper->type_v));
        info->offload_kqv = ctx_wrapper->offload_kqv;
        info->no_perf = ctx_wrapper->no_perf;

        // Sum all context-owned cache allocations. This covers regular KV caches,
        // split dense/SWA caches and recurrent state in hybrid models.
        long long cache_bytes = 0;
        for (const auto & entry : llama_get_memory_breakdown(ctx_wrapper->ctx)) {
            cache_bytes += static_cast<long long>(entry.second.context);
        }
        info->kv_cache_size_mb = static_cast<int>(cache_bytes / (1024 * 1024));
    }
}

} // extern "C"
