#pragma once
#include "tensor.h"
#include <string>
#include <unordered_map>
#include <memory>

namespace mini_infer {

// ─── Model Config ────────────────────────────────────────────────────────────

struct GPT2Config {
    int vocab_size = 50257;
    int n_layers = 12;
    int n_heads = 12;
    int d_model = 768;
    int d_ff = 3072;        // 4 * d_model
    int max_seq_len = 1024;
    float layer_norm_eps = 1e-5f;
    bool use_rope = false;  // GPT-2 uses learned position embeddings
};

// ─── KV Cache ────────────────────────────────────────────────────────────────

struct KVCache {
    std::vector<Tensor> keys;    // (n_layers, seq_len, n_heads, head_dim)
    std::vector<Tensor> values;  // (n_layers, seq_len, n_heads, head_dim)
    int seq_len = 0;

    void clear() {
        keys.clear();
        values.clear();
        seq_len = 0;
    }
};

// ─── Layer Weights ───────────────────────────────────────────────────────────

struct AttentionWeights {
    Tensor q_proj;    // (d_model, d_model)
    Tensor k_proj;    // (d_model, d_model)
    Tensor v_proj;    // (d_model, d_model)
    Tensor out_proj;  // (d_model, d_model)
};

struct FFNWeights {
    Tensor fc1;       // (d_model, d_ff)
    Tensor fc2;       // (d_ff, d_model)
};

struct LayerWeights {
    AttentionWeights attn;
    FFNWeights ffn;
    Tensor ln1_weight;  // (d_model,)
    Tensor ln1_bias;    // (d_model,)
    Tensor ln2_weight;  // (d_model,)
    Tensor ln2_bias;    // (d_model,)
};

struct ModelWeights {
    std::vector<LayerWeights> layers;
    Tensor wte;         // Token embeddings (vocab_size, d_model)
    Tensor wpe;         // Position embeddings (max_seq_len, d_model)
    Tensor ln_f_weight; // Final layer norm
    Tensor ln_f_bias;
    // Weight tying: lm_head = wte^T
};

// ─── GPT-2 Model ─────────────────────────────────────────────────────────────

class GPT2 {
public:
    explicit GPT2(const GPT2Config& config);

    // Load weights from binary file
    void load_weights(const std::string& path);

    // Initialize with random weights (for testing)
    void init_random(unsigned seed = 42);

    // Forward pass: input_ids (batch, seq_len) -> logits (batch, seq_len, vocab_size)
    Tensor forward(const Tensor& input_ids, KVCache& cache, int position = 0);

    // Generate text
    std::string generate(const std::string& prompt, int max_tokens = 100,
                         float temperature = 0.8f, int top_k = 40);

    const GPT2Config& config() const { return config_; }

private:
    GPT2Config config_;
    ModelWeights weights_;
    bool loaded_ = false;

    // Forward helpers
    Tensor attention(const Tensor& x, const AttentionWeights& w, KVCache& cache,
                     int layer_idx, int position);
    Tensor ffn(const Tensor& x, const FFNWeights& w);
    Tensor transformer_block(const Tensor& x, const LayerWeights& w,
                             KVCache& cache, int layer_idx, int position);
};

// ─── Weight Loader ───────────────────────────────────────────────────────────

// Binary weight format:
// [4 bytes: name_len][name_bytes][4 bytes: ndim][ndim * 4 bytes: shape][data: float32]
class WeightLoader {
public:
    static std::unordered_map<std::string, Tensor> load(const std::string& path);
    static void save(const std::string& path,
                     const std::unordered_map<std::string, Tensor>& weights);
};

}  // namespace mini_infer
