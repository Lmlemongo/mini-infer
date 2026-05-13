#include "transformer.h"
#include "tokenizer.h"
#include "sampler.h"
#include <fstream>
#include <iostream>
#include <cmath>

namespace mini_infer {

// ─── GPT-2 Constructor ──────────────────────────────────────────────────────

GPT2::GPT2(const GPT2Config& config) : config_(config) {}

// ─── Random Init ─────────────────────────────────────────────────────────────

void GPT2::init_random(unsigned seed) {
    float scale = std::sqrt(2.0f / config_.d_model);

    // Token and position embeddings
    weights_.wte = Tensor({config_.vocab_size, config_.d_model});
    weights_.wte.randn(0.0f, scale, seed);
    weights_.wpe = Tensor({config_.max_seq_len, config_.d_model});
    weights_.wpe.randn(0.0f, scale, seed + 1);

    // Transformer layers
    weights_.layers.resize(config_.n_layers);
    for (int l = 0; l < config_.n_layers; ++l) {
        auto& layer = weights_.layers[l];
        unsigned s = seed + l * 100;

        // Attention projections
        layer.attn.q_proj = Tensor({config_.d_model, config_.d_model});
        layer.attn.q_proj.randn(0.0f, scale, s);
        layer.attn.k_proj = Tensor({config_.d_model, config_.d_model});
        layer.attn.k_proj.randn(0.0f, scale, s + 1);
        layer.attn.v_proj = Tensor({config_.d_model, config_.d_model});
        layer.attn.v_proj.randn(0.0f, scale, s + 2);
        layer.attn.out_proj = Tensor({config_.d_model, config_.d_model});
        layer.attn.out_proj.randn(0.0f, scale, s + 3);

        // FFN
        layer.ffn.fc1 = Tensor({config_.d_model, config_.d_ff});
        layer.ffn.fc1.randn(0.0f, scale, s + 4);
        layer.ffn.fc2 = Tensor({config_.d_ff, config_.d_model});
        layer.ffn.fc2.randn(0.0f, scale, s + 5);

        // Layer norms
        layer.ln1_weight = Tensor({config_.d_model}, 1.0f);
        layer.ln1_bias = Tensor({config_.d_model}, 0.0f);
        layer.ln2_weight = Tensor({config_.d_model}, 1.0f);
        layer.ln2_bias = Tensor({config_.d_model}, 0.0f);
    }

    // Final layer norm
    weights_.ln_f_weight = Tensor({config_.d_model}, 1.0f);
    weights_.ln_f_bias = Tensor({config_.d_model}, 0.0f);

    loaded_ = true;
}

// ─── Load Weights ────────────────────────────────────────────────────────────

void GPT2::load_weights(const std::string& path) {
    auto weights = WeightLoader::load(path);

    auto get = [&](const std::string& name) -> Tensor {
        auto it = weights.find(name);
        if (it == weights.end()) {
            throw std::runtime_error("Missing weight: " + name);
        }
        return it->second;
    };

    weights_.wte = get("wte.weight");
    weights_.wpe = get("wpe.weight");

    weights_.layers.resize(config_.n_layers);
    for (int l = 0; l < config_.n_layers; ++l) {
        auto& layer = weights_.layers[l];
        std::string prefix = "h." + std::to_string(l) + ".";

        layer.attn.q_proj = get(prefix + "attn.q_proj.weight");
        layer.attn.k_proj = get(prefix + "attn.k_proj.weight");
        layer.attn.v_proj = get(prefix + "attn.v_proj.weight");
        layer.attn.out_proj = get(prefix + "attn.out_proj.weight");

        layer.ffn.fc1 = get(prefix + "ffn.fc1.weight");
        layer.ffn.fc2 = get(prefix + "ffn.fc2.weight");

        layer.ln1_weight = get(prefix + "ln1.weight");
        layer.ln1_bias = get(prefix + "ln1.bias");
        layer.ln2_weight = get(prefix + "ln2.weight");
        layer.ln2_bias = get(prefix + "ln2.bias");
    }

    weights_.ln_f_weight = get("ln_f.weight");
    weights_.ln_f_bias = get("ln_f.bias");

    loaded_ = true;
    std::cout << "Loaded " << weights.size() << " weight tensors from " << path << std::endl;
}

// ─── Attention ───────────────────────────────────────────────────────────────

Tensor GPT2::attention(const Tensor& x, const AttentionWeights& w,
                       KVCache& cache, int layer_idx, int position) {
    int seq_len = x.dim(0);
    int d_model = x.dim(1);
    int head_dim = d_model / config_.n_heads;
    int n_heads = config_.n_heads;

    // Project Q, K, V
    Tensor q = matmul(x, w.q_proj);  // (seq_len, d_model)
    Tensor k = matmul(x, w.k_proj);
    Tensor v = matmul(x, w.v_proj);

    // Update KV cache
    if (cache.keys.size() <= static_cast<size_t>(layer_idx)) {
        cache.keys.push_back(k);
        cache.values.push_back(v);
    } else {
        // Concatenate with cached K, V
        int old_len = cache.keys[layer_idx].dim(0);
        Tensor new_k({old_len + seq_len, d_model});
        Tensor new_v({old_len + seq_len, d_model});
        std::memcpy(new_k.data(), cache.keys[layer_idx].data(),
                    old_len * d_model * sizeof(float));
        std::memcpy(new_k.data() + old_len * d_model, k.data(),
                    seq_len * d_model * sizeof(float));
        std::memcpy(new_v.data(), cache.values[layer_idx].data(),
                    old_len * d_model * sizeof(float));
        std::memcpy(new_v.data() + old_len * d_model, v.data(),
                    seq_len * d_model * sizeof(float));
        cache.keys[layer_idx] = new_k;
        cache.values[layer_idx] = new_v;
    }

    // Reshape to (n_heads, seq_len, head_dim)
    int kv_len = cache.keys[layer_idx].dim(0);
    Tensor q_heads = q.reshape({seq_len, n_heads, head_dim});

    // Transpose to (n_heads, seq_len, head_dim)
    Tensor q_t({n_heads, seq_len, head_dim});
    for (int h = 0; h < n_heads; ++h) {
        for (int s = 0; s < seq_len; ++s) {
            for (int d = 0; d < head_dim; ++d) {
                q_t[{h, s, d}] = q_heads[{s, h, d}];
            }
        }
    }

    // K, V from cache: (kv_len, d_model) -> (n_heads, kv_len, head_dim)
    Tensor& k_all = cache.keys[layer_idx];
    Tensor& v_all = cache.values[layer_idx];
    Tensor k_t({n_heads, kv_len, head_dim});
    Tensor v_t({n_heads, kv_len, head_dim});
    for (int h = 0; h < n_heads; ++h) {
        for (int s = 0; s < kv_len; ++s) {
            for (int d = 0; d < head_dim; ++d) {
                k_t[{h, s, d}] = k_all[{s, h, d}];
                v_t[{h, s, d}] = v_all[{s, h, d}];
            }
        }
    }

    // Scaled dot-product attention per head
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    Tensor attn_out({n_heads, seq_len, head_dim});

    for (int h = 0; h < n_heads; ++h) {
        // Q_h: (seq_len, head_dim), K_h: (kv_len, head_dim)
        // scores = Q_h @ K_h^T * scale -> (seq_len, kv_len)
        Tensor scores({seq_len, kv_len});
        for (int i = 0; i < seq_len; ++i) {
            for (int j = 0; j < kv_len; ++j) {
                float dot = 0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_t[{h, i, d}] * k_t[{h, j, d}];
                }
                scores[{i, j}] = dot * scale;
            }
        }

        // Causal mask: mask future positions
        for (int i = 0; i < seq_len; ++i) {
            int current_pos = position + i;
            for (int j = 0; j < kv_len; ++j) {
                if (j > current_pos) {
                    scores[{i, j}] = -1e30f;
                }
            }
        }

        // Softmax
        Tensor probs = softmax(scores);

        // Output = probs @ V_h -> (seq_len, head_dim)
        for (int i = 0; i < seq_len; ++i) {
            for (int d = 0; d < head_dim; ++d) {
                float val = 0;
                for (int j = 0; j < kv_len; ++j) {
                    val += probs[{i, j}] * v_t[{h, j, d}];
                }
                attn_out[{h, i, d}] = val;
            }
        }
    }

    // Reshape back: (n_heads, seq_len, head_dim) -> (seq_len, d_model)
    Tensor result({seq_len, d_model});
    for (int s = 0; s < seq_len; ++s) {
        for (int h = 0; h < n_heads; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                result[{s, h * head_dim + d}] = attn_out[{h, s, d}];
            }
        }
    }

    // Output projection
    return matmul(result, w.out_proj);
}

// ─── Feed-Forward Network ────────────────────────────────────────────────────

Tensor GPT2::ffn(const Tensor& x, const FFNWeights& w) {
    // FC1 + GELU
    Tensor h = matmul(x, w.fc1);
    h = gelu(h);
    // FC2
    return matmul(h, w.fc2);
}

// ─── Transformer Block ──────────────────────────────────────────────────────

Tensor GPT2::transformer_block(const Tensor& x, const LayerWeights& w,
                               KVCache& cache, int layer_idx, int position) {
    // Pre-norm attention
    Tensor normed = layer_norm(x, w.ln1_weight, w.ln1_bias, config_.layer_norm_eps);
    Tensor attn_out = attention(normed, w.attn, cache, layer_idx, position);
    Tensor residual = x + attn_out;

    // Pre-norm FFN
    normed = layer_norm(residual, w.ln2_weight, w.ln2_bias, config_.layer_norm_eps);
    Tensor ffn_out = ffn(normed, w.ffn);
    return residual + ffn_out;
}

// ─── Forward Pass ────────────────────────────────────────────────────────────

Tensor GPT2::forward(const Tensor& input_ids, KVCache& cache, int position) {
    assert(loaded_);

    int seq_len = input_ids.ndim() == 1 ? input_ids.dim(0) : input_ids.dim(1);
    int d_model = config_.d_model;

    // Token embeddings
    Tensor tok_emb = embedding(input_ids, weights_.wte);

    // Position embeddings
    Tensor pos_emb({seq_len, d_model});
    for (int i = 0; i < seq_len; ++i) {
        int pos = position + i;
        std::memcpy(pos_emb.data() + i * d_model,
                   weights_.wpe.data() + pos * d_model,
                   d_model * sizeof(float));
    }

    // Combine
    Tensor x = tok_emb + pos_emb;

    // Transformer blocks
    for (int l = 0; l < config_.n_layers; ++l) {
        x = transformer_block(x, weights_.layers[l], cache, l, position);
    }

    // Final layer norm
    x = layer_norm(x, weights_.ln_f_weight, weights_.ln_f_bias, config_.layer_norm_eps);

    // LM head (weight tying with wte)
    Tensor logits = matmul(x, weights_.wte);  // (seq_len, vocab_size)
    return logits;
}

// ─── Generate ────────────────────────────────────────────────────────────────

std::string GPT2::generate(const std::string& prompt, int max_tokens,
                           float temperature, int top_k) {
    // Tokenize
    BPETokenizer tokenizer;
    // For now, use a simple character-level approach if tokenizer not loaded
    // In production, load the actual BPE tokenizer

    SimpleTokenizer simple_tok;
    // Try to load vocab
    try {
        simple_tok.load_vocab("models/vocab.txt");
    } catch (...) {
        // Fallback: encode as byte IDs
        std::vector<int> ids;
        for (char c : prompt) {
            ids.push_back(static_cast<unsigned char>(c));
        }

        KVCache cache;
        Sampler sampler(42);
        std::string result = prompt;

        Tensor input({static_cast<int>(ids.size())});
        for (size_t i = 0; i < ids.size(); ++i) {
            input[i] = static_cast<float>(ids[i]);
        }

        for (int step = 0; step < max_tokens; ++step) {
            Tensor logits = forward(input, cache, static_cast<int>(cache.seq_len));
            cache.seq_len += input.dim(0);

            // Get logits for the last token
            Tensor last_logits = logits.slice(0, logits.dim(0) - 1);

            int next_id = sampler.sample(last_logits, temperature, top_k, 0.9f);

            // Stop on newline or null
            if (next_id == 0 || next_id == '\n') break;

            result += static_cast<char>(next_id);

            // Next input is just the new token
            input = Tensor({1});
            input[0] = static_cast<float>(next_id);
        }

        return result;
    }

    // Use simple tokenizer
    std::vector<int> ids = simple_tok.encode(prompt);
    KVCache cache;
    Sampler sampler(42);
    std::vector<int> all_ids = ids;

    Tensor input({static_cast<int>(ids.size())});
    for (size_t i = 0; i < ids.size(); ++i) {
        input[i] = static_cast<float>(ids[i]);
    }

    for (int step = 0; step < max_tokens; ++step) {
        Tensor logits = forward(input, cache, cache.seq_len);
        cache.seq_len += input.dim(0);

        Tensor last_logits = logits.slice(0, logits.dim(0) - 1);
        int next_id = sampler.sample(last_logits, temperature, top_k, 0.9f);

        all_ids.push_back(next_id);
        input = Tensor({1});
        input[0] = static_cast<float>(next_id);
    }

    return simple_tok.decode(all_ids);
}

// ─── Weight Loader ───────────────────────────────────────────────────────────

std::unordered_map<std::string, Tensor> WeightLoader::load(const std::string& path) {
    std::unordered_map<std::string, Tensor> weights;

    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open weight file: " + path);
    }

    while (file.peek() != EOF) {
        // Read name length
        uint32_t name_len;
        file.read(reinterpret_cast<char*>(&name_len), 4);

        // Read name
        std::string name(name_len, '\0');
        file.read(&name[0], name_len);

        // Read ndim
        uint32_t ndim;
        file.read(reinterpret_cast<char*>(&ndim), 4);

        // Read shape
        std::vector<int> shape(ndim);
        for (uint32_t i = 0; i < ndim; ++i) {
            file.read(reinterpret_cast<char*>(&shape[i]), 4);
        }

        // Read data
        size_t numel = 1;
        for (int d : shape) numel *= d;
        std::vector<float> data(numel);
        file.read(reinterpret_cast<char*>(data.data()), numel * sizeof(float));

        weights[name] = Tensor(shape, std::move(data));
    }

    return weights;
}

void WeightLoader::save(const std::string& path,
                        const std::unordered_map<std::string, Tensor>& weights) {
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file for writing: " + path);
    }

    for (const auto& [name, tensor] : weights) {
        uint32_t name_len = static_cast<uint32_t>(name.size());
        file.write(reinterpret_cast<const char*>(&name_len), 4);
        file.write(name.data(), name_len);

        uint32_t ndim = static_cast<uint32_t>(tensor.ndim());
        file.write(reinterpret_cast<const char*>(&ndim), 4);

        for (int d : tensor.shape()) {
            file.write(reinterpret_cast<const char*>(&d), 4);
        }

        file.write(reinterpret_cast<const char*>(tensor.data()),
                   tensor.numel() * sizeof(float));
    }
}

}  // namespace mini_infer
