#pragma once
#include "tensor.h"
#include <random>
#include <vector>
#include <algorithm>

namespace mini_infer {

// ─── Sampling Strategies ─────────────────────────────────────────────────────

class Sampler {
public:
    explicit Sampler(unsigned seed = 42) : rng_(seed) {}

    // Greedy: pick the highest probability token
    int greedy(const Tensor& logits);

    // Temperature sampling
    int temperature_sample(const Tensor& logits, float temperature);

    // Top-K sampling
    int top_k_sample(const Tensor& logits, float temperature, int k);

    // Top-P (nucleus) sampling
    int top_p_sample(const Tensor& logits, float temperature, float p);

    // Top-K + Top-P combined
    int sample(const Tensor& logits, float temperature = 0.8f, int top_k = 40, float top_p = 0.9f);

private:
    std::mt19937 rng_;

    // Apply temperature to logits
    Tensor apply_temperature(const Tensor& logits, float temperature);

    // Get top-k indices and values
    std::vector<std::pair<int, float>> get_top_k(const Tensor& logits, int k);
};

}  // namespace mini_infer
