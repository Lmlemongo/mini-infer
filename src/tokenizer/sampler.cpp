#include "sampler.h"
#include <cmath>
#include <numeric>

namespace mini_infer {

int Sampler::greedy(const Tensor& logits) {
    int best = 0;
    float best_val = logits[0];
    for (size_t i = 1; i < logits.numel(); ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best = static_cast<int>(i);
        }
    }
    return best;
}

Tensor Sampler::apply_temperature(const Tensor& logits, float temperature) {
    if (temperature <= 0.0f || temperature == 1.0f) return logits;
    Tensor result(logits.shape());
    for (size_t i = 0; i < logits.numel(); ++i) {
        result[i] = logits[i] / temperature;
    }
    return result;
}

std::vector<std::pair<int, float>> Sampler::get_top_k(const Tensor& logits, int k) {
    std::vector<std::pair<int, float>> pairs(logits.numel());
    for (size_t i = 0; i < logits.numel(); ++i) {
        pairs[i] = {static_cast<int>(i), logits[i]};
    }

    // Partial sort to get top-k
    if (k < static_cast<int>(pairs.size())) {
        std::partial_sort(pairs.begin(), pairs.begin() + k, pairs.end(),
                         [](const auto& a, const auto& b) {
                             return a.second > b.second;
                         });
        pairs.resize(k);
    } else {
        std::sort(pairs.begin(), pairs.end(),
                 [](const auto& a, const auto& b) {
                     return a.second > b.second;
                 });
    }

    return pairs;
}

int Sampler::temperature_sample(const Tensor& logits, float temperature) {
    Tensor scaled = apply_temperature(logits, temperature);

    // Softmax
    float max_val = scaled.max_val();
    float sum = 0.0f;
    std::vector<float> probs(scaled.numel());
    for (size_t i = 0; i < scaled.numel(); ++i) {
        probs[i] = std::exp(scaled[i] - max_val);
        sum += probs[i];
    }
    for (auto& p : probs) p /= sum;

    // Sample
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    float cumsum = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        cumsum += probs[i];
        if (r <= cumsum) return static_cast<int>(i);
    }
    return static_cast<int>(probs.size() - 1);
}

int Sampler::top_k_sample(const Tensor& logits, float temperature, int k) {
    auto top_k = get_top_k(logits, k);

    // Compute softmax over top-k
    float max_val = top_k[0].second / temperature;
    float sum = 0.0f;
    std::vector<float> probs(top_k.size());
    for (size_t i = 0; i < top_k.size(); ++i) {
        probs[i] = std::exp(top_k[i].second / temperature - max_val);
        sum += probs[i];
    }
    for (auto& p : probs) p /= sum;

    // Sample
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    float cumsum = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        cumsum += probs[i];
        if (r <= cumsum) return top_k[i].first;
    }
    return top_k.back().first;
}

int Sampler::top_p_sample(const Tensor& logits, float temperature, float p) {
    Tensor scaled = apply_temperature(logits, temperature);

    // Softmax
    float max_val = scaled.max_val();
    float sum = 0.0f;
    std::vector<std::pair<int, float>> probs(scaled.numel());
    for (size_t i = 0; i < scaled.numel(); ++i) {
        probs[i] = {static_cast<int>(i), std::exp(scaled[i] - max_val)};
        sum += probs[i].second;
    }
    for (auto& pr : probs) pr.second /= sum;

    // Sort by probability (descending)
    std::sort(probs.begin(), probs.end(),
             [](const auto& a, const auto& b) { return a.second > b.second; });

    // Find cutoff
    float cumsum = 0.0f;
    size_t cutoff = probs.size();
    for (size_t i = 0; i < probs.size(); ++i) {
        cumsum += probs[i].second;
        if (cumsum >= p) {
            cutoff = i + 1;
            break;
        }
    }

    // Renormalize
    float new_sum = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) new_sum += probs[i].second;
    for (size_t i = 0; i < cutoff; ++i) probs[i].second /= new_sum;

    // Sample
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    float cs = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) {
        cs += probs[i].second;
        if (r <= cs) return probs[i].first;
    }
    return probs[cutoff - 1].first;
}

int Sampler::sample(const Tensor& logits, float temperature, int top_k, float top_p) {
    if (temperature <= 0.0f) {
        return greedy(logits);
    }

    // Apply temperature
    Tensor scaled = apply_temperature(logits, temperature);

    // Softmax
    float max_val = scaled.max_val();
    float sum = 0.0f;
    std::vector<std::pair<int, float>> probs(scaled.numel());
    for (size_t i = 0; i < scaled.numel(); ++i) {
        probs[i] = {static_cast<int>(i), std::exp(scaled[i] - max_val)};
        sum += probs[i].second;
    }
    for (auto& pr : probs) pr.second /= sum;

    // Sort by probability
    std::sort(probs.begin(), probs.end(),
             [](const auto& a, const auto& b) { return a.second > b.second; });

    // Apply top-k
    if (top_k > 0 && top_k < static_cast<int>(probs.size())) {
        probs.resize(top_k);
    }

    // Apply top-p
    if (top_p < 1.0f) {
        float cumsum = 0.0f;
        size_t cutoff = probs.size();
        for (size_t i = 0; i < probs.size(); ++i) {
            cumsum += probs[i].second;
            if (cumsum >= top_p) {
                cutoff = i + 1;
                break;
            }
        }
        probs.resize(cutoff);
    }

    // Renormalize
    float new_sum = 0.0f;
    for (auto& pr : probs) new_sum += pr.second;
    for (auto& pr : probs) pr.second /= new_sum;

    // Sample
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    float cs = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        cs += probs[i].second;
        if (r <= cs) return probs[i].first;
    }
    return probs.back().first;
}

}  // namespace mini_infer
