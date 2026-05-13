#include "tensor.h"
#include <cmath>
#include <algorithm>

namespace mini_infer {

// ─── Matrix Multiply ─────────────────────────────────────────────────────────
// (M, K) @ (K, N) -> (M, N)

Tensor matmul(const Tensor& a, const Tensor& b) {
    assert(a.ndim() == 2 && b.ndim() == 2);
    assert(a.dim(1) == b.dim(0));

    int M = a.dim(0), K = a.dim(1), N = b.dim(1);
    Tensor result({M, N}, 0.0f);

    const float* a_ptr = a.data();
    const float* b_ptr = b.data();
    float* c_ptr = result.data();

    // Naive triple loop (could be optimized with blocking/SIMD)
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            float a_ik = a_ptr[i * K + k];
            for (int j = 0; j < N; ++j) {
                c_ptr[i * N + j] += a_ik * b_ptr[k * N + j];
            }
        }
    }

    return result;
}

// ─── Batched Matrix Multiply ─────────────────────────────────────────────────
// (B, M, K) @ (B, K, N) -> (B, M, N)

Tensor bmm(const Tensor& a, const Tensor& b) {
    assert(a.ndim() == 3 && b.ndim() == 3);
    assert(a.dim(0) == b.dim(0));
    assert(a.dim(2) == b.dim(1));

    int B = a.dim(0), M = a.dim(1), K = a.dim(2), N = b.dim(2);
    Tensor result({B, M, N}, 0.0f);

    for (int batch = 0; batch < B; ++batch) {
        const float* a_ptr = a.data() + batch * M * K;
        const float* b_ptr = b.data() + batch * K * N;
        float* c_ptr = result.data() + batch * M * N;

        for (int i = 0; i < M; ++i) {
            for (int k = 0; k < K; ++k) {
                float a_ik = a_ptr[i * K + k];
                for (int j = 0; j < N; ++j) {
                    c_ptr[i * N + j] += a_ik * b_ptr[k * N + j];
                }
            }
        }
    }

    return result;
}

// ─── Transpose (last two dims) ───────────────────────────────────────────────

Tensor transpose(const Tensor& t) {
    if (t.ndim() == 2) {
        int M = t.dim(0), N = t.dim(1);
        Tensor result({N, M});
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                result[{j, i}] = t[{i, j}];
            }
        }
        return result;
    }

    if (t.ndim() == 3) {
        int B = t.dim(0), M = t.dim(1), N = t.dim(2);
        Tensor result({B, N, M});
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < N; ++j) {
                    result[{b, j, i}] = t[{b, i, j}];
                }
            }
        }
        return result;
    }

    assert(false && "transpose only supports 2D and 3D tensors");
    return t;
}

// ─── Softmax (last dimension) ────────────────────────────────────────────────

Tensor softmax(const Tensor& t) {
    assert(t.ndim() >= 1);
    int last_dim = t.dim(-1);
    size_t n = t.numel();

    Tensor result(t.shape());

    for (size_t i = 0; i < n; i += last_dim) {
        // Find max for numerical stability
        float max_val = -1e30f;
        for (int j = 0; j < last_dim; ++j) {
            max_val = std::max(max_val, t[i + j]);
        }

        // Compute exp and sum
        float sum = 0.0f;
        for (int j = 0; j < last_dim; ++j) {
            result[i + j] = std::exp(t[i + j] - max_val);
            sum += result[i + j];
        }

        // Normalize
        for (int j = 0; j < last_dim; ++j) {
            result[i + j] /= sum;
        }
    }

    return result;
}

// ─── Layer Normalization ─────────────────────────────────────────────────────
// y = (x - mean) / sqrt(var + eps) * weight + bias

Tensor layer_norm(const Tensor& t, const Tensor& weight, const Tensor& bias, float eps) {
    assert(t.ndim() >= 1);
    int d = t.dim(-1);
    assert(weight.numel() == static_cast<size_t>(d));
    assert(bias.numel() == static_cast<size_t>(d));

    size_t n = t.numel();
    Tensor result(t.shape());

    for (size_t i = 0; i < n; i += d) {
        // Compute mean
        float mean = 0.0f;
        for (int j = 0; j < d; ++j) mean += t[i + j];
        mean /= d;

        // Compute variance
        float var = 0.0f;
        for (int j = 0; j < d; ++j) {
            float diff = t[i + j] - mean;
            var += diff * diff;
        }
        var /= d;

        // Normalize
        float inv_std = 1.0f / std::sqrt(var + eps);
        for (int j = 0; j < d; ++j) {
            result[i + j] = (t[i + j] - mean) * inv_std * weight[j] + bias[j];
        }
    }

    return result;
}

// ─── GELU Activation ─────────────────────────────────────────────────────────
// gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

Tensor gelu(const Tensor& t) {
    Tensor result(t.shape());
    const float sqrt_2_over_pi = 0.7978845608f;

    for (size_t i = 0; i < t.numel(); ++i) {
        float x = t[i];
        float x3 = x * x * x;
        float inner = sqrt_2_over_pi * (x + 0.044715f * x3);
        result[i] = 0.5f * x * (1.0f + std::tanh(inner));
    }

    return result;
}

// ─── ReLU ────────────────────────────────────────────────────────────────────

Tensor relu(const Tensor& t) {
    Tensor result(t.shape());
    for (size_t i = 0; i < t.numel(); ++i) {
        result[i] = std::max(0.0f, t[i]);
    }
    return result;
}

// ─── Embedding Lookup ────────────────────────────────────────────────────────
// input_ids: (seq_len,) or (batch, seq_len)
// weight: (vocab_size, d_model)
// output: (seq_len, d_model) or (batch, seq_len, d_model)

Tensor embedding(const Tensor& input_ids, const Tensor& weight) {
    int d_model = weight.dim(1);

    if (input_ids.ndim() == 1) {
        int seq_len = input_ids.dim(0);
        Tensor result({seq_len, d_model});
        for (int i = 0; i < seq_len; ++i) {
            int id = static_cast<int>(input_ids[i]);
            assert(id >= 0 && id < weight.dim(0));
            std::memcpy(result.data() + i * d_model,
                       weight.data() + id * d_model,
                       d_model * sizeof(float));
        }
        return result;
    }

    if (input_ids.ndim() == 2) {
        int batch = input_ids.dim(0), seq_len = input_ids.dim(1);
        Tensor result({batch, seq_len, d_model});
        for (int b = 0; b < batch; ++b) {
            for (int i = 0; i < seq_len; ++i) {
                int id = static_cast<int>(input_ids[{b, i}]);
                std::memcpy(result.data() + (b * seq_len + i) * d_model,
                           weight.data() + id * d_model,
                           d_model * sizeof(float));
            }
        }
        return result;
    }

    assert(false && "input_ids must be 1D or 2D");
    return input_ids;
}

// ─── Add ─────────────────────────────────────────────────────────────────────

Tensor add(const Tensor& a, const Tensor& b) {
    return a + b;
}

}  // namespace mini_infer
