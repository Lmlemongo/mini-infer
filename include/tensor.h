#pragma once
#include <vector>
#include <cstddef>
#include <cassert>
#include <cstring>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <iostream>
#include <functional>
#include <memory>
#include <string>
#include <random>

namespace mini_infer {

// ─── Tensor ──────────────────────────────────────────────────────────────────
// A simple, efficient N-dimensional tensor with contiguous row-major storage.

class Tensor {
public:
    Tensor() = default;

    // Create tensor with given shape (uninitialized)
    explicit Tensor(std::vector<int> shape);

    // Create tensor filled with a value
    Tensor(std::vector<int> shape, float fill_value);

    // Create from raw data (takes ownership)
    Tensor(std::vector<int> shape, std::vector<float> data);

    // Copy / move
    Tensor(const Tensor&) = default;
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(const Tensor&) = default;
    Tensor& operator=(Tensor&&) noexcept = default;

    // ─── Properties ──────────────────────────────────────────────────────

    int ndim() const { return static_cast<int>(shape_.size()); }
    int dim(int i) const { return shape_[i < 0 ? i + ndim() : i]; }
    const std::vector<int>& shape() const { return shape_; }
    size_t numel() const { return data_.size(); }
    bool empty() const { return data_.empty(); }
    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }

    // ─── Element Access ──────────────────────────────────────────────────

    float& operator[](size_t i) { return data_[i]; }
    float operator[](size_t i) const { return data_[i]; }

    float& at(const std::vector<int>& indices);
    float at(const std::vector<int>& indices) const;

    // ─── Reshape ─────────────────────────────────────────────────────────

    Tensor reshape(const std::vector<int>& new_shape) const;
    Tensor view(const std::vector<int>& new_shape) const;  // zero-copy

    // ─── Slicing ─────────────────────────────────────────────────────────

    // Get a slice along dimension `dim` at index `idx`
    Tensor slice(int dim, int idx) const;

    // Get a contiguous sub-range along the first dimension
    Tensor slice_rows(int start, int count) const;

    // ─── Arithmetic ──────────────────────────────────────────────────────

    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const;
    Tensor operator/(const Tensor& other) const;
    Tensor operator*(float scalar) const;

    Tensor& operator+=(const Tensor& other);
    Tensor& operator*=(float scalar);

    // ─── Reductions ──────────────────────────────────────────────────────

    float sum() const;
    float mean() const;
    float max_val() const;
    float min_val() const;

    // Sum along a dimension (keepdim=false by default)
    Tensor sum(int dim, bool keepdim = false) const;
    Tensor mean(int dim, bool keepdim = false) const;
    Tensor max(int dim, bool keepdim = false) const;

    // ─── Utility ─────────────────────────────────────────────────────────

    void fill(float value);
    void rand(float lo, float hi, unsigned seed = 42);
    void randn(float mean, float std, unsigned seed = 42);

    void print(const std::string& name = "") const;

    // Create tensors
    static Tensor zeros(const std::vector<int>& shape);
    static Tensor ones(const std::vector<int>& shape);
    static Tensor arange(int n);
    static Tensor from_ptr(const float* ptr, const std::vector<int>& shape);

private:
    std::vector<int> shape_;
    std::vector<int> strides_;
    std::vector<float> data_;

    void compute_strides();
    size_t compute_offset(const std::vector<int>& indices) const;
};

// ─── Free Functions (Tensor Operations) ──────────────────────────────────────

// Matrix multiply: (M, K) @ (K, N) -> (M, N)
Tensor matmul(const Tensor& a, const Tensor& b);

// Batched matmul: (B, M, K) @ (B, K, N) -> (B, M, N)
Tensor bmm(const Tensor& a, const Tensor& b);

// Transpose last two dimensions
Tensor transpose(const Tensor& t);

// Softmax along the last dimension
Tensor softmax(const Tensor& t);

// Layer normalization
Tensor layer_norm(const Tensor& t, const Tensor& weight, const Tensor& bias, float eps = 1e-5f);

// GELU activation
Tensor gelu(const Tensor& t);

// ReLU activation
Tensor relu(const Tensor& t);

// Embedding lookup
Tensor embedding(const Tensor& input_ids, const Tensor& weight);

// RoPE (Rotary Position Embedding)
Tensor rope(const Tensor& q, const Tensor& k, int position);

// Add & residual connection
Tensor add(const Tensor& a, const Tensor& b);

}  // namespace mini_infer
