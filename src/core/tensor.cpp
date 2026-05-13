#include "tensor.h"
#include <stdexcept>
#include <sstream>

namespace mini_infer {

// ─── Constructors ────────────────────────────────────────────────────────────

Tensor::Tensor(std::vector<int> shape)
    : shape_(std::move(shape)) {
    compute_strides();
    data_.resize(numel(), 0.0f);
}

Tensor::Tensor(std::vector<int> shape, float fill_value)
    : shape_(std::move(shape)) {
    compute_strides();
    data_.resize(numel(), fill_value);
}

Tensor::Tensor(std::vector<int> shape, std::vector<float> data)
    : shape_(std::move(shape)), data_(std::move(data)) {
    compute_strides();
    assert(data_.size() == numel());
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

void Tensor::compute_strides() {
    strides_.resize(shape_.size());
    if (shape_.empty()) return;
    strides_.back() = 1;
    for (int i = static_cast<int>(shape_.size()) - 2; i >= 0; --i) {
        strides_[i] = strides_[i + 1] * shape_[i + 1];
    }
}

size_t Tensor::compute_offset(const std::vector<int>& indices) const {
    assert(indices.size() == shape_.size());
    size_t offset = 0;
    for (size_t i = 0; i < indices.size(); ++i) {
        offset += indices[i] * strides_[i];
    }
    return offset;
}

// ─── Element Access ──────────────────────────────────────────────────────────

float& Tensor::at(const std::vector<int>& indices) {
    return data_[compute_offset(indices)];
}

float Tensor::at(const std::vector<int>& indices) const {
    return data_[compute_offset(indices)];
}

// ─── Reshape ─────────────────────────────────────────────────────────────────

Tensor Tensor::reshape(const std::vector<int>& new_shape) const {
    size_t new_numel = 1;
    for (int d : new_shape) new_numel *= d;
    assert(new_numel == numel());
    return Tensor(new_shape, data_);
}

Tensor Tensor::view(const std::vector<int>& new_shape) const {
    // For simplicity, same as reshape (in a real impl, this would be zero-copy)
    return reshape(new_shape);
}

// ─── Slicing ─────────────────────────────────────────────────────────────────

Tensor Tensor::slice(int dim, int idx) const {
    dim = dim < 0 ? dim + ndim() : dim;
    assert(dim >= 0 && dim < ndim());
    assert(idx >= 0 && idx < shape_[dim]);

    std::vector<int> new_shape;
    for (int i = 0; i < ndim(); ++i) {
        if (i != dim) new_shape.push_back(shape_[i]);
    }
    if (new_shape.empty()) new_shape.push_back(1);

    size_t slice_size = numel() / shape_[dim];
    std::vector<float> new_data(slice_size);

    size_t src_offset = idx * (numel() / shape_[dim]);
    std::memcpy(new_data.data(), data_.data() + src_offset, slice_size * sizeof(float));

    return Tensor(new_shape, std::move(new_data));
}

Tensor Tensor::slice_rows(int start, int count) const {
    assert(ndim() >= 1);
    assert(start >= 0 && start + count <= shape_[0]);

    std::vector<int> new_shape = shape_;
    new_shape[0] = count;

    size_t row_size = numel() / shape_[0];
    std::vector<float> new_data(count * row_size);
    std::memcpy(new_data.data(), data_.data() + start * row_size,
                count * row_size * sizeof(float));

    return Tensor(new_shape, std::move(new_data));
}

// ─── Arithmetic ──────────────────────────────────────────────────────────────

Tensor Tensor::operator+(const Tensor& other) const {
    assert(numel() == other.numel());
    Tensor result(shape_);
    for (size_t i = 0; i < numel(); ++i) {
        result.data_[i] = data_[i] + other.data_[i];
    }
    return result;
}

Tensor Tensor::operator-(const Tensor& other) const {
    assert(numel() == other.numel());
    Tensor result(shape_);
    for (size_t i = 0; i < numel(); ++i) {
        result.data_[i] = data_[i] - other.data_[i];
    }
    return result;
}

Tensor Tensor::operator*(const Tensor& other) const {
    assert(numel() == other.numel());
    Tensor result(shape_);
    for (size_t i = 0; i < numel(); ++i) {
        result.data_[i] = data_[i] * other.data_[i];
    }
    return result;
}

Tensor Tensor::operator/(const Tensor& other) const {
    assert(numel() == other.numel());
    Tensor result(shape_);
    for (size_t i = 0; i < numel(); ++i) {
        result.data_[i] = data_[i] / other.data_[i];
    }
    return result;
}

Tensor Tensor::operator*(float scalar) const {
    Tensor result(shape_);
    for (size_t i = 0; i < numel(); ++i) {
        result.data_[i] = data_[i] * scalar;
    }
    return result;
}

Tensor& Tensor::operator+=(const Tensor& other) {
    assert(numel() == other.numel());
    for (size_t i = 0; i < numel(); ++i) {
        data_[i] += other.data_[i];
    }
    return *this;
}

Tensor& Tensor::operator*=(float scalar) {
    for (auto& v : data_) v *= scalar;
    return *this;
}

// ─── Reductions ──────────────────────────────────────────────────────────────

float Tensor::sum() const {
    return std::accumulate(data_.begin(), data_.end(), 0.0f);
}

float Tensor::mean() const {
    return sum() / static_cast<float>(numel());
}

float Tensor::max_val() const {
    return *std::max_element(data_.begin(), data_.end());
}

float Tensor::min_val() const {
    return *std::min_element(data_.begin(), data_.end());
}

Tensor Tensor::sum(int dim, bool keepdim) const {
    dim = dim < 0 ? dim + ndim() : dim;
    int outer = 1, inner = shape_[dim], after = 1;
    for (int i = 0; i < dim; ++i) outer *= shape_[i];
    for (int i = dim + 1; i < ndim(); ++i) after *= shape_[i];

    std::vector<int> new_shape;
    for (int i = 0; i < ndim(); ++i) {
        if (i == dim) { if (keepdim) new_shape.push_back(1); }
        else new_shape.push_back(shape_[i]);
    }
    if (new_shape.empty()) new_shape.push_back(1);

    Tensor result(new_shape);
    for (int o = 0; o < outer; ++o) {
        for (int a = 0; a < after; ++a) {
            float s = 0;
            for (int i = 0; i < inner; ++i) {
                s += data_[(o * inner + i) * after + a];
            }
            result.data_[o * after + a] = s;
        }
    }
    return result;
}

Tensor Tensor::mean(int dim, bool keepdim) const {
    Tensor s = sum(dim, keepdim);
    float n = static_cast<float>(shape_[dim < 0 ? dim + ndim() : dim]);
    for (auto& v : *const_cast<std::vector<float>*>(&s.data())) {
        // Use a mutable access through the data pointer
    }
    // Simpler: just scale
    for (size_t i = 0; i < s.numel(); ++i) {
        s[i] /= n;
    }
    return s;
}

Tensor Tensor::max(int dim, bool keepdim) const {
    dim = dim < 0 ? dim + ndim() : dim;
    int outer = 1, inner = shape_[dim], after = 1;
    for (int i = 0; i < dim; ++i) outer *= shape_[i];
    for (int i = dim + 1; i < ndim(); ++i) after *= shape_[i];

    std::vector<int> new_shape;
    for (int i = 0; i < ndim(); ++i) {
        if (i == dim) { if (keepdim) new_shape.push_back(1); }
        else new_shape.push_back(shape_[i]);
    }
    if (new_shape.empty()) new_shape.push_back(1);

    Tensor result(new_shape, -1e30f);
    for (int o = 0; o < outer; ++o) {
        for (int a = 0; a < after; ++a) {
            float m = -1e30f;
            for (int i = 0; i < inner; ++i) {
                m = std::max(m, data_[(o * inner + i) * after + a]);
            }
            result.data_[o * after + a] = m;
        }
    }
    return result;
}

// ─── Utility ─────────────────────────────────────────────────────────────────

void Tensor::fill(float value) {
    std::fill(data_.begin(), data_.end(), value);
}

void Tensor::rand(float lo, float hi, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& v : data_) v = dist(rng);
}

void Tensor::randn(float mean, float std, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(mean, std);
    for (auto& v : data_) v = dist(rng);
}

void Tensor::print(const std::string& name) const {
    if (!name.empty()) std::cout << name << ": ";
    std::cout << "Tensor(shape=[";
    for (size_t i = 0; i < shape_.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << shape_[i];
    }
    std::cout << "], numel=" << numel() << ")" << std::endl;
}

Tensor Tensor::zeros(const std::vector<int>& shape) {
    return Tensor(shape, 0.0f);
}

Tensor Tensor::ones(const std::vector<int>& shape) {
    return Tensor(shape, 1.0f);
}

Tensor Tensor::arange(int n) {
    std::vector<float> data(n);
    for (int i = 0; i < n; ++i) data[i] = static_cast<float>(i);
    return Tensor({n}, std::move(data));
}

Tensor Tensor::from_ptr(const float* ptr, const std::vector<int>& shape) {
    size_t n = 1;
    for (int d : shape) n *= d;
    return Tensor(shape, std::vector<float>(ptr, ptr + n));
}

}  // namespace mini_infer
