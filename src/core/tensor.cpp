#include "core/tensor.hpp"
#include <algorithm>
#include <cstring>

namespace mini_tensorrt {
namespace core {

Tensor::Tensor(const Shape& shape)
    : shape_(shape), data_(new float[shape.size()]) {
    zeros();
}

Tensor::Tensor(const Shape& shape, const std::vector<float>& data)
    : shape_(shape), data_(new float[shape.size()]) {
    std::copy(data.begin(), data.end(), data_.get());
}

void Tensor::fill(float value) {
    std::fill(data_.get(), data_.get() + size(), value);
}

void Tensor::zeros() {
    std::memset(data_.get(), 0, size() * sizeof(float));
}

void Tensor::ones() {
    fill(1.0f);
}

Tensor Tensor::clone() const {
    Tensor result(shape_);
    std::copy(data_.get(), data_.get() + size(), result.data());
    return result;
}

} // namespace core
} // namespace mini_tensorrt
