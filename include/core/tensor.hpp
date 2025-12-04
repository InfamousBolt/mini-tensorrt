#pragma once

#include "core/shape.hpp"
#include <memory>
#include <vector>

namespace mini_tensorrt {
namespace core {

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(const Shape& shape);
    Tensor(const Shape& shape, const std::vector<float>& data);

    const Shape& shape() const { return shape_; }
    size_t size() const { return shape_.size(); }

    float* data() { return data_.get(); }
    const float* data() const { return data_.get(); }

    float& at(size_t index) { return data_[index]; }
    const float& at(size_t index) const { return data_[index]; }

    void fill(float value);
    void zeros();
    void ones();

    Tensor clone() const;

private:
    Shape shape_;
    std::unique_ptr<float[]> data_;
};

} // namespace core
} // namespace mini_tensorrt
