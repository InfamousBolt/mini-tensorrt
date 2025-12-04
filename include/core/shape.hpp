#pragma once

#include <vector>
#include <cstddef>

namespace mini_tensorrt {
namespace core {

class Shape {
public:
    Shape() = default;
    explicit Shape(const std::vector<size_t>& dims);

    size_t ndim() const { return dims_.size(); }
    size_t dim(size_t index) const { return dims_[index]; }
    const std::vector<size_t>& dims() const { return dims_; }

    size_t size() const;

    bool operator==(const Shape& other) const;
    bool operator!=(const Shape& other) const;

private:
    std::vector<size_t> dims_;
};

} // namespace core
} // namespace mini_tensorrt
