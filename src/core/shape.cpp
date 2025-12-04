#include "core/shape.hpp"
#include <numeric>

namespace mini_tensorrt {
namespace core {

Shape::Shape(const std::vector<size_t>& dims) : dims_(dims) {}

size_t Shape::size() const {
    if (dims_.empty()) {
        return 0;
    }
    return std::accumulate(dims_.begin(), dims_.end(), size_t(1), std::multiplies<size_t>());
}

bool Shape::operator==(const Shape& other) const {
    return dims_ == other.dims_;
}

bool Shape::operator!=(const Shape& other) const {
    return !(*this == other);
}

} // namespace core
} // namespace mini_tensorrt
