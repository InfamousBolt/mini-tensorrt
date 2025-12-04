#pragma once

#include "core/tensor.hpp"
#include "core/shape.hpp"
#include <string>
#include <memory>

namespace mini_tensorrt {
namespace layers {

class Layer {
public:
    virtual ~Layer() = default;

    virtual std::string type() const = 0;
    virtual core::Shape input_shape() const = 0;
    virtual core::Shape output_shape() const = 0;

    virtual core::Tensor forward(const core::Tensor& input) = 0;
};

} // namespace layers
} // namespace mini_tensorrt
