#pragma once

#include "layers/layer.hpp"
#include "core/tensor.hpp"
#include "core/shape.hpp"

namespace mini_tensorrt {
namespace layers {

class ReLULayer : public Layer {
public:
    ReLULayer() = default;

    std::string type() const override { return "relu"; }
    core::Shape input_shape() const override { return core::Shape(); }
    core::Shape output_shape() const override { return core::Shape(); }

    core::Tensor forward(const core::Tensor& input) override;
};

} // namespace layers
} // namespace mini_tensorrt
