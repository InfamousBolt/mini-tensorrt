#pragma once

#include "layers/layer.hpp"
#include "core/tensor.hpp"
#include "core/shape.hpp"

namespace mini_tensorrt {
namespace layers {

class DenseLayer : public Layer {
public:
    DenseLayer(size_t in_features, size_t out_features);

    void set_weights(const core::Tensor& weights);
    void set_bias(const core::Tensor& bias);

    std::string type() const override { return "dense"; }
    core::Shape input_shape() const override;
    core::Shape output_shape() const override;

    core::Tensor forward(const core::Tensor& input) override;

private:
    size_t in_features_;
    size_t out_features_;
    core::Tensor weights_;  // Shape: [in_features, out_features]
    core::Tensor bias_;     // Shape: [out_features]
};

} // namespace layers
} // namespace mini_tensorrt
