#include "layers/dense_layer.hpp"
#include <stdexcept>

namespace mini_tensorrt {
namespace layers {

DenseLayer::DenseLayer(size_t in_features, size_t out_features)
    : in_features_(in_features), out_features_(out_features),
      weights_(core::Shape({in_features, out_features})),
      bias_(core::Shape({out_features})) {
    weights_.zeros();
    bias_.zeros();
}

void DenseLayer::set_weights(const core::Tensor& weights) {
    if (weights.shape() != weights_.shape()) {
        throw std::invalid_argument("Weight shape mismatch");
    }
    weights_ = weights.clone();
}

void DenseLayer::set_bias(const core::Tensor& bias) {
    if (bias.shape() != bias_.shape()) {
        throw std::invalid_argument("Bias shape mismatch");
    }
    bias_ = bias.clone();
}

core::Shape DenseLayer::input_shape() const {
    return core::Shape({in_features_});
}

core::Shape DenseLayer::output_shape() const {
    return core::Shape({out_features_});
}

core::Tensor DenseLayer::forward(const core::Tensor& input) {
    // Input shape: [batch, in_features] or [in_features]
    // Weights shape: [in_features, out_features]
    // Output shape: [batch, out_features] or [out_features]

    const auto& in_shape = input.shape();
    size_t batch_size = 1;
    size_t input_features = 0;

    if (in_shape.ndim() == 1) {
        // Single sample: [in_features]
        input_features = in_shape.dim(0);
    } else if (in_shape.ndim() == 2) {
        // Batch: [batch, in_features]
        batch_size = in_shape.dim(0);
        input_features = in_shape.dim(1);
    } else {
        throw std::invalid_argument("Dense layer expects 1D or 2D input");
    }

    if (input_features != in_features_) {
        throw std::invalid_argument("Input feature size mismatch");
    }

    // Create output tensor
    core::Tensor output(core::Shape({batch_size, out_features_}));

    // Matrix multiplication: output = input @ weights + bias
    for (size_t b = 0; b < batch_size; ++b) {
        for (size_t j = 0; j < out_features_; ++j) {
            float sum = 0.0f;
            for (size_t i = 0; i < in_features_; ++i) {
                size_t input_idx = b * in_features_ + i;
                size_t weight_idx = i * out_features_ + j;
                sum += input.data()[input_idx] * weights_.data()[weight_idx];
            }
            output.data()[b * out_features_ + j] = sum + bias_.data()[j];
        }
    }

    return output;
}

} // namespace layers
} // namespace mini_tensorrt
