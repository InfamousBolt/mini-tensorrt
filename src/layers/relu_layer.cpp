#include "layers/relu_layer.hpp"
#include <algorithm>

namespace mini_tensorrt {
namespace layers {

core::Tensor ReLULayer::forward(const core::Tensor& input) {
    core::Tensor output = input.clone();

    for (size_t i = 0; i < output.size(); ++i) {
        output.data()[i] = std::max(0.0f, output.data()[i]);
    }

    return output;
}

} // namespace layers
} // namespace mini_tensorrt
