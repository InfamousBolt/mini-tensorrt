#pragma once

#include "layers/layer.hpp"
#include "core/tensor.hpp"
#include <vector>
#include <memory>

namespace mini_tensorrt {
namespace model {

class Model {
public:
    Model() = default;

    void add_layer(std::unique_ptr<layers::Layer> layer);

    core::Tensor forward(const core::Tensor& input);

    size_t num_layers() const { return layers_.size(); }
    const layers::Layer* get_layer(size_t index) const;

private:
    std::vector<std::unique_ptr<layers::Layer>> layers_;
};

} // namespace model
} // namespace mini_tensorrt
