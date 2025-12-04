#include "model/model.hpp"

namespace mini_tensorrt {
namespace model {

void Model::add_layer(std::unique_ptr<layers::Layer> layer) {
    layers_.push_back(std::move(layer));
}

core::Tensor Model::forward(const core::Tensor& input) {
    if (layers_.empty()) {
        return input.clone();
    }

    core::Tensor current = input.clone();
    for (const auto& layer : layers_) {
        current = layer->forward(current);
    }

    return current;
}

const layers::Layer* Model::get_layer(size_t index) const {
    if (index >= layers_.size()) {
        return nullptr;
    }
    return layers_[index].get();
}

} // namespace model
} // namespace mini_tensorrt
