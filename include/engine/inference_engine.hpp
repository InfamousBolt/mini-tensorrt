#pragma once

#include "model/model.hpp"
#include "core/tensor.hpp"
#include <memory>
#include <vector>

namespace mini_tensorrt {
namespace engine {

class InferenceEngine {
public:
    explicit InferenceEngine(std::unique_ptr<model::Model> model);

    core::Tensor infer(const core::Tensor& input);

    std::vector<core::Tensor> infer_batch(const std::vector<core::Tensor>& inputs,
                                           bool parallel = false);

    const model::Model* get_model() const { return model_.get(); }

private:
    std::unique_ptr<model::Model> model_;
};

} // namespace engine
} // namespace mini_tensorrt
