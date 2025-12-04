#include "engine/inference_engine.hpp"
#include <thread>
#include <future>

namespace mini_tensorrt {
namespace engine {

InferenceEngine::InferenceEngine(std::unique_ptr<model::Model> model)
    : model_(std::move(model)) {}

core::Tensor InferenceEngine::infer(const core::Tensor& input) {
    return model_->forward(input);
}

std::vector<core::Tensor> InferenceEngine::infer_batch(const std::vector<core::Tensor>& inputs,
                                                        bool parallel) {
    std::vector<core::Tensor> outputs;
    outputs.reserve(inputs.size());

    if (!parallel || inputs.size() < 2) {
        // Sequential execution
        for (const auto& input : inputs) {
            outputs.push_back(model_->forward(input));
        }
    } else {
        // Parallel execution using threads
        std::vector<std::future<core::Tensor>> futures;
        futures.reserve(inputs.size());

        for (const auto& input : inputs) {
            futures.push_back(std::async(std::launch::async, [this, &input]() {
                return model_->forward(input);
            }));
        }

        for (auto& future : futures) {
            outputs.push_back(future.get());
        }
    }

    return outputs;
}

} // namespace engine
} // namespace mini_tensorrt
