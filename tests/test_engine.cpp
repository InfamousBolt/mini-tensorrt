#include "engine/inference_engine.hpp"
#include "model/model.hpp"
#include "layers/dense_layer.hpp"
#include "layers/relu_layer.hpp"
#include "core/tensor.hpp"
#include <iostream>
#include <cassert>
#include <cmath>

using namespace mini_tensorrt;

void test_inference_engine() {
    std::cout << "Testing InferenceEngine..." << std::endl;

    // Create a simple model
    auto model = std::make_unique<model::Model>();

    auto dense = std::make_unique<layers::DenseLayer>(2, 3);

    std::vector<float> w_data = {
        1.0f, 0.0f, 0.5f,
        0.0f, 1.0f, 0.5f
    };
    core::Tensor weights(core::Shape({2, 3}), w_data);
    dense->set_weights(weights);

    std::vector<float> b_data = {0.1f, 0.2f, 0.3f};
    core::Tensor bias(core::Shape({3}), b_data);
    dense->set_bias(bias);

    model->add_layer(std::move(dense));
    model->add_layer(std::make_unique<layers::ReLULayer>());

    engine::InferenceEngine engine(std::move(model));

    // Test single inference
    std::vector<float> input_data = {1.0f, 2.0f};
    core::Tensor input(core::Shape({2}), input_data);

    core::Tensor output = engine.infer(input);

    // Expected:
    // Dense output[0] = 1.0*1.0 + 0.0*2.0 + 0.1 = 1.1
    // Dense output[1] = 0.0*1.0 + 1.0*2.0 + 0.2 = 2.2
    // Dense output[2] = 0.5*1.0 + 0.5*2.0 + 0.3 = 1.8
    // ReLU output = [1.1, 2.2, 1.8]

    assert(output.size() == 3);
    assert(std::abs(output.at(0) - 1.1f) < 1e-5);
    assert(std::abs(output.at(1) - 2.2f) < 1e-5);
    assert(std::abs(output.at(2) - 1.8f) < 1e-5);

    std::cout << "  Single inference test passed!" << std::endl;

    // Test batch inference
    std::vector<core::Tensor> batch_inputs;
    batch_inputs.push_back(input.clone());
    batch_inputs.push_back(input.clone());
    batch_inputs.push_back(input.clone());

    std::vector<core::Tensor> batch_outputs = engine.infer_batch(batch_inputs, false);

    assert(batch_outputs.size() == 3);
    for (const auto& batch_output : batch_outputs) {
        assert(batch_output.size() == 3);
        assert(std::abs(batch_output.at(0) - 1.1f) < 1e-5);
        assert(std::abs(batch_output.at(1) - 2.2f) < 1e-5);
        assert(std::abs(batch_output.at(2) - 1.8f) < 1e-5);
    }

    std::cout << "  Batch inference test passed!" << std::endl;
}

int main() {
    std::cout << "=== Running Engine Tests ===" << std::endl;

    test_inference_engine();

    std::cout << "\nAll engine tests passed!" << std::endl;
    return 0;
}
