#include "model/model.hpp"
#include "layers/dense_layer.hpp"
#include "layers/relu_layer.hpp"
#include "core/tensor.hpp"
#include <iostream>
#include <cassert>
#include <cmath>

using namespace mini_tensorrt;

void test_model() {
    std::cout << "Testing Model..." << std::endl;

    // Create a simple network: 3 -> Dense(2) -> ReLU
    model::Model model;

    auto dense = std::make_unique<layers::DenseLayer>(3, 2);

    // Set weights
    std::vector<float> w_data = {
        1.0f, -1.0f,  // input feature 0
        0.0f,  1.0f,  // input feature 1
        0.5f,  0.5f   // input feature 2
    };
    core::Tensor weights(core::Shape({3, 2}), w_data);
    dense->set_weights(weights);

    std::vector<float> b_data = {-1.5f, 0.0f};
    core::Tensor bias(core::Shape({2}), b_data);
    dense->set_bias(bias);

    model.add_layer(std::move(dense));
    model.add_layer(std::make_unique<layers::ReLULayer>());

    // Test forward pass
    std::vector<float> input_data = {1.0f, 2.0f, 3.0f};
    core::Tensor input(core::Shape({3}), input_data);

    core::Tensor output = model.forward(input);

    // Expected:
    // Dense output[0] = 1.0*1.0 + 0.0*2.0 + 0.5*3.0 - 1.5 = 1.0 + 1.5 - 1.5 = 1.0
    // Dense output[1] = -1.0*1.0 + 1.0*2.0 + 0.5*3.0 + 0.0 = -1.0 + 2.0 + 1.5 = 2.5
    // ReLU output = [1.0, 2.5]

    assert(output.size() == 2);
    assert(std::abs(output.at(0) - 1.0f) < 1e-5);
    assert(std::abs(output.at(1) - 2.5f) < 1e-5);

    // Test with negative dense output
    std::vector<float> input_data2 = {0.0f, 0.0f, 0.0f};
    core::Tensor input2(core::Shape({3}), input_data2);

    core::Tensor output2 = model.forward(input2);

    // Dense output = [-1.5, 0.0]
    // ReLU output = [0.0, 0.0]
    assert(std::abs(output2.at(0) - 0.0f) < 1e-5);
    assert(std::abs(output2.at(1) - 0.0f) < 1e-5);

    std::cout << "  Model tests passed!" << std::endl;
}

int main() {
    std::cout << "=== Running Model Tests ===" << std::endl;

    test_model();

    std::cout << "\nAll model tests passed!" << std::endl;
    return 0;
}
