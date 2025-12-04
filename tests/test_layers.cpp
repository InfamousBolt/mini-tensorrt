#include "layers/dense_layer.hpp"
#include "layers/relu_layer.hpp"
#include "core/tensor.hpp"
#include <iostream>
#include <cassert>
#include <cmath>

using namespace mini_tensorrt;

void test_dense_layer() {
    std::cout << "Testing DenseLayer..." << std::endl;

    // Create a simple dense layer: 3 -> 2
    layers::DenseLayer dense(3, 2);

    // Set simple weights and bias
    std::vector<float> w_data = {
        1.0f, 0.0f,  // input feature 0
        0.0f, 1.0f,  // input feature 1
        0.5f, 0.5f   // input feature 2
    };
    core::Tensor weights(core::Shape({3, 2}), w_data);
    dense.set_weights(weights);

    std::vector<float> b_data = {0.1f, 0.2f};
    core::Tensor bias(core::Shape({2}), b_data);
    dense.set_bias(bias);

    // Test single sample forward pass
    std::vector<float> input_data = {1.0f, 2.0f, 3.0f};
    core::Tensor input(core::Shape({3}), input_data);

    core::Tensor output = dense.forward(input);

    // Expected output:
    // output[0] = 1.0*1.0 + 0.0*2.0 + 0.5*3.0 + 0.1 = 1.0 + 0.0 + 1.5 + 0.1 = 2.6
    // output[1] = 0.0*1.0 + 1.0*2.0 + 0.5*3.0 + 0.2 = 0.0 + 2.0 + 1.5 + 0.2 = 3.7

    assert(output.shape().ndim() == 2);
    assert(output.shape().dim(0) == 1);  // batch size
    assert(output.shape().dim(1) == 2);  // output features

    assert(std::abs(output.at(0) - 2.6f) < 1e-5);
    assert(std::abs(output.at(1) - 3.7f) < 1e-5);

    std::cout << "  DenseLayer tests passed!" << std::endl;
}

void test_relu_layer() {
    std::cout << "Testing ReLULayer..." << std::endl;

    layers::ReLULayer relu;

    std::vector<float> input_data = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    core::Tensor input(core::Shape({5}), input_data);

    core::Tensor output = relu.forward(input);

    // Expected output: [0.0, 0.0, 0.0, 1.0, 2.0]
    assert(output.size() == 5);
    assert(std::abs(output.at(0) - 0.0f) < 1e-6);
    assert(std::abs(output.at(1) - 0.0f) < 1e-6);
    assert(std::abs(output.at(2) - 0.0f) < 1e-6);
    assert(std::abs(output.at(3) - 1.0f) < 1e-6);
    assert(std::abs(output.at(4) - 2.0f) < 1e-6);

    std::cout << "  ReLULayer tests passed!" << std::endl;
}

int main() {
    std::cout << "=== Running Layer Tests ===" << std::endl;

    test_dense_layer();
    test_relu_layer();

    std::cout << "\nAll layer tests passed!" << std::endl;
    return 0;
}
