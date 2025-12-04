#include "core/tensor.hpp"
#include "core/shape.hpp"
#include <iostream>
#include <cassert>
#include <cmath>

using namespace mini_tensorrt::core;

void test_shape() {
    std::cout << "Testing Shape..." << std::endl;

    Shape s1({2, 3, 4});
    assert(s1.ndim() == 3);
    assert(s1.dim(0) == 2);
    assert(s1.dim(1) == 3);
    assert(s1.dim(2) == 4);
    assert(s1.size() == 24);

    Shape s2({2, 3, 4});
    assert(s1 == s2);

    Shape s3({2, 3});
    assert(s1 != s3);

    std::cout << "  Shape tests passed!" << std::endl;
}

void test_tensor() {
    std::cout << "Testing Tensor..." << std::endl;

    // Test construction
    Tensor t1(Shape({2, 3}));
    assert(t1.size() == 6);

    // Test zeros
    t1.zeros();
    for (size_t i = 0; i < t1.size(); ++i) {
        assert(std::abs(t1.at(i) - 0.0f) < 1e-6);
    }

    // Test ones
    t1.ones();
    for (size_t i = 0; i < t1.size(); ++i) {
        assert(std::abs(t1.at(i) - 1.0f) < 1e-6);
    }

    // Test fill
    t1.fill(3.14f);
    for (size_t i = 0; i < t1.size(); ++i) {
        assert(std::abs(t1.at(i) - 3.14f) < 1e-6);
    }

    // Test clone
    Tensor t2 = t1.clone();
    assert(t2.size() == t1.size());
    for (size_t i = 0; i < t1.size(); ++i) {
        assert(std::abs(t2.at(i) - t1.at(i)) < 1e-6);
    }

    // Test construction with data
    std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
    Tensor t3(Shape({4}), data);
    assert(t3.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        assert(std::abs(t3.at(i) - data[i]) < 1e-6);
    }

    std::cout << "  Tensor tests passed!" << std::endl;
}

int main() {
    std::cout << "=== Running Tensor Tests ===" << std::endl;

    test_shape();
    test_tensor();

    std::cout << "\nAll tensor tests passed!" << std::endl;
    return 0;
}
