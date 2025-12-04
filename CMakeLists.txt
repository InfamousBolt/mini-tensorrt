cmake_minimum_required(VERSION 3.14)
project(mini-tensorrt VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler flags
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -pedantic)
endif()

# Library sources
set(MINI_TENSORRT_SOURCES
    src/core/shape.cpp
    src/core/tensor.cpp
    src/layers/dense_layer.cpp
    src/layers/relu_layer.cpp
    src/model/model.cpp
    src/model/model_loader.cpp
    src/engine/inference_engine.cpp
    src/utils/timer.cpp
    src/utils/profiler.cpp
)

# Create library
add_library(mini_tensorrt ${MINI_TENSORRT_SOURCES})

target_include_directories(mini_tensorrt
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

# Threading support
find_package(Threads REQUIRED)
target_link_libraries(mini_tensorrt PUBLIC Threads::Threads)

# Benchmark application
add_executable(benchmark apps/benchmark.cpp)
target_link_libraries(benchmark PRIVATE mini_tensorrt)

# Tests
option(BUILD_TESTS "Build tests" ON)

if(BUILD_TESTS)
    enable_testing()

    add_executable(test_tensor tests/test_tensor.cpp)
    target_link_libraries(test_tensor PRIVATE mini_tensorrt)
    add_test(NAME test_tensor COMMAND test_tensor)

    add_executable(test_layers tests/test_layers.cpp)
    target_link_libraries(test_layers PRIVATE mini_tensorrt)
    add_test(NAME test_layers COMMAND test_layers)

    add_executable(test_model tests/test_model.cpp)
    target_link_libraries(test_model PRIVATE mini_tensorrt)
    add_test(NAME test_model COMMAND test_model)

    add_executable(test_engine tests/test_engine.cpp)
    target_link_libraries(test_engine PRIVATE mini_tensorrt)
    add_test(NAME test_engine COMMAND test_engine)
endif()

# Installation
install(TARGETS mini_tensorrt benchmark
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY include/
    DESTINATION include
    FILES_MATCHING PATTERN "*.hpp"
)
