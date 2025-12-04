#include "engine/inference_engine.hpp"
#include "model/model_loader.hpp"
#include "utils/timer.hpp"
#include "utils/profiler.hpp"
#include <iostream>
#include <iomanip>
#include <vector>

using namespace mini_tensorrt;

void print_usage(const char* prog_name) {
    std::cout << "Usage: " << prog_name << " <model.json> [options]" << std::endl;
    std::cout << "Options:" << std::endl;
    std::cout << "  --warmup <N>       Number of warmup iterations (default: 10)" << std::endl;
    std::cout << "  --iterations <N>   Number of benchmark iterations (default: 100)" << std::endl;
    std::cout << "  --batch <N>        Batch size (default: 1)" << std::endl;
    std::cout << "  --input-size <N>   Input feature size (default: 4)" << std::endl;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string model_path = argv[1];
    int warmup_iters = 10;
    int bench_iters = 100;
    int batch_size = 1;
    int input_size = 4;

    // Parse command line arguments
    for (int i = 2; i < argc; i += 2) {
        if (i + 1 >= argc) break;

        std::string arg = argv[i];
        if (arg == "--warmup") {
            warmup_iters = std::atoi(argv[i + 1]);
        } else if (arg == "--iterations") {
            bench_iters = std::atoi(argv[i + 1]);
        } else if (arg == "--batch") {
            batch_size = std::atoi(argv[i + 1]);
        } else if (arg == "--input-size") {
            input_size = std::atoi(argv[i + 1]);
        }
    }

    try {
        std::cout << "Loading model from: " << model_path << std::endl;
        auto model = model::ModelLoader::load_from_json(model_path);

        std::cout << "Creating inference engine..." << std::endl;
        engine::InferenceEngine engine(std::move(model));

        std::cout << "\n=== Benchmark Configuration ===" << std::endl;
        std::cout << "Model: " << model_path << std::endl;
        std::cout << "Warmup iterations: " << warmup_iters << std::endl;
        std::cout << "Benchmark iterations: " << bench_iters << std::endl;
        std::cout << "Batch size: " << batch_size << std::endl;
        std::cout << "Input size: " << input_size << std::endl;

        // Create dummy input
        core::Tensor input(core::Shape({static_cast<size_t>(input_size)}));
        for (size_t i = 0; i < input.size(); ++i) {
            input.data()[i] = static_cast<float>(i) * 0.1f;
        }

        // Warmup
        std::cout << "\n=== Warmup Phase ===" << std::endl;
        for (int i = 0; i < warmup_iters; ++i) {
            auto output = engine.infer(input);
        }
        std::cout << "Warmup completed." << std::endl;

        // Benchmark
        std::cout << "\n=== Benchmark Phase ===" << std::endl;
        utils::Timer timer;
        timer.start();

        for (int i = 0; i < bench_iters; ++i) {
            auto output = engine.infer(input);
        }

        timer.stop();

        double total_time_ms = timer.elapsed_ms();
        double avg_time_ms = total_time_ms / bench_iters;
        double throughput = 1000.0 / avg_time_ms;

        std::cout << "\n=== Results ===" << std::endl;
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "Total time: " << total_time_ms << " ms" << std::endl;
        std::cout << "Average latency: " << avg_time_ms << " ms" << std::endl;
        std::cout << "Throughput: " << std::setprecision(1) << throughput << " inferences/sec" << std::endl;

        // Batch benchmark if batch_size > 1
        if (batch_size > 1) {
            std::cout << "\n=== Batch Benchmark (size=" << batch_size << ") ===" << std::endl;

            std::vector<core::Tensor> batch_inputs;
            for (int i = 0; i < batch_size; ++i) {
                batch_inputs.push_back(input.clone());
            }

            // Warmup
            for (int i = 0; i < warmup_iters; ++i) {
                auto outputs = engine.infer_batch(batch_inputs, false);
            }

            // Benchmark
            timer.reset();
            timer.start();

            for (int i = 0; i < bench_iters; ++i) {
                auto outputs = engine.infer_batch(batch_inputs, false);
            }

            timer.stop();

            total_time_ms = timer.elapsed_ms();
            avg_time_ms = total_time_ms / bench_iters;
            throughput = (1000.0 * batch_size) / avg_time_ms;

            std::cout << std::fixed << std::setprecision(3);
            std::cout << "Total time: " << total_time_ms << " ms" << std::endl;
            std::cout << "Average latency (per batch): " << avg_time_ms << " ms" << std::endl;
            std::cout << "Throughput: " << std::setprecision(1) << throughput << " inferences/sec" << std::endl;
        }

        std::cout << "\nBenchmark completed successfully!" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
