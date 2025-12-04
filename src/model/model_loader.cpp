#include "model/model_loader.hpp"
#include "layers/dense_layer.hpp"
#include "layers/relu_layer.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <filesystem>

// Simple JSON parsing - for production use, consider nlohmann/json
#include <regex>
#include <map>

namespace mini_tensorrt {
namespace model {

namespace {

// Simple JSON value parser (basic implementation)
class SimpleJSON {
public:
    std::map<std::string, std::string> parse_object(const std::string& json) {
        std::map<std::string, std::string> result;

        // Remove whitespace and braces
        std::string cleaned = json;
        cleaned.erase(std::remove_if(cleaned.begin(), cleaned.end(), ::isspace), cleaned.end());

        // Simple key-value extraction
        std::regex pair_regex(R"regex("([^"]+)"\s*:\s*([^,}]+))regex");
        std::smatch match;
        std::string::const_iterator searchStart(json.cbegin());

        while (std::regex_search(searchStart, json.cend(), match, pair_regex)) {
            std::string key = match[1].str();
            std::string value = match[2].str();

            // Trim whitespace
            value.erase(0, value.find_first_not_of(" \t\n\r"));
            value.erase(value.find_last_not_of(" \t\n\r") + 1);

            // Remove quotes from string values
            if (!value.empty() && value[0] == '"' && value.back() == '"') {
                value = value.substr(1, value.length() - 2);
            }

            result[key] = value;
            searchStart = match.suffix().first;
        }

        return result;
    }
};

std::string read_file(const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filepath);
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

std::vector<std::map<std::string, std::string>> parse_layers(const std::string& json_content) {
    std::vector<std::map<std::string, std::string>> layers;

    // Find layers array
    size_t layers_start = json_content.find("\"layers\"");
    if (layers_start == std::string::npos) {
        throw std::runtime_error("No layers found in JSON");
    }

    size_t array_start = json_content.find('[', layers_start);
    size_t array_end = json_content.rfind(']');

    if (array_start == std::string::npos || array_end == std::string::npos) {
        throw std::runtime_error("Invalid layers array");
    }

    std::string layers_content = json_content.substr(array_start + 1, array_end - array_start - 1);

    // Parse each layer object
    int brace_count = 0;
    size_t obj_start = 0;
    bool in_object = false;

    for (size_t i = 0; i < layers_content.length(); ++i) {
        if (layers_content[i] == '{') {
            if (!in_object) {
                obj_start = i;
                in_object = true;
            }
            brace_count++;
        } else if (layers_content[i] == '}') {
            brace_count--;
            if (brace_count == 0 && in_object) {
                std::string obj = layers_content.substr(obj_start, i - obj_start + 1);
                SimpleJSON parser;
                layers.push_back(parser.parse_object(obj));
                in_object = false;
            }
        }
    }

    return layers;
}

} // anonymous namespace

std::unique_ptr<Model> ModelLoader::load_from_json(const std::string& json_path,
                                                    const std::string& weights_dir) {
    std::string json_content = read_file(json_path);

    auto layers_config = parse_layers(json_content);

    auto model = std::make_unique<Model>();

    std::filesystem::path json_file_path(json_path);
    std::filesystem::path base_dir = weights_dir.empty()
        ? json_file_path.parent_path()
        : std::filesystem::path(weights_dir);

    for (const auto& layer_config : layers_config) {
        std::string type = layer_config.at("type");

        if (type == "dense") {
            size_t in_features = std::stoull(layer_config.at("in_features"));
            size_t out_features = std::stoull(layer_config.at("out_features"));

            auto dense_layer = std::make_unique<layers::DenseLayer>(in_features, out_features);

            if (layer_config.count("weights_file")) {
                std::string weights_file = layer_config.at("weights_file");
                std::filesystem::path weights_path = base_dir / weights_file;

                core::Tensor weights = load_binary_weights(
                    weights_path.string(),
                    core::Shape({in_features, out_features})
                );
                dense_layer->set_weights(weights);
            }

            if (layer_config.count("bias_file")) {
                std::string bias_file = layer_config.at("bias_file");
                std::filesystem::path bias_path = base_dir / bias_file;

                core::Tensor bias = load_binary_weights(
                    bias_path.string(),
                    core::Shape({out_features})
                );
                dense_layer->set_bias(bias);
            }

            model->add_layer(std::move(dense_layer));

        } else if (type == "relu") {
            model->add_layer(std::make_unique<layers::ReLULayer>());
        } else {
            throw std::runtime_error("Unknown layer type: " + type);
        }
    }

    return model;
}

core::Tensor ModelLoader::load_binary_weights(const std::string& filepath, const core::Shape& shape) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open weight file: " + filepath);
    }

    file.seekg(0, std::ios::end);
    size_t file_size = file.tellg();
    file.seekg(0, std::ios::beg);

    size_t expected_size = shape.size();
    size_t expected_bytes = expected_size * sizeof(float);
    if (file_size != expected_bytes) {
        throw std::runtime_error("Weight file size mismatch: " + filepath);
    }

    std::vector<float> data(expected_size);
    file.read(reinterpret_cast<char*>(data.data()), expected_bytes);

    return core::Tensor(shape, data);
}

} // namespace model
} // namespace mini_tensorrt
