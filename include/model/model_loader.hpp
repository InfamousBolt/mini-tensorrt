#pragma once

#include "model/model.hpp"
#include <string>
#include <memory>

namespace mini_tensorrt {
namespace model {

class ModelLoader {
public:
    static std::unique_ptr<Model> load_from_json(const std::string& json_path,
                                                  const std::string& weights_dir = "");

private:
    static core::Tensor load_binary_weights(const std::string& filepath, const core::Shape& shape);
};

} // namespace model
} // namespace mini_tensorrt
