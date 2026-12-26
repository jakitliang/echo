/*!
 * @brief OpenVINO GenAI backend factory interface.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <filesystem>

#include "echo/inference/backend.hpp"

namespace Echo::Inference {
    struct NpuContextPlan;

    // modelPath names the original IR model directory; Echo never writes into it.
    std::unique_ptr<InferenceBackend> makeOpenvinoBackend(const std::filesystem::path &modelPath,
                                                          const std::filesystem::path &cacheRoot,
                                                          const json &params,
                                                          const NpuContextPlan &plan);
} // namespace Echo::Inference
