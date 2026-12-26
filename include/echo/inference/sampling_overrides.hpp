/*!
 * @brief Sampling overrides shared by inference backends.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include "echo/inference/backend.hpp"

namespace Echo::Inference {

    template <typename Config>
    void applySamplingOverrides(Config &config, const InferenceRequest &request) {
        if (request.Temperature) {
            const auto temperature = *request.Temperature;
            config.do_sample = temperature > 0;
            // GenAI's sampling temperature must be positive; zero selects greedy decoding.
            config.temperature = config.do_sample ? static_cast<float>(temperature) : 1.0f;
        }
        if (request.TopP) {
            config.top_p = static_cast<float>(*request.TopP);
        }
    }

} // namespace Echo::Inference
