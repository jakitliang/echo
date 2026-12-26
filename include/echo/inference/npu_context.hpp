/*!
 * @brief NPU context budgets and load plans.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include "echo/inference/backend.hpp"

namespace Echo::Inference {

    size_t positiveContextLength(const json &value);

    struct NpuContextPlan {
        size_t Prompt;
        size_t Response;
        size_t KvSlots;

        // GenAI reserves one generation slot and calculates its budget from the properties.
        size_t RequestCapacity() const;

        bool operator==(const NpuContextPlan &other) const;
    };

    NpuContextPlan planNpuContext(const json &config, std::optional<size_t> modelLimit,
                                  std::optional<size_t> requestBudget = std::nullopt);

} // namespace Echo::Inference
