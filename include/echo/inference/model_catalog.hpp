/*!
 * @brief Model catalog and lookup interface.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <filesystem>
#include <optional>
#include <vector>

#include "echo/inference/npu_context.hpp"
#include "echo/inference/model_library.hpp"

namespace Echo::Inference {

    struct ModelSpec {
        std::string Id;
        std::filesystem::path Path;
        bool ThinkingRequired;
        bool SupportsThinking;
        bool SupportsTools;
        size_t ContextCapacity;
        size_t DefaultContext;
        size_t ModelContextLength;
        std::filesystem::path CacheDir;
        json Params;
        std::string Tag{};

        NpuContextPlan PlanFor(size_t budget) const;
    };

    void applyModelThinking(const ModelSpec &model, InferenceRequest &request);

    void validateModelTools(const ModelSpec &model, const InferenceRequest &request);

    std::optional<size_t> readInstalledContextLimit(const std::filesystem::path &dir,
                                                    bool requirePositionLimit = false);

    json modelSpecToJson(const ModelSpec &model);

    std::vector<ModelSpec> readLibraryModelList(const json &document,
                                                std::optional<size_t> defaultOverride,
                                                const std::filesystem::path &library);

    std::vector<ModelSpec> readModelCatalog(const std::filesystem::path &filename,
                                            std::optional<size_t> defaultOverride = std::nullopt,
                                            const std::filesystem::path &libraryOverride = {});

} // namespace Echo::Inference
