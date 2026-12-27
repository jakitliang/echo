/*!
 * @brief Chat request and response protocol interface.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once
#include "echo/chat/runtime.hpp"

namespace Echo::Protocol {
    Inference::InferenceRequest parseRequest(const nlohmann::json &body,
                                             const std::string &modelId);
    nlohmann::json completion(const std::string &id, const std::string &model,
                              const std::string &text, const Inference::InferenceResult &result);
    nlohmann::json delta(const std::string &id, const std::string &model,
                         const nlohmann::json &part, const nlohmann::json &finishReason = nullptr);

    nlohmann::json completeParsed(const std::string &id, const std::string &model,
                                  const std::string &text, Inference::InferenceResult result,
                                  Chat::SelectedDecoder &parser);
} // namespace Echo::Protocol