/*!
 * @brief Chat request and response protocol interface.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once
#include "echo/inference/backend.hpp"

namespace Echo::Protocol {
    Inference::InferenceRequest parseRequest(const nlohmann::json &body,
                                             const std::string &modelId);
    nlohmann::json completion(const std::string &id, const std::string &model,
                              const std::string &text, const Inference::InferenceResult &result);
    nlohmann::json delta(const std::string &id, const std::string &model,
                         const nlohmann::json &part, const nlohmann::json &finishReason = nullptr);

    // Text/reasoning is streamed. Tool blocks are buffered until complete JSON.
    struct OutputParser {
        OutputParser(bool thinking, bool tools);
        std::vector<nlohmann::json> Push(const std::string &text);
        std::vector<nlohmann::json> Finish();

      private:
        std::vector<nlohmann::json> consume(bool final);
        std::string pending;
        bool thinking;
        bool tools;
        bool reasoning = false;
        const char *toolEnd = nullptr;
        size_t toolIndex = 0;
    };

    nlohmann::json completeParsed(const std::string &id, const std::string &model,
                                  const std::string &text, Inference::InferenceResult result,
                                  OutputParser &parser);
} // namespace Echo::Protocol