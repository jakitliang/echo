/*!
 * @brief Core chat request and result operations.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <cmath>
#include <utility>

#include "echo/core/request.hpp"

namespace Echo::Core {

    RequestError::RequestError(const std::string &message) : std::runtime_error(message) {}

    GenerationRequest makeRequest(std::string model, std::vector<Message> messages,
                                  const RequestOptions &options) {
        if (model.empty()) {
            throw RequestError("model must not be empty");
        }
        if (messages.empty()) {
            throw RequestError("messages must not be empty");
        }
        for (const auto &message : messages) {
            if (message.Role != "system" && message.Role != "user" && message.Role != "assistant") {
                throw RequestError("only text system, user and assistant messages are supported");
            }
        }

        GenerationRequest request;
        request.Model = std::move(model);
        request.Messages = std::move(messages);
        request.Thinking = options.Thinking.value_or(false);
        request.Stream = options.Stream;
        request.MaxOutputTokens = options.MaxOutputTokens.value_or(512);
        request.Temperature = options.Temperature.value_or(0.0);

        if (request.MaxOutputTokens == 0 || request.MaxOutputTokens > 32768) {
            throw RequestError("output token limit must be between 1 and 32768");
        }
        if (!std::isfinite(request.Temperature) || request.Temperature < 0.0 ||
            request.Temperature > 2.0) {
            throw RequestError("temperature must be finite and between 0 and 2");
        }
        return request;
    }

} // namespace Echo::Core