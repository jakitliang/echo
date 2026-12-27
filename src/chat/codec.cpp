/*!
 * @brief Default chat encoder and decoder implementation.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include "decoder.inl"

namespace Echo::Chat {
    void Encoder::Prepare(Inference::InferenceRequest &request, Capabilities capabilities) const {
        if (!request.ThinkingExplicit &&
            (!capabilities.SupportsThinking || capabilities.ThinkingRequired)) {
            request.Thinking = capabilities.ThinkingRequired;
            request.ThinkingExplicit = true;
        }
        if (request.ThinkingExplicit && request.Thinking && !capabilities.SupportsThinking)
            throw std::invalid_argument("Selected model does not support thinking");
        if (request.ThinkingExplicit && !request.Thinking && capabilities.ThinkingRequired)
            throw std::invalid_argument("Selected model requires native thinking; cannot disable it");
        if (!capabilities.SupportsTools &&
            (!request.Tools.empty() ||
             std::any_of(request.Messages.begin(), request.Messages.end(), [](const auto &message) {
                 return message.at("role") == "tool" || message.contains("tool_calls");
             })))
            throw std::invalid_argument("Selected model does not support tools");
    }

    Decoder::Decoder(const Inference::InferenceRequest &request)
        : thinking(!request.ThinkingExplicit || request.Thinking), tools(request.Tools) {}

    namespace {
        json decodeJson(std::string_view payload) {
            return json::parse(payload);
        }
    }

    std::vector<json> Decoder::Push(const std::string &text) {
        return decode(text, false, decodeJson);
    }

    std::vector<json> Decoder::Finish() {
        return decode({}, true, decodeJson);
    }
} // namespace Echo::Chat
