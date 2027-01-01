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

    void Encoder::normalizeToolHistory(Inference::InferenceRequest &request) {
        for (auto &message : request.Messages) {
            if (!message.contains("tool_calls")) continue;
            auto &calls = message.at("tool_calls");
            if (message.at("role") != "assistant" || !calls.is_array())
                throw std::invalid_argument("Expected assistant tool_calls array");
            for (auto &call : calls) {
                if (!call.is_object() || !call.contains("function") || !call.at("function").is_object())
                    throw std::invalid_argument("Invalid tool call history");
                auto &function = call.at("function");
                if (!function.contains("name") || !function.at("name").is_string() ||
                    !function.contains("arguments"))
                    throw std::invalid_argument("Tool history requires a name and arguments");
                auto &arguments = function.at("arguments");
                if (arguments.is_string())
                    arguments = json::parse(arguments.get_ref<const std::string &>(), nullptr, false);
                if (!arguments.is_object())
                    throw std::invalid_argument("Tool arguments must be a JSON object");
            }
        }
    }

    Decoder::Decoder(const Inference::InferenceRequest &request)
        : thinking(!request.ThinkingExplicit || request.Thinking), tools(request.Tools) {}

    namespace {
        bool matchesType(const json &value, const json &type) {
            if (type == "string") return value.is_string();
            if (type == "integer") return value.is_number_integer();
            if (type == "number") return value.is_number();
            if (type == "boolean") return value.is_boolean();
            if (type == "array") return value.is_array();
            if (type == "object") return value.is_object();
            if (type == "null") return value.is_null();
            return type.is_null();
        }

        json decodeJson(std::string_view payload) {
            return json::array({json::parse(payload)});
        }
    }

    json Decoder::parseToolValue(std::string_view value, const json &properties,
                                 const std::string &name) {
        json type;
        if (properties.is_object() && properties.contains(name) &&
            properties.at(name).is_object() && properties.at(name).contains("type"))
            type = properties.at(name).at("type");
        if (type == "string") return std::string(value);
        auto parsed = json::parse(value, nullptr, false);
        if (!parsed.is_discarded() &&
            (type.is_array() ? std::any_of(type.begin(), type.end(), [&](const json &item) {
                 return matchesType(parsed, item);
             }) : matchesType(parsed, type)))
            return parsed;
        if (type.is_null() || (type.is_array() &&
            std::find(type.begin(), type.end(), "string") != type.end()))
            return std::string(value);
        throw std::invalid_argument("Generated tool argument has an invalid type: " + name);
    }

    std::vector<json> Decoder::Push(const std::string &text) {
        return decode(text, false, decodeJson);
    }

    std::vector<json> Decoder::Finish() {
        return decode({}, true, decodeJson);
    }
} // namespace Echo::Chat
