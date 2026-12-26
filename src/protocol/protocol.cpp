/*!
 * @brief Chat request parsing and validation.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "echo/protocol/protocol.hpp"

namespace Echo::Protocol {
    using nlohmann::json;
    namespace {
        void require(bool condition, const char *message) {
            if (!condition) throw std::invalid_argument(message);
        }
    } // namespace

    Inference::InferenceRequest parseRequest(const json &body, const std::string &modelId) {
        require(body.is_object(), "Request must be a JSON object");
        require(body.value("model", modelId) == modelId, "Unknown model");
        Inference::InferenceRequest request;
        require(!body.contains("context_budget"),
                "context_budget is no longer supported; use num_ctx or omit it for Auto");
        if (body.contains("num_ctx")) {
            require(body["num_ctx"].is_number_integer() && body["num_ctx"] > 0 &&
                        body["num_ctx"] <= 2147483647,
                    "num_ctx must be a positive integer <= 2147483647");
            request.NumCtx = body["num_ctx"].get<size_t>();
        }
        require(body.contains("messages") && body["messages"].is_array() &&
                    !body["messages"].empty(),
                "messages must be a nonempty array");
        request.Messages = body["messages"];
        for (auto &message : request.Messages) {
            require(message.is_object(), "Invalid message");
            const auto role = message.value("role", std::string{});
            require(role == "system" || role == "user" || role == "assistant" || role == "tool",
                    "Unsupported message role");
            require((message.contains("content") &&
                     (message["content"].is_string() ||
                      (role == "assistant" && message["content"].is_null()))) ||
                        (role == "assistant" && message.contains("tool_calls")),
                    "Only text messages and assistant tool calls are supported");
            // Never replay private reasoning as new instructions or template state.
            require(role == "assistant" ||
                        (!message.contains("reasoning_content") && !message.contains("reasoning")),
                    "Private reasoning fields are only valid on assistant history");
            message.erase("reasoning_content");
            message.erase("reasoning");
        }
        if (body.contains("stream")) require(body["stream"].is_boolean(), "stream must be boolean");
        if (body.contains("n")) require(body["n"] == 1, "Only n=1 is supported");
        if (body.contains("enable_thinking")) {
            require(body["enable_thinking"].is_boolean(), "enable_thinking must be boolean");
            request.Thinking = body["enable_thinking"].get<bool>();
            request.ThinkingExplicit = true;
        }
        if (body.contains("chat_template_kwargs")) {
            const auto &options = body["chat_template_kwargs"];
            require(options.is_object(), "chat_template_kwargs must be an object");
            for (const auto &item : options.items()) {
                require(item.key() == "enable_thinking", "Unsupported template option");
            }
            if (options.contains("enable_thinking")) {
                require(options["enable_thinking"].is_boolean(), "enable_thinking must be boolean");
                if (body.contains("enable_thinking"))
                    require(body["enable_thinking"] == options["enable_thinking"],
                            "Conflicting thinking settings");
                request.Thinking = options["enable_thinking"].get<bool>();
                request.ThinkingExplicit = true;
            }
        }
        if (body.contains("reasoning_effort")) {
            require(body["reasoning_effort"] == "none",
                    "Use chat_template_kwargs.enable_thinking for reasoning");
            require(!request.ThinkingExplicit || !request.Thinking,
                    "Conflicting reasoning settings");
            request.Thinking = false;
            request.ThinkingExplicit = true;
        }
        require(!(body.contains("max_completion_tokens") && body.contains("max_tokens")),
                "Supply only one output token limit");
        const auto limitKey =
            body.contains("max_completion_tokens") ? "max_completion_tokens" : "max_tokens";
        if (body.contains(limitKey)) {
            require(body[limitKey].is_number_integer(), "Output limit must be integer");
            require(body[limitKey] >= 1 && body[limitKey] <= 32768,
                    "Output limit must be in [1,32768]");
            request.MaxTokens = body[limitKey].get<size_t>();
        }
        if (body.contains("temperature")) {
            const auto &value = body.at("temperature");
            require(value.is_number(), "temperature must be a number in [0,2]");
            const auto temperature = value.get<double>();
            require(std::isfinite(temperature) && temperature >= 0 && temperature <= 2,
                    "temperature must be in [0,2]");
            request.Temperature = temperature;
        }
        if (body.contains("top_p")) {
            const auto &value = body.at("top_p");
            require(value.is_number(), "top_p must be a number in (0,1]");
            const auto topP = value.get<double>();
            require(std::isfinite(topP) && topP > 0 && topP <= 1, "top_p must be in (0,1]");
            request.TopP = topP;
        }
        if (body.contains("tools")) {
            require(body["tools"].is_array(), "tools must be an array");
            request.Tools = body["tools"];
            for (const auto &tool : request.Tools) {
                require(tool.is_object() && tool.value("type", std::string{}) == "function" &&
                            tool.contains("function") && tool["function"].is_object() &&
                            tool["function"].contains("name") &&
                            tool["function"]["name"].is_string(),
                        "Invalid function tool");
            }
        }
        if (body.contains("tool_choice")) {
            require(body["tool_choice"] == "none" || body["tool_choice"] == "auto",
                    "Only auto/none tool_choice is supported");
            if (body["tool_choice"] == "none") request.Tools = json::array();
        }
        if (body.contains("stop")) {
            if (body["stop"].is_string())
                request.Stop.push_back(body["stop"].get<std::string>());
            else {
                require(body["stop"].is_array(), "stop must be string or array");
                request.Stop = body["stop"].get<std::vector<std::string>>();
            }
            require(request.Stop.size() <= 4, "At most four stop strings");
            for (const auto &stop : request.Stop)
                require(!stop.empty(), "Empty stop string");
        }
        return request;
    }

} // namespace Echo::Protocol
