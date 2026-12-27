/*!
 * @brief Tests for chat protocol parsing and serialization.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <iostream>
#include <stdexcept>

#include "echo/protocol/protocol.hpp"
#include "echo/inference/sampling_overrides.hpp"

void check(bool value) {
    if (!value) throw std::runtime_error("Check failed");
}

void test_num_ctx_protocol() {
    using Echo::Inference::json;
    const json base{{"model", "qwen"},
                    {"max_tokens", 32},
                    {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}};
    auto omitted = base;
    omitted.erase("max_tokens");
    check(!Echo::Protocol::parseRequest(omitted, "qwen").MaxTokens.has_value());
    check(Echo::Protocol::parseRequest(base, "qwen").MaxTokens == 32);
    auto completion_limit = omitted;
    completion_limit["max_completion_tokens"] = 64;
    check(Echo::Protocol::parseRequest(completion_limit, "qwen").MaxTokens == 64);
    check(!Echo::Protocol::parseRequest(omitted, "qwen").MaxTokens.has_value());
    check(!Echo::Protocol::parseRequest(base, "qwen").NumCtx.has_value());
    for (const auto value : {1ULL, 8191ULL, 16383ULL, 24575ULL, 32767ULL, 2147483647ULL}) {
        auto body = base;
        body["num_ctx"] = value;
        check(Echo::Protocol::parseRequest(body, "qwen").NumCtx == value);
        check(!Echo::Protocol::parseRequest(base, "qwen").NumCtx.has_value());
    }
    const json invalidValues = json::array(
        {nullptr, 0, -1, true, false, 1.5, 8192.0, "8192", "Auto", json::object(), json::array(),
         2147483648ULL, 18446744073709551615ULL, -9223372036854775807LL - 1, 1e100});
    for (const auto &value : invalidValues) {
        auto body = base;
        body["num_ctx"] = value;
        bool rejected = false;
        try {
            Echo::Protocol::parseRequest(body, "qwen");
        } catch (const std::invalid_argument &error) {
            rejected = std::string(error.what()).find("num_ctx") != std::string::npos;
        }
        check(rejected);
    }
    for (const auto &value : json::array({nullptr, 8192, "Auto"})) {
        auto body = base;
        body["context_budget"] = value;
        for (const bool with_new_field : {false, true}) {
            if (with_new_field) body["num_ctx"] = 8192;
            bool rejected = false;
            try {
                Echo::Protocol::parseRequest(body, "qwen");
            } catch (const std::invalid_argument &error) {
                const std::string message = error.what();
                rejected = message.find("context_budget") != std::string::npos &&
                           message.find("num_ctx") != std::string::npos;
            }
            check(rejected);
        }
    }

    const auto accepts = [](const Echo::Inference::InferenceRequest &request, size_t prompt,
                            size_t maxPrompt = 32768, size_t capacity = 32767) {
        try {
            Echo::Inference::validateContextLimit(request, prompt, maxPrompt, capacity);
        } catch (const std::invalid_argument &) {
            return false;
        }
        return true;
    };
    auto request = Echo::Protocol::parseRequest(base, "qwen");
    request.NumCtx = 64;
    check(accepts(request, 32)); // Exact prompt + requested output boundary.
    check(!accepts(request, 33));
    check(!accepts(request, 64));
    check(!accepts(request, 65));     // No unsigned subtraction underflow.
    check(!accepts(request, 32, 31)); // Physical prompt bound remains independent.
    request.NumCtx = 32768;
    check(!accepts(request, 1)); // Above compiled capacity, even for tiny prompts.
    request.NumCtx = 0;
    check(!accepts(request, 1));
    request = Echo::Protocol::parseRequest(base, "qwen");
    check(!request.NumCtx.has_value());
    check(accepts(request, 32735)); // Auto has not inherited the earlier 64 quota.
    check(!accepts(request, 32736));
    std::cout << "num_ctx protocol and logical quota tests passed\n";
}

void test_sampling_defaults() {
    using Echo::Inference::json;
    const json base{{"model", "qwen"},
                    {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}};
    const struct {
        bool do_sample = true;
        float temperature = 0.6f;
        float top_p = 0.95f;
        size_t top_k = 20;
    } modelDefaults;
    const auto resolve = [&](const json &body) {
        auto config = modelDefaults;
        const auto request = Echo::Protocol::parseRequest(body, "qwen");
        Echo::Inference::applySamplingOverrides(config, request);
        check(config.top_k == modelDefaults.top_k);
        return config;
    };
    const auto omitted = Echo::Protocol::parseRequest(base, "qwen");
    check(!omitted.Temperature && !omitted.TopP);
    auto body = base;
    body["temperature"] = 0;
    const auto greedy = resolve(body);
    check(!greedy.do_sample && greedy.top_p == modelDefaults.top_p);
    body["temperature"] = 0.25;
    const auto sampled = resolve(body);
    check(sampled.do_sample && sampled.temperature == 0.25f &&
          sampled.top_p == modelDefaults.top_p);
    body.erase("temperature");
    body["top_p"] = 0.5;
    const auto nucleus = resolve(body);
    check(nucleus.do_sample && nucleus.temperature == modelDefaults.temperature &&
          nucleus.top_p == 0.5f);
    auto greedyModel = modelDefaults;
    greedyModel.do_sample = false;
    Echo::Inference::applySamplingOverrides(greedyModel,
                                            Echo::Protocol::parseRequest(body, "qwen"));
    check(!greedyModel.do_sample && greedyModel.top_p == 0.5f &&
          greedyModel.temperature == modelDefaults.temperature &&
          greedyModel.top_k == modelDefaults.top_k);
    const auto restored = resolve(base);
    check(restored.do_sample && restored.temperature == modelDefaults.temperature &&
          restored.top_p == modelDefaults.top_p);
    for (const auto *field : {"temperature", "top_p"}) {
        for (const auto &invalid : json::array({nullptr, true, "1", -1, 3})) {
            body = base;
            body[field] = invalid;
            bool rejected = false;
            try {
                Echo::Protocol::parseRequest(body, "qwen");
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            check(rejected);
        }
    }
}

int main() {
    try {
        test_num_ctx_protocol();
        test_sampling_defaults();
        using Echo::Inference::json;
        const json base{{"model", "qwen"},
                        {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}};
        const auto reject = [](const json &request) {
            bool failed = false;
            try {
                Echo::Protocol::parseRequest(request, "qwen");
            } catch (const std::exception &) {
                failed = true;
            }
            check(failed);
        };
        auto invalid = base;
        invalid["max_tokens"] = 18446744073709551615ULL;
        reject(invalid);
        invalid["max_tokens"] = 32;
        invalid["max_completion_tokens"] = 32;
        reject(invalid);
        invalid = base;
        invalid["messages"][0]["reasoning_content"] = "invalid user field";
        reject(invalid);
        invalid = base;
        invalid["messages"][0]["content"] = json::array();
        reject(invalid);
        invalid = base;
        invalid["chat_template_kwargs"] = {{"enable_thinking", "false"}};
        reject(invalid);
        check(!Echo::Protocol::parseRequest(base, "qwen").Thinking);
        auto on = base;
        on["chat_template_kwargs"] = {{"enable_thinking", true}};
        check(Echo::Protocol::parseRequest(on, "qwen").Thinking);
        on["chat_template_kwargs"]["enable_thinking"] = false;
        check(!Echo::Protocol::parseRequest(on, "qwen").Thinking);
        check(!Echo::Protocol::parseRequest(base, "qwen").Thinking);
        auto tool = base;
        check(!Echo::Protocol::parseRequest(base, "qwen").ThinkingExplicit);
        check(Echo::Protocol::parseRequest(on, "qwen").ThinkingExplicit);
        auto none = base;
        none["reasoning_effort"] = "none";
        check(!Echo::Protocol::parseRequest(none, "qwen").Thinking);
        check(Echo::Protocol::parseRequest(none, "qwen").ThinkingExplicit);
        none["enable_thinking"] = true;
        bool conflict = false;
        try {
            Echo::Protocol::parseRequest(none, "qwen");
        } catch (const std::invalid_argument &) {
            conflict = true;
        }
        check(conflict);
        check(!Echo::Protocol::parseRequest(base, "qwen").ThinkingExplicit);
        auto emptyKwargs = base;
        emptyKwargs["chat_template_kwargs"] = json::object();
        check(!Echo::Protocol::parseRequest(emptyKwargs, "qwen").ThinkingExplicit);
        tool["tools"] = json::array({{{"type", "function"}, {"function", {{"name", "test"}}}}});
        check(Echo::Protocol::parseRequest(tool, "qwen").Tools.size() == 1);
        tool["tool_choice"] = "none";
        check(Echo::Protocol::parseRequest(tool, "qwen").Tools.empty());
        check(Echo::Protocol::parseRequest(base, "qwen").Tools.empty());
        auto bad = base;
        bad["max_tokens"] = -1;
        bool rejected = false;
        try {
            Echo::Protocol::parseRequest(bad, "qwen");
        } catch (const std::exception &) {
            rejected = true;
        }
        check(rejected);
        auto decoderRequest = Echo::Inference::InferenceRequest{};
        auto parser = Echo::Chat::Default{}.CreateDecoder(decoderRequest);
        std::string reasoning, text;
        for (const char c : std::string("<think>why</think>answer")) {
            for (const auto &part : parser.Push(std::string(1, c))) {
                reasoning += part.value("reasoning_content", "");
                text += part.value("content", "");
            }
        }
        for (const auto &part : parser.Finish())
            text += part.value("content", "");
        check(reasoning == "why" && text == "answer");
        decoderRequest.Tools.push_back({{"type", "function"}, {"function", {{"name", "test"}}}});
        decoderRequest.ThinkingExplicit = true;
        auto tools = Echo::Chat::Default{}.CreateDecoder(decoderRequest);
        auto calls =
            tools.Push("<tool_call>{\"name\":\"test\",\"arguments\":{\"x\":1}}</tool_call>");
        check(calls.size() == 1 &&
              calls[0]["tool_calls"][0]["function"]["arguments"] == "{\"x\":1}");
        decoderRequest.Thinking = true;
        auto thinkingTools = Echo::Chat::Default{}.CreateDecoder(decoderRequest);
        auto thought = thinkingTools.Push("<think>Use <function-call> later.</think>");
        check(thought.size() == 1 &&
              thought[0].at("reasoning_content") == "Use <function-call> later.");
        check(thinkingTools.Push("<function-").empty());
        check(thinkingTools.Push("call>{\"name\":\"test\",\"arguments\":{}}</function-").empty());
        calls = thinkingTools.Push("call>");
        check(calls.size() == 1 && calls[0]["tool_calls"][0]["function"]["name"] == "test");

        Echo::Chat::SelectedDecoder nonstreaming = Echo::Chat::Default{}.CreateDecoder(decoderRequest);
        const auto completed = Echo::Protocol::completeParsed(
            "chatcmpl-test", "qwen",
            "<think>Use a tool.</think><tool_call>{\"name\":\"test\",\"arguments\":{\"x\":1}}</tool_call>",
            {}, nonstreaming);
        const auto &choice = completed.at("choices").at(0);
        const auto &message = choice.at("message");
        const auto &call = message.at("tool_calls").at(0);
        check(choice.at("finish_reason") == "tool_calls");
        check(message.at("content").is_null() && message.at("reasoning_content") == "Use a tool.");
        check(!call.contains("index") && call.at("function").at("arguments") == "{\"x\":1}");
        std::cout << "Protocol tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}