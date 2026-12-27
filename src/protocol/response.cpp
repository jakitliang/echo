/*!
 * @brief Chat response serialization.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <ctime>
#include <map>
#include <stdexcept>
#include <utility>

#include "echo/protocol/protocol.hpp"

namespace Echo::Protocol {
    using nlohmann::json;

    json delta(const std::string &id, const std::string &model, const json &part,
               const json &finishReason) {
        return {{"id", id},
                {"object", "chat.completion.chunk"},
                {"created", std::time(nullptr)},
                {"model", model},
                {"choices",
                 json::array({{{"index", 0}, {"delta", part}, {"finish_reason", finishReason}}})}};
    }

    json completion(const std::string &id, const std::string &model, const std::string &text,
                    const Inference::InferenceResult &result) {
        return {{"id", id},
                {"object", "chat.completion"},
                {"created", std::time(nullptr)},
                {"model", model},
                {"choices", json::array({{{"index", 0},
                                          {"message", {{"role", "assistant"}, {"content", text}}},
                                          {"finish_reason", result.FinishReason}}})},
                {"usage",
                 {{"prompt_tokens", result.PromptTokens},
                  {"completion_tokens", result.CompletionTokens},
                  {"total_tokens", result.PromptTokens + result.CompletionTokens}}}};
    }

    namespace {
        // Used only for nonstreaming responses; streaming uses the same protocol parser.
        // Tool indices are transport metadata, not fields of the final message.
        struct AccumulatedMessage {
            json Message = {{"role", "assistant"}, {"content", ""}};
            std::map<std::uint64_t, json> Tools;

            void Add(const std::vector<json> &deltas);

            json Finish();

          private:
            static void appendString(json &target, const json &source, const char *key);
        };

        void AccumulatedMessage::Add(const std::vector<json> &deltas) {
            for (const auto &delta : deltas) {
                if (!delta.is_object()) {
                    throw std::runtime_error("Invalid output parser delta");
                }
                appendString(Message, delta, "content");
                appendString(Message, delta, "reasoning_content");
                if (!delta.contains("tool_calls")) {
                    continue;
                }
                for (const auto &part : delta.at("tool_calls")) {
                    const auto &index = part.at("index");
                    if (!index.is_number_integer() ||
                        (!index.is_number_unsigned() && index.get<std::int64_t>() < 0)) {
                        throw std::runtime_error("Invalid tool call index");
                    }
                    auto &tool = Tools[index.get<std::uint64_t>()];
                    if (tool.is_null()) {
                        tool = {{"id", ""},
                                {"type", "function"},
                                {"function", {{"name", ""}, {"arguments", ""}}}};
                    }
                    appendString(tool, part, "id");
                    if (part.contains("type")) {
                        tool["type"] = part.at("type");
                    }
                    if (part.contains("function")) {
                        appendString(tool["function"], part.at("function"), "name");
                        appendString(tool["function"], part.at("function"), "arguments");
                    }
                }
            }
        }

        json AccumulatedMessage::Finish() {
            if (!Tools.empty()) {
                Message["tool_calls"] = json::array();
                for (auto &entry : Tools) {
                    Message["tool_calls"].push_back(std::move(entry.second));
                }
                if (Message["content"] == "") {
                    Message["content"] = nullptr;
                }
            }
            return std::move(Message);
        }

        void AccumulatedMessage::appendString(json &target, const json &source, const char *key) {
            const auto it = source.find(key);
            if (it == source.end() || it->is_null()) {
                return;
            }
            if (!it->is_string()) {
                throw std::runtime_error("Invalid output parser string");
            }
            if (!target.contains(key)) {
                target[key] = "";
            }
            target[key].get_ref<std::string &>() += it->get_ref<const std::string &>();
        }
    } // namespace

    json completeParsed(const std::string &id, const std::string &model, const std::string &text,
                        Inference::InferenceResult result, Chat::SelectedDecoder &parser) {
        AccumulatedMessage accumulated;
        accumulated.Add(Chat::Push(parser, text));
        accumulated.Add(Chat::Finish(parser));
        auto message = accumulated.Finish();
        if (message.contains("tool_calls") && result.FinishReason == "stop") {
            result.FinishReason = "tool_calls";
        }
        auto response = completion(id, model, text, result);
        response.at("choices").at(0)["message"] = std::move(message);
        return response;
    }

} // namespace Echo::Protocol
