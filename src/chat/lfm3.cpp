/*!
 * @brief LFM3 chat encoder and decoder implementation.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include "echo/chat/lfm3.hpp"
#include "decoder.inl"

namespace Echo::Chat {
    namespace {
        std::string_view trim(std::string_view text) {
            const auto first = text.find_first_not_of(" \t\r\n");
            if (first == text.npos) return {};
            return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
        }

        bool consumePrefix(std::string_view &text, std::string_view prefix) {
            if (text.substr(0, prefix.size()) != prefix) return false;
            text.remove_prefix(prefix.size());
            return true;
        }

        [[noreturn]] void invalidCall() {
            throw std::invalid_argument("Invalid generated LFM3 tool call");
        }

        std::string readName(std::string_view &text, std::string_view prefix) {
            if (!consumePrefix(text, prefix)) invalidCall();
            const auto end = text.find('>');
            if (end == text.npos || end == 0) invalidCall();
            const auto name = text.substr(0, end);
            if (name.find_first_of("< \t\r\n") != name.npos) invalidCall();
            text.remove_prefix(end + 1);
            return std::string(name);
        }

    } // namespace

    void LFM3Encoder::Prepare(Inference::InferenceRequest &request, Capabilities capabilities) const {
        Encoder::Prepare(request, capabilities);
        normalizeToolHistory(request);
    }

    std::vector<json> LFM3Decoder::Push(const std::string &text) {
        return decode(text, false, [this](std::string_view payload) { return decodeTool(payload); });
    }

    std::vector<json> LFM3Decoder::Finish() {
        return decode({}, true, [this](std::string_view payload) { return decodeTool(payload); });
    }

    json LFM3Decoder::decodeTool(std::string_view payload) const {
        payload = trim(payload);
        const auto name = readName(payload, "<function=");
        const auto &definitions = Tools();
        const auto tool = std::find_if(definitions.begin(), definitions.end(), [&](const json &entry) {
            return entry.at("function").at("name") == name;
        });
        if (tool == definitions.end()) throw std::invalid_argument("LFM3 called an undeclared tool");
        const auto &function = tool->at("function");
        const json empty;
        const auto params = function.find("parameters");
        const auto &properties = params != function.end() && params->is_object() &&
                                         params->contains("properties")
                                     ? params->at("properties")
                                     : empty;
        auto arguments = json::object();
        payload = trim(payload);
        while (!consumePrefix(payload, "</function>")) {
            const auto argument = readName(payload, "<parameter=");
            constexpr std::string_view endTag = "</parameter>";
            const auto end = payload.find(endTag);
            if (end == payload.npos || arguments.contains(argument)) invalidCall();
            arguments[argument] = parseToolValue(trim(payload.substr(0, end)), properties, argument);
            payload.remove_prefix(end + endTag.size());
            payload = trim(payload);
        }
        if (!trim(payload).empty()) invalidCall();
        return json::array({{{"name", name}, {"arguments", std::move(arguments)}}});
    }
} // namespace Echo::Chat
