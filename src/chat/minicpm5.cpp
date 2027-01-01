/*!
 * @brief MiniCPM5 chat encoder and decoder implementation.
 * @author Jakit
 * @date 2027/01/01
 * @copyright
 * Copyright (c) 2027 Jakit. All rights reserved.
 */

#include "echo/chat/minicpm5.hpp"
#include "decoder.inl"

namespace Echo::Chat {
    namespace {
        constexpr std::string_view cdataOpen = "<![CDATA[";
        constexpr std::string_view cdataClose = "]]>";

        std::string adaptTemplate(std::string text) {
            // Minja does not support these two constructs in the upstream template.
            const auto replace = [&](std::string_view from, std::string_view to) {
                for (size_t pos = 0; (pos = text.find(from, pos)) != text.npos; pos += to.size())
                    text.replace(pos, from.size(), to);
            };
            replace("tojson(ensure_ascii=False)", "tojson");
            replace("[tool_calls_count, tool_sep_count]|min",
                    "tool_calls_count if tool_calls_count < tool_sep_count else tool_sep_count");
            return text;
        }

        [[noreturn]] void invalidCall() {
            throw std::invalid_argument("Invalid generated MiniCPM5 tool call");
        }

        std::string_view trim(std::string_view text) {
            const auto first = text.find_first_not_of(" \r\n\t");
            return first == text.npos ? std::string_view{}
                : text.substr(first, text.find_last_not_of(" \r\n\t") - first + 1);
        }

        void expect(std::string_view &text, std::string_view prefix) {
            if (text.substr(0, prefix.size()) != prefix) invalidCall();
            text.remove_prefix(prefix.size());
        }

        std::string readName(std::string_view &text) {
            expect(text, "name=\"");
            const auto end = text.find('"');
            if (end == text.npos || end == 0 ||
                text.substr(0, end).find_first_of(" \r\n\t<>&") != text.npos)
                invalidCall();
            std::string name(text.substr(0, end));
            text.remove_prefix(end + 1);
            expect(text, ">");
            return name;
        }

        size_t findClose(std::string_view text, std::string_view tag) {
            size_t offset = 0;
            while (true) {
                const auto end = text.find(tag, offset);
                const auto cdata = text.find(cdataOpen, offset);
                if (cdata == text.npos || end < cdata) return end;
                const auto after = text.find(cdataClose, cdata + cdataOpen.size());
                if (after == text.npos) return text.npos;
                offset = after + cdataClose.size();
            }
        }
    } // namespace

    void MiniCPM5Encoder::Prepare(Inference::InferenceRequest &request,
                                 Capabilities capabilities) const {
        Encoder::Prepare(request, capabilities);
        normalizeToolHistory(request);
        request.AdaptChatTemplate = adaptTemplate;
        request.ApplyChatTemplatePolyfills = false;
        request.PreserveSpecialTokens = true;
    }

    std::vector<json> MiniCPM5Decoder::Push(const std::string &text) {
        return decodeOutput(text, false);
    }

    std::vector<json> MiniCPM5Decoder::Finish() {
        return decodeOutput({}, true);
    }

    std::vector<json> MiniCPM5Decoder::decodeOutput(const std::string &text, bool final) {
        return decode(text, final, [this](std::string_view payload) { return decodeTool(payload); },
                      {"<function ", "</function>", false, "<|im_end|>", findClose});
    }

    json MiniCPM5Decoder::decodeTool(std::string_view payload) const {
        const auto name = readName(payload);
        const auto &definitions = Tools();
        const auto tool = std::find_if(definitions.begin(), definitions.end(), [&](const json &entry) {
            return entry.at("function").at("name") == name;
        });
        if (tool == definitions.end()) throw std::invalid_argument("MiniCPM5 called an undeclared tool");
        const auto &function = tool->at("function");
        const auto params = function.find("parameters");
        const json empty;
        const auto &properties = params != function.end() && params->is_object() &&
                                    params->contains("properties") ? params->at("properties") : empty;
        auto arguments = json::object();
        payload = trim(payload);
        while (!payload.empty()) {
            expect(payload, "<param ");
            const auto key = readName(payload);
            if (arguments.contains(key)) invalidCall();
            const auto end = findClose(payload, "</param>");
            if (end == payload.npos) invalidCall();
            auto value = payload.substr(0, end);
            if (value.substr(0, cdataOpen.size()) == cdataOpen) {
                const auto close = value.find(cdataClose, cdataOpen.size());
                if (close == value.npos || close + cdataClose.size() != value.size()) invalidCall();
                value = value.substr(cdataOpen.size(), close - cdataOpen.size());
            } else if (value.find_first_of("<&") != value.npos) {
                invalidCall();
            }
            arguments[key] = parseToolValue(value, properties, key);
            payload = trim(payload.substr(end + std::string_view("</param>").size()));
        }
        return json::array({{{"name", name}, {"arguments", std::move(arguments)}}});
    }
} // namespace Echo::Chat
