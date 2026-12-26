/*!
 * @brief Model output parsing for chat responses.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "echo/protocol/protocol.hpp"

namespace Echo::Protocol {
    using nlohmann::json;

    OutputParser::OutputParser(bool thinking, bool tools) : thinking(thinking), tools(tools) {}
    std::vector<json> OutputParser::Push(const std::string &text) {
        pending += text;
        if (pending.size() > 1024 * 1024)
            throw std::runtime_error("Output parser buffer limit exceeded");
        return consume(false);
    }
    std::vector<json> OutputParser::Finish() {
        return consume(true);
    }

    std::vector<json> OutputParser::consume(bool final) {
        std::vector<json> parts;
        const std::vector<std::string> markers{"<think>",         "</think>",
                                               "<tool_call>",     "</tool_call>",
                                               "<function-call>", "</function-call>"};
        while (!pending.empty()) {
            if (toolEnd) {
                const auto end = pending.find(toolEnd);
                if (end == std::string::npos) {
                    if (final) throw std::runtime_error("Unclosed tool call");
                    break;
                }
                auto call = json::parse(pending.substr(0, end));
                if (!call.is_object() || !call.contains("name") || !call["name"].is_string() ||
                    !call.contains("arguments")) {
                    throw std::invalid_argument("Invalid generated tool call");
                }
                parts.push_back(
                    {{"tool_calls",
                      json::array({{{"index", toolIndex},
                                    {"id", "call_" + std::to_string(toolIndex)},
                                    {"type", "function"},
                                    {"function",
                                     {{"name", call["name"]},
                                      {"arguments", call["arguments"].is_string()
                                                        ? call["arguments"].get<std::string>()
                                                        : call["arguments"].dump()}}}}})}});
                ++toolIndex;
                pending.erase(0, end + std::char_traits<char>::length(toolEnd));
                toolEnd = nullptr;
                continue;
            }
            size_t position = std::string::npos;
            size_t markerIndex = 0;
            for (size_t i = 0; i < markers.size(); ++i) {
                if (i >= 4 && (reasoning || !tools)) continue;
                const auto found = pending.find(markers[i]);
                if (found < position) {
                    position = found;
                    markerIndex = i;
                }
            }
            if (position == 0) {
                if (markerIndex == 0) {
                    if (!thinking)
                        throw std::runtime_error(
                            "Model emitted thinking despite disabled template setting");
                    reasoning = true;
                } else if (markerIndex == 1)
                    reasoning = false;
                else if (markerIndex == 2 || markerIndex == 4) {
                    if (!tools)
                        throw std::runtime_error(
                            "Model emitted a tool call when tools are disabled");
                    toolEnd = markerIndex == 2 ? "</tool_call>" : "</function-call>";
                } else
                    throw std::runtime_error("Unexpected tool closing marker");
                pending.erase(0, markers[markerIndex].size());
                continue;
            }
            size_t count = position;
            if (count == std::string::npos) {
                count = pending.size();
                if (!final) {
                    for (const auto &marker : markers) {
                        for (size_t n = 1; n < marker.size() && n <= pending.size(); ++n)
                            if (pending.compare(pending.size() - n, n, marker, 0, n) == 0)
                                count = std::min(count, pending.size() - n);
                    }
                }
            }
            if (!count) break;
            parts.push_back(
                {{reasoning ? "reasoning_content" : "content", pending.substr(0, count)}});
            pending.erase(0, count);
        }
        return parts;
    }
} // namespace Echo::Protocol