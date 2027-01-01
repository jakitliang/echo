/*!
 * @brief Shared incremental chat decoding logic.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <algorithm>
#include <array>
#include <stdexcept>

#include "echo/chat/codec.hpp"

namespace Echo::Chat {
    template<typename DecodeTool>
    std::vector<json> Decoder::decode(const std::string &text, bool final, DecodeTool decodeTool,
                                      Framing framing) {
        pending += text;
        if (pending.size() > 1024 * 1024)
            throw std::runtime_error("Output parser buffer limit exceeded");
        std::vector<json> parts;
        const std::array<std::string_view, 7> markers{
            "<think>", "</think>", framing.ToolOpen, framing.ToolClose,
            framing.LegacyToolTags ? "<function-call>" : "",
            framing.LegacyToolTags ? "</function-call>" : "", framing.IgnoredMarker};
        while (!pending.empty()) {
            if (!toolEnd.empty()) {
                const auto end = framing.FindClose ? framing.FindClose(pending, toolEnd)
                                                   : pending.find(toolEnd);
                if (end == std::string::npos) break;
                const auto calls = decodeTool(std::string_view(pending).substr(0, end));
                for (const auto &call : calls) {
                    if (!call.is_object() || !call.contains("name") || !call["name"].is_string() ||
                        !call.contains("arguments"))
                        throw std::invalid_argument("Invalid generated tool call");
                    const auto &arguments = call.at("arguments");
                    const json function = {{"name", call.at("name")},
                        {"arguments", arguments.is_string() ? arguments.get<std::string>()
                                                             : arguments.dump()}};
                    parts.push_back({{"tool_calls", json::array({{
                        {"index", toolIndex}, {"id", "call_" + std::to_string(toolIndex)},
                        {"type", "function"}, {"function", function}}})}});
                    ++toolIndex;
                }
                pending.erase(0, end + toolEnd.size());
                toolEnd = {};
                continue;
            }
            size_t position = std::string::npos;
            size_t markerIndex = 0;
            for (size_t i = 0; i < markers.size(); ++i) {
                if (markers[i].empty() || ((i == 4 || i == 5) && (reasoning || tools.empty())))
                    continue;
                const auto found = pending.find(markers[i]);
                if (found < position) {
                    position = found;
                    markerIndex = i;
                }
            }
            if (position == 0) {
                if (markerIndex == 0) {
                    if (!thinking)
                        throw std::runtime_error("Model emitted thinking despite disabled template setting");
                    reasoning = true;
                } else if (markerIndex == 1) {
                    reasoning = false;
                } else if (markerIndex == 2 || markerIndex == 4) {
                    if (tools.empty())
                        throw std::runtime_error("Model emitted a tool call when tools are disabled");
                    toolEnd = markers[markerIndex + 1];
                } else if (markerIndex != 6) {
                    throw std::runtime_error("Unexpected tool closing marker");
                }
                pending.erase(0, markers[markerIndex].size());
                continue;
            }
            auto count = position;
            if (count == std::string::npos) {
                count = pending.size();
                if (!final) {
                    for (const auto marker : markers) {
                        for (size_t n = 1; n < marker.size() && n <= pending.size(); ++n)
                            if (std::string_view(pending).substr(pending.size() - n) == marker.substr(0, n))
                                count = std::min(count, pending.size() - n);
                    }
                }
            }
            if (!count) break;
            parts.push_back({{reasoning ? "reasoning_content" : "content", pending.substr(0, count)}});
            pending.erase(0, count);
        }
        if (final && !toolEnd.empty()) throw std::runtime_error("Unclosed tool call");
        return parts;
    }
} // namespace Echo::Chat
