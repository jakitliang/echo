/*!
 * @brief Runtime chat codec lookup and dispatch implementation.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <stdexcept>

#include "echo/chat/runtime.hpp"

namespace Echo::Chat {
    SelectedCodec Resolve(std::string_view name) {
        if (name == "default") return Default{};
        if (name == "lfm2.5") return LFM25{};
        if (name == "lfm2.5-reasoning") return LFM25Reasoning{};
        if (name == "lfm3") return LFM3{};
        if (name == "minicpm5") return MiniCPM5{};
        throw std::invalid_argument("Unknown chat codec: " + std::string(name));
    }

    std::vector<json> Push(SelectedDecoder &decoder, const std::string &text) {
        return std::visit([&](auto &implementation) { return implementation.Push(text); }, decoder);
    }

    std::vector<json> Finish(SelectedDecoder &decoder) {
        return std::visit([](auto &implementation) { return implementation.Finish(); }, decoder);
    }
} // namespace Echo::Chat
