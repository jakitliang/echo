/*!
 * @brief Runtime selection and dispatch of chat codecs.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <variant>

#include "echo/chat/lfm25.hpp"
#include "echo/chat/lfm3.hpp"
#include "echo/chat/minicpm5.hpp"

namespace Echo::Chat {
    using SelectedCodec = std::variant<Default, LFM25, LFM25Reasoning, LFM3, MiniCPM5>;
    using SelectedDecoder = std::variant<Decoder, LFM25Decoder, LFM3Decoder, MiniCPM5Decoder>;

    SelectedCodec Resolve(std::string_view name);
    std::vector<json> Push(SelectedDecoder &decoder, const std::string &text);
    std::vector<json> Finish(SelectedDecoder &decoder);
} // namespace Echo::Chat
