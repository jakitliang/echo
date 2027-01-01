/*!
 * @brief LFM2.5 chat codec interface.
 * @author Jakit
 * @date 2027/01/01
 * @copyright
 * Copyright (c) 2027 Jakit. All rights reserved.
 */

#pragma once

#include "echo/chat/codec.hpp"

namespace Echo::Chat {
    struct LFM25Encoder : Encoder {
        void Prepare(Inference::InferenceRequest &request, Capabilities capabilities) const;
    };

    struct LFM25ReasoningEncoder : LFM25Encoder {
        void Prepare(Inference::InferenceRequest &request, Capabilities capabilities) const;
    };

    struct LFM25Decoder : Decoder {
        using Decoder::Decoder;
        std::vector<json> Push(const std::string &text);
        std::vector<json> Finish();

      private:
        std::vector<json> decodeOutput(const std::string &text, bool final);
    };

    using LFM25 = Codec<LFM25Encoder, LFM25Decoder>;
    using LFM25Reasoning = Codec<LFM25ReasoningEncoder, LFM25Decoder>;
} // namespace Echo::Chat
