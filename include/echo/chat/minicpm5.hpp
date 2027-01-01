/*!
 * @brief MiniCPM5 chat encoder and decoder.
 * @author Jakit
 * @date 2027/01/01
 * @copyright
 * Copyright (c) 2027 Jakit. All rights reserved.
 */

#pragma once

#include "echo/chat/codec.hpp"

namespace Echo::Chat {
    struct MiniCPM5Encoder : Encoder {
        void Prepare(Inference::InferenceRequest &request, Capabilities capabilities) const;
    };

    class MiniCPM5Decoder : public Decoder {
      public:
        using Decoder::Decoder;
        std::vector<json> Push(const std::string &text);
        std::vector<json> Finish();

      private:
        std::vector<json> decodeOutput(const std::string &text, bool final);
        json decodeTool(std::string_view payload) const;
    };

    using MiniCPM5 = Codec<MiniCPM5Encoder, MiniCPM5Decoder>;
} // namespace Echo::Chat
