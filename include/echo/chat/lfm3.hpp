/*!
 * @brief LFM3 chat codec interface.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include "echo/chat/codec.hpp"

namespace Echo::Chat {
    struct LFM3Encoder : Encoder {
        void Prepare(Inference::InferenceRequest &request, Capabilities capabilities) const;
    };

    class LFM3Decoder : public Decoder {
      public:
        using Decoder::Decoder;
        std::vector<json> Push(const std::string &text);
        std::vector<json> Finish();

      private:
        json decodeTool(std::string_view payload) const;
    };

    using LFM3 = Codec<LFM3Encoder, LFM3Decoder>;
} // namespace Echo::Chat
