/*!
 * @brief Chat encoder, decoder, and codec composition.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <string_view>

#include "echo/inference/backend.hpp"

namespace Echo::Chat {
    using Inference::json;

    struct Capabilities {
        bool ThinkingRequired;
        bool SupportsThinking;
        bool SupportsTools;
    };

    struct Encoder {
        void Prepare(Inference::InferenceRequest &request, Capabilities capabilities) const;
    };

    class Decoder {
      public:
        explicit Decoder(const Inference::InferenceRequest &request);
        std::vector<json> Push(const std::string &text);
        std::vector<json> Finish();

      protected:
        const json &Tools() const { return tools; }

        template<typename DecodeTool>
        std::vector<json> decode(const std::string &text, bool final, DecodeTool decodeTool);

      private:
        std::string pending;
        bool thinking;
        json tools;
        bool reasoning = false;
        std::string_view toolEnd;
        size_t toolIndex = 0;
    };

    template<typename EncoderType = Encoder, typename DecoderType = Decoder>
    struct Codec {
        void Prepare(Inference::InferenceRequest &request, Capabilities capabilities) const {
            EncoderType{}.Prepare(request, capabilities);
        }

        DecoderType CreateDecoder(const Inference::InferenceRequest &request) const {
            return DecoderType(request);
        }
    };

    using Default = Codec<Encoder, Decoder>;
} // namespace Echo::Chat
