/*!
 * @brief Inference interfaces and model loading options.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace Echo::Inference {

    using json = nlohmann::json;

    struct InferenceRequest {
        json Messages;
        json Tools = json::array();
        bool Thinking = false;
        // Missing is distinct from explicit false: let the installed template decide.
        bool ThinkingExplicit = false;
        // An omitted limit uses the server default, bounded by remaining context.
        std::optional<size_t> MaxTokens;
        // Exact prompt+output budget; selects a padded physical NPU profile.
        std::optional<size_t> NumCtx;
        std::optional<double> Temperature;
        std::optional<double> TopP;
        std::vector<std::string> Stop;
        std::string (*AdaptChatTemplate)(std::string) = nullptr;
        void (*AdaptRenderedPrompt)(std::string &) = nullptr;
        bool ApplyChatTemplatePolyfills = true;
        bool PreserveSpecialTokens = false;
    };

    // Resolve omitted output from the exact prompt and
    // configured runtime context. Thinking and answer share this output budget.
    size_t validateContextLimit(const InferenceRequest &request, size_t promptTokens,
                                size_t maxPromptLen, size_t contextCapacity);

    struct InferenceResult {
        size_t PromptTokens = 0;
        // SDK-reported count. Official 2026.4.1.0 NPU metrics can omit the first
        // prefill-sampled token; this field must not be used for precise billing.
        size_t CompletionTokens = 0;
        std::string FinishReason = "stop";
    };

    // Raw SDK-decoded chunks, not necessarily one token per callback. Thinking and
    // tool parsing belong to the server. Callbacks run synchronously inside generate;
    // they must not re-enter this backend or destroy it.
    using TokenCallback = std::function<void(const std::string &)>;

    struct InferenceBackend {
        virtual ~InferenceBackend() = default;
        // Cancellation is cooperative; in-flight NPU inference is not forcibly interrupted.
        // A cancelled request returns finish_reason="cancelled". Errors throw; an
        // SDK/callback exception makes this instance unusable (recreate explicitly).
        virtual InferenceResult Generate(const InferenceRequest &, const std::atomic_bool &,
                                         const TokenCallback &) = 0;
    };

} // namespace Echo::Inference