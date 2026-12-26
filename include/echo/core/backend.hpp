/*!
 * @brief Backend interface for text generation.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <cstddef>
#include <functional>
#include <string>

#include "echo/core/cancellation.hpp"
#include "echo/core/request.hpp"

namespace Echo::Core {

    enum class EventKind { Text, Reasoning, ToolCall };

    struct GenerationEvent {
        EventKind Kind = EventKind::Text;
        std::string Text;
    };

    enum class FinishReason { Stop, Length, Cancelled };

    struct GenerationResult {
        FinishReason FinishReason = FinishReason::Stop;
        std::size_t InputTokens = 0;
        std::size_t OutputTokens = 0;
    };

    using EventSink = std::function<void(const GenerationEvent &)>;

    // Generation-level interface: no AMD device handles, FLM logits ABI or HTTP types.
    // Cancellation must settle/reset backend state before Generate() returns.
    // A future implementation must NOT claim instant interruption of native NPU calls.
    struct Backend {
        virtual ~Backend() = default;
        virtual GenerationResult Generate(const GenerationRequest &request,
                                          const Cancellation &cancellation,
                                          const EventSink &sink) = 0;
    };

} // namespace Echo::Core