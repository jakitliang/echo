/*!
 * @brief NPU context budget validation and load planning.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "echo/inference/npu_context.hpp"

namespace Echo::Inference {

    // Resolve omitted output from the exact prompt and
    // configured runtime context. Thinking and answer share this output budget.
    size_t validateContextLimit(const InferenceRequest &request, size_t promptTokens,
                                size_t maxPromptLen, size_t contextCapacity) {
        if (request.NumCtx && (*request.NumCtx == 0 || *request.NumCtx > contextCapacity)) {
            throw std::invalid_argument(
                "num_ctx must be positive and within compiled NPU capacity");
        }
        const auto limit = request.NumCtx.value_or(contextCapacity);
        if (promptTokens > maxPromptLen || promptTokens >= limit ||
            (request.MaxTokens &&
             (*request.MaxTokens == 0 || *request.MaxTokens > limit - promptTokens))) {
            throw std::invalid_argument(
                "Request exceeds configured NPU capacity: prompt=" + std::to_string(promptTokens) +
                ", output=" +
                (request.MaxTokens ? std::to_string(*request.MaxTokens) : "remaining") +
                ", MAX_PROMPT_LEN=" + std::to_string(maxPromptLen) +
                ", conservative total budget=" + std::to_string(contextCapacity) +
                "; nothing was truncated");
        }
        return request.MaxTokens.value_or(limit - promptTokens);
    }

    size_t positiveContextLength(const json &value) {
        if (!value.is_number_integer() || value <= 0 || value > 2147483647) {
            throw std::invalid_argument("Context length must be a positive integer <= 2147483647");
        }
        return value.get<size_t>();
    }

    // GenAI reserves one generation slot and calculates its budget from the properties.
    size_t NpuContextPlan::RequestCapacity() const {
        return Prompt + Response - 1;
    }

    bool NpuContextPlan::operator==(const NpuContextPlan &other) const {
        return Prompt == other.Prompt && Response == other.Response && KvSlots == other.KvSlots;
    }

    NpuContextPlan planNpuContext(const json &config, std::optional<size_t> modelLimit,
                                  std::optional<size_t> requestBudget) {
        const auto explicitPrompt = config.find("MAX_PROMPT_LEN");
        const auto &reserve = config.at("MIN_RESPONSE_LEN");
        const auto response = reserve.is_number_integer() && reserve == 0
                                  ? size_t{0}
                                  : positiveContextLength(reserve);
        uint64_t prompt;
        if (requestBudget) {
            const uint64_t total = positiveContextLength(json(*requestBudget)) + uint64_t{1};
            prompt = total > response ? total - response : 1;
        } else if (explicitPrompt != config.end()) {
            prompt = positiveContextLength(*explicitPrompt);
        } else if (modelLimit) {
            prompt = positiveContextLength(json(*modelLimit));
        } else {
            throw std::invalid_argument(
                "Cannot derive NPU prompt length without a model context limit");
        }

        const auto finish = [&](uint64_t promptLen, uint64_t responseLen, uint64_t kvSlots) {
            positiveContextLength(json(promptLen));
            const auto capacity = positiveContextLength(json(promptLen + responseLen - 1));
            if (requestBudget && capacity < *requestBudget)
                throw std::invalid_argument("num_ctx exceeds effective NPU capacity");
            return NpuContextPlan{static_cast<size_t>(promptLen), static_cast<size_t>(responseLen),
                                  static_cast<size_t>(kvSlots)};
        };

        // Stock OpenVINO 2026.5.1 aligns both lengths to 64, then aligns
        // dynamic prefill to its chunk size unless the whole prompt fits in one chunk.
        constexpr uint64_t slotAlignment = 64;
        uint64_t chunk = 0;
        const auto hint = config.value("PREFILL_HINT", std::string{});
        const auto pluginHint = config.value("NPUW_LLM_PREFILL_HINT", hint);
        if (!hint.empty() && pluginHint != hint)
            throw std::invalid_argument("Conflicting NPU prefill hints");
        if (pluginHint != "STATIC") {
            const auto setting = config.value("NPUW_LLM_PREFILL_CHUNK_SIZE", json(1024));
            if (setting.is_number_integer() && setting == 0) {
                chunk = 0;
            } else if (setting.is_string() && setting == "0") {
                chunk = 0;
            } else {
                // NPU accepts both numeric properties and their decimal string form.
                if (setting.is_string()) {
                    const auto &text = setting.get_ref<const std::string &>();
                    if (text.find_first_not_of("0123456789") != std::string::npos)
                        throw std::invalid_argument("Invalid NPU prefill chunk size");
                    chunk = positiveContextLength(json(std::stoull(text)));
                } else {
                    chunk = positiveContextLength(setting);
                }
            }
        }
        const auto alignUp = [](uint64_t value, uint64_t alignment) {
            return ((value + alignment - 1) / alignment) * alignment;
        };
        const auto promptSlots = [&](uint64_t length) {
            const auto slots = alignUp(length, slotAlignment);
            if (chunk >= slots || chunk == 0) return slots;
            if ((chunk & (chunk - 1)) != 0)
                throw std::invalid_argument(
                    "NPU prefill chunk size must be a power of two when chunking");
            return alignUp(slots, chunk);
        };

        const auto originalSlots = promptSlots(prompt) + alignUp(response, slotAlignment);
        if (!modelLimit || originalSlots <= *modelLimit)
            return finish(prompt, response, originalSlots);

        const auto slots = *modelLimit / slotAlignment * slotAlignment;
        if (slots < slotAlignment)
            throw std::invalid_argument(
                "Model context_length is too small for an aligned NPU KV cache");

        const auto cappedResponse = std::min<uint64_t>(response, slots - slotAlignment);
        const auto remaining = slots - alignUp(cappedResponse, slotAlignment);
        auto allowedPrompt = remaining;
        if (chunk > slotAlignment && remaining > chunk) allowedPrompt = remaining / chunk * chunk;
        const auto cappedPrompt = std::min(prompt, allowedPrompt);
        const auto cappedSlots = promptSlots(cappedPrompt) + alignUp(cappedResponse, slotAlignment);
        if (cappedPrompt == 0 || cappedPrompt + cappedResponse < 2 || cappedSlots > *modelLimit)
            throw std::invalid_argument(
                "NPU context configuration cannot fit the model context_length");
        return finish(cappedPrompt, cappedResponse, cappedSlots);
    }

} // namespace Echo::Inference
