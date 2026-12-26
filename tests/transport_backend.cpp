/*!
 * @brief Simulated inference backend for HTTP integration tests.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <utility>

#ifndef ECHO_TRANSPORT_FIXTURE
#error This backend is exclusively for transport integration tests.
#endif

#include "echo/inference/npu_context.hpp"
#include "echo/inference/openvino_backend.hpp"

namespace Echo::Inference {
    namespace {

        struct TransportBackend final : InferenceBackend {
            TransportBackend(std::filesystem::path gate, size_t maxPromptLen, size_t capacity)
                : gate(std::move(gate)), maxPromptLen(maxPromptLen), capacity(capacity) {}

            InferenceResult Generate(const InferenceRequest &request,
                                     const std::atomic_bool &cancelled,
                                     const TokenCallback &callback) override {
                const auto command = request.Messages.back().at("content").get<std::string>();
                InferenceResult result;
                result.PromptTokens = 1;
                // Explicit synthetic token counts, never evidence of model tokenization.
                if (command.rfind("prompt-tokens:", 0) == 0) {
                    result.PromptTokens = std::stoull(command.substr(14));
                }
                validateContextLimit(request, result.PromptTokens, maxPromptLen, capacity);

                if (command == "hold" || command == "stream-hold") {
                    if (command == "stream-hold") {
                        callback("first");
                    }
                    const auto deadline =
                        std::chrono::steady_clock::now() + std::chrono::seconds(15);
                    while (!cancelled.load() && !std::filesystem::exists(gate)) {
                        if (std::chrono::steady_clock::now() >= deadline) {
                            throw std::runtime_error("Test gate deadline exceeded");
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                }
                if (cancelled.load()) {
                    result.FinishReason = "cancelled";
                    return result;
                }
                if (command == "invalid") {
                    throw std::invalid_argument("Test backend constraint");
                }
                if (command == "fail") {
                    throw std::runtime_error("Test SDK failure");
                }
                if (command == "template-default-thinking") {
                    if (request.ThinkingExplicit && !request.Thinking)
                        callback("answer");
                    else
                        callback("<think>native template reasoning</think>answer");
                } else if (command == "malformed-tool") {
                    callback("<tool_call>{broken}</tool_call>");
                } else if (command == "partial-malformed-tool") {
                    callback("prefix");
                    callback("<tool_call>{broken}</tool_call>");
                } else if (command == "oversize") {
                    callback(std::string(1024 * 1024 + 1, 'x'));
                } else {
                    callback("2");
                }
                result.CompletionTokens = 1;
                if (cancelled.load()) {
                    result.FinishReason = "cancelled";
                }
                return result;
            }

          private:
            std::filesystem::path gate;
            size_t maxPromptLen;
            size_t capacity;
        };

    } // namespace

    // Matches the production factory signature only in this separately linked test binary.
    std::unique_ptr<InferenceBackend> makeOpenvinoBackend(const std::filesystem::path &path,
                                                          const std::filesystem::path &,
                                                          const json &params,
                                                          const NpuContextPlan &plan) {
        if (path.filename() == "unsupported") {
            throw std::invalid_argument("Test-only unsupported model initialization");
        }
        if (!std::filesystem::is_regular_file(path / "openvino_model.xml"))
            throw std::invalid_argument("Test model path could not be opened");
        std::cerr << "[transport-fixture] loaded prompt=" << plan.Prompt
                  << " slots=" << plan.KvSlots << '\n';
        return std::make_unique<TransportBackend>(params.at("test_gate").get<std::string>(),
                                                  plan.Prompt, plan.RequestCapacity());
    }

} // namespace Echo::Inference