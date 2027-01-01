/*!
 * @brief OpenVINO GenAI backend implementation.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <cmath>
#include <chrono>
#include <iostream>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

#include <openvino/core/any.hpp>
#include <openvino/openvino.hpp>
#include <openvino/runtime/exception.hpp>
#include <openvino/genai/tokenizer.hpp>
#include <openvino/genai/chat_history.hpp>
#include <openvino/genai/generation_config.hpp>
#include <openvino/genai/json_container.hpp>
#include <openvino/genai/llm_pipeline.hpp>
#include <openvino/genai/text_streamer.hpp>

#include "echo/inference/openvino_backend.hpp"
#include "echo/inference/npu_context.hpp"
#include "echo/inference/sampling_overrides.hpp"

namespace Echo::Inference {
    namespace {

        // API/behavior reference: official openvino.genai tag 2026.4.1.0,
        // src/cpp/include/openvino/genai/{tokenizer,chat_history,json_container,
        // llm_pipeline,perf_metrics,generation_handle}.hpp and
        // src/cpp/src/{llm/pipeline_static.cpp,utils.cpp}. No patched SDK interfaces.

        ov::AnyMap makeProperties(const json &config) {
            if (!config.contains("NPUW_DEVICES") || config.at("NPUW_DEVICES") != "NPU") {
                throw std::invalid_argument(
                    "NPUW_DEVICES must be exactly NPU; device fallback is not supported");
            }
            // Imported blobs and low-level capacity overrides would invalidate validation
            // against MAX_PROMPT_LEN/MIN_RESPONSE_LEN. Never enable continuous prefill.
            for (const auto &item : config.items()) {
                const auto &key = item.key();
                if (key == "BLOB_PATH" || key == "EXPORT_BLOB" || key == "scheduler_config" ||
                    key == "NPUW_LLM_MAX_PROMPT_LEN" || key == "NPUW_LLM_MIN_RESPONSE_LEN" ||
                    key.find("CONTINUOUS") != std::string::npos ||
                    key.find("continuous") != std::string::npos) {
                    throw std::invalid_argument("Unsupported NPU pipeline override: " + key);
                }
            }
            ov::AnyMap properties;
            for (const auto &item : config.items()) {
                const auto &value = item.value();
                if (value.is_boolean()) {
                    properties.emplace(item.key(), value.get<bool>());
                } else if (value.is_string()) {
                    properties.emplace(item.key(), value.get<std::string>());
                } else if (value.is_number_unsigned()) {
                    // nlohmann parses positive literals as unsigned. GenAI's NPU
                    // pop_int_and_cast accepts ONLY int/int64_t for the capacity keys.
                    const auto number = value.get<uint64_t>();
                    if (number <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                        properties.emplace(item.key(), static_cast<int64_t>(number));
                    } else {
                        properties.emplace(item.key(), number);
                    }
                } else if (value.is_number_integer()) {
                    properties.emplace(item.key(), value.get<int64_t>());
                } else if (value.is_number_float() && std::isfinite(value.get<double>())) {
                    properties.emplace(item.key(), value.get<double>());
                } else {
                    throw std::invalid_argument(
                        "NPU property must be a non-null finite primitive: " + item.key());
                }
            }
            return properties;
        }

        void validateRequest(const InferenceRequest &request, const TokenCallback &callback) {
            if (!request.Messages.is_array() || request.Messages.empty()) {
                throw std::invalid_argument("messages must be a nonempty JSON array");
            }
            for (const auto &message : request.Messages) {
                if (!message.is_object()) {
                    throw std::invalid_argument("Each message must be a JSON object");
                }
            }
            if (!request.Tools.is_array()) {
                throw std::invalid_argument("tools must be a JSON array");
            }
            if (!callback) {
                throw std::invalid_argument("A token callback is required");
            }
            if (request.MaxTokens == 0) {
                throw std::invalid_argument("max_tokens must be positive");
            }
            if (request.Temperature) {
                const auto value = *request.Temperature;
                if (!std::isfinite(value) || value < 0 ||
                    value > std::numeric_limits<float>::max() ||
                    (value > 0 && static_cast<float>(value) == 0)) {
                    throw std::invalid_argument(
                        "temperature must be nonnegative and representable as a float");
                }
            }
            if (request.TopP) {
                const auto value = *request.TopP;
                if (!std::isfinite(value) || value <= 0 || value > 1 ||
                    static_cast<float>(value) == 0) {
                    throw std::invalid_argument(
                        "top_p must be in (0, 1] and representable as a float");
                }
            }
            for (const auto &stop : request.Stop) {
                if (stop.empty()) {
                    throw std::invalid_argument("stop strings must not be empty");
                }
            }
        }

        struct OpenVinoBackend final : InferenceBackend {
            OpenVinoBackend(const std::filesystem::path &modelDir,
                            const std::filesystem::path &cacheRoot, const json &params,
                            const NpuContextPlan &plan);

            InferenceResult Generate(const InferenceRequest &request,
                                     const std::atomic_bool &cancelled,
                                     const TokenCallback &callback) override;

          private:
            std::unique_ptr<ov::genai::LLMPipeline> pipeline;
            std::mutex mutex;
            size_t maxPromptLen = 0;
            size_t contextCapacity = 0;
            bool unusable = false;
        };

        OpenVinoBackend::OpenVinoBackend(const std::filesystem::path &modelDir,
                                         const std::filesystem::path &cacheRoot, const json &params,
                                         const NpuContextPlan &plan) {
            const auto started = std::chrono::steady_clock::now();
            auto properties = makeProperties(params);
            properties["MAX_PROMPT_LEN"] = static_cast<int64_t>(plan.Prompt);
            properties["MIN_RESPONSE_LEN"] = static_cast<int64_t>(plan.Response);
            maxPromptLen = plan.Prompt;
            contextCapacity = plan.RequestCapacity();
            if (!std::filesystem::is_directory(modelDir) ||
                !std::filesystem::is_regular_file(modelDir / "openvino_model.xml")) {
                throw std::invalid_argument(
                    "model_path must be the original OpenVINO IR directory");
            }
            if (cacheRoot.empty()) throw std::invalid_argument("Model cache directory is empty");
            const auto cacheDir = std::filesystem::weakly_canonical(cacheRoot);
            const auto originalDir = std::filesystem::weakly_canonical(modelDir);
            const auto relativeCache = cacheDir.lexically_relative(originalDir);
            if (cacheDir == originalDir ||
                (!relativeCache.empty() && !relativeCache.is_absolute() &&
                 *relativeCache.begin() != "..")) {
                throw std::invalid_argument(
                    "CACHE_DIR must be outside the read-only original model directory");
            }
            auto profileName = "ctx-" + std::to_string(plan.Prompt);
            if (params.at("MIN_RESPONSE_LEN") != plan.Response)
                profileName += "-response-" + std::to_string(plan.Response);
            const auto profileCache = cacheDir / profileName;
            std::filesystem::create_directories(profileCache);
            properties["CACHE_DIR"] = profileCache.string();
            pipeline = std::make_unique<ov::genai::LLMPipeline>(modelDir, "NPU", properties);
            std::clog << "[echo-context] "
                      << json{{"event", "loaded"},
                              {"max_prompt_len", maxPromptLen},
                              {"min_response_len", plan.Response},
                              {"planned_kv_slots", plan.KvSlots},
                              {"compiled_context_length", contextCapacity},
                              {"load_ms", std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() - started)
                                              .count()}}
                             .dump()
                      << std::endl;
        }

        InferenceResult OpenVinoBackend::Generate(const InferenceRequest &request,
                                                  const std::atomic_bool &cancelled,
                                                  const TokenCallback &callback) {
            // The official synchronous pipeline is not used concurrently. A queued
            // request checks cancellation after obtaining exclusive ownership.
            std::lock_guard<std::mutex> lock(mutex);
            if (unusable) {
                throw std::runtime_error(
                    "OpenVINO backend is unusable after an earlier SDK/callback exception; recreate it");
            }
            validateRequest(request, callback);
            InferenceResult result;
            if (cancelled.load()) {
                result.FinishReason = "cancelled";
                return result;
            }

            std::string prompt;
            using clock = std::chrono::steady_clock;
            const auto started = clock::now();
            const auto elapsed = [&started]() {
                return std::chrono::duration<double, std::milli>(clock::now() - started).count();
            };
            double templateMs = 0;
            double encodeMs = 0;
            double firstCallbackMs = -1;
            size_t textCallbacks = 0;
            ov::genai::GenerationConfig config;
            auto tokenizer = pipeline->get_tokenizer();
            try {
                const ov::genai::ChatHistory history(
                    ov::genai::JsonContainer::from_json_string(request.Messages.dump()));
                const std::optional<ov::genai::JsonContainer> tools{
                    ov::genai::JsonContainer::from_json_string(request.Tools.dump())};
                std::optional<ov::genai::JsonContainer> extraContext;
                if (request.ThinkingExplicit) {
                    extraContext = ov::genai::JsonContainer::from_json_string(
                        json{{"enable_thinking", request.Thinking}}.dump());
                }
                const auto chatTemplate = request.AdaptChatTemplate
                    ? request.AdaptChatTemplate(tokenizer.get_chat_template()) : std::string{};
                const ov::AnyMap templateOptions{{"apply_polyfills", request.ApplyChatTemplatePolyfills}};
                prompt = tokenizer.apply_chat_template(history, true, chatTemplate, tools,
                                                       extraContext, templateOptions);
                if (request.AdaptRenderedPrompt) request.AdaptRenderedPrompt(prompt);
                templateMs = elapsed();
                // IMPORTANT: official pipeline_static.cpp uses add_special_tokens(true)
                // for string generation with apply_chat_template=false. Count exactly
                // that path, not the usual chat-mode add_special_tokens(false).
                const ov::AnyMap tokenization{{"add_special_tokens", true}, {"truncation", false}};
                result.PromptTokens = tokenizer.encode(prompt, tokenization).input_ids.get_size();
                encodeMs = elapsed() - templateMs;
                config = pipeline->get_generation_config();
            } catch (const std::exception &error) {
                unusable = true;
                std::throw_with_nested(std::runtime_error(
                    std::string("OpenVINO request preparation failed; backend is now unusable: ") +
                    error.what()));
            } catch (...) {
                unusable = true;
                std::throw_with_nested(std::runtime_error(
                    "OpenVINO request preparation failed; backend is now unusable"));
            }
            const auto outputLimit =
                validateContextLimit(request, result.PromptTokens, maxPromptLen, contextCapacity);
            // Some templates open the reasoning block in the prompt rather than in generated text.
            constexpr std::string_view thinkOpen = "<think>";
            const auto lastPromptChar = prompt.find_last_not_of(" \t\r\n");
            const bool promptOpensThinking = (!request.ThinkingExplicit || request.Thinking) &&
                                             lastPromptChar != std::string::npos &&
                                             lastPromptChar + 1 >= thinkOpen.size() &&
                                             prompt.compare(lastPromptChar + 1 - thinkOpen.size(),
                                                            thinkOpen.size(), thinkOpen) == 0;

            config.apply_chat_template = false;
            config.max_new_tokens = outputLimit;
            config.max_length = std::numeric_limits<size_t>::max();
            config.min_new_tokens = 0;
            config.ignore_eos = false;
            config.echo = false;
            config.num_beams = 1;
            config.num_beam_groups = 1;
            config.num_return_sequences = 1;
            applySamplingOverrides(config, request);
            config.stop_strings = std::set<std::string>(request.Stop.begin(), request.Stop.end());
            config.include_stop_str_in_output = false;
            config.parsers.clear();
            config.validate();

            bool cancellationObserved = false;
            const std::function<ov::genai::StreamingStatus(std::string)> streamer =
                [&](std::string text) {
                    if (cancelled.load()) {
                        cancellationObserved = true;
                        return ov::genai::StreamingStatus::CANCEL;
                    }
                    if (!text.empty()) {
                        if (firstCallbackMs < 0) {
                            firstCallbackMs = elapsed();
                            if (promptOpensThinking) callback("<think>");
                        }
                        ++textCallbacks;
                        callback(text);
                    }
                    if (cancelled.load()) {
                        cancellationObserved = true;
                        return ov::genai::StreamingStatus::CANCEL;
                    }
                    return ov::genai::StreamingStatus::RUNNING;
                };
            if (cancelled.load()) {
                result.FinishReason = "cancelled";
                return result;
            }
            try {
                const auto sdkStartedMs = elapsed();
                // Prefill cancellation is cooperative between completed chunks;
                // never forcibly interrupt an in-flight NPU inference.
                ov::genai::StreamerVariant outputStreamer{streamer};
                if (request.PreserveSpecialTokens) {
                    outputStreamer = std::make_shared<ov::genai::TextStreamer>(
                        tokenizer, streamer, ov::AnyMap{{"skip_special_tokens", false}});
                }
                auto output = pipeline->generate(ov::genai::StringInputs{prompt},
                                                 ov::genai::OptionalGenerationConfig{config},
                                                 outputStreamer);
                const auto sdkFinishedMs = elapsed();
                // Metadata only: never log user prompts, generated text or credentials.
                // Official static-pipeline TTFT is NOT an exact prefill timer; its
                // first sampled token is missing from some raw timing accounting.
                const json timing{
                    {"template_ms", templateMs},
                    {"capacity_encode_ms", encodeMs},
                    {"sdk_start_ms", sdkStartedMs},
                    {"sdk_wall_ms", sdkFinishedMs - sdkStartedMs},
                    {"first_text_callback_ms", firstCallbackMs},
                    {"backend_wall_ms", sdkFinishedMs},
                    {"prompt_tokens", result.PromptTokens},
                    {"text_callbacks", textCallbacks},
                    {"requested_max_tokens",
                     request.MaxTokens ? json(*request.MaxTokens) : json(nullptr)},
                    {"resolved_max_new_tokens", outputLimit},
                    {"sdk_completion_tokens", output.perf_metrics.get_num_generated_tokens()},
                    {"sdk_finish_reason",
                     output.finish_reasons.size() == 1
                         ? (output.finish_reasons.front() == ov::genai::GenerationFinishReason::STOP
                                ? "stop"
                            : output.finish_reasons.front() ==
                                    ov::genai::GenerationFinishReason::LENGTH
                                ? "length"
                                : "unexpected")
                         : "unexpected"},
                    {"num_ctx", request.NumCtx.value_or(contextCapacity)},
                    {"compiled_context_length", contextCapacity},
                    {"sdk_ttft_ms", output.perf_metrics.get_ttft().mean},
                    {"sdk_tokenization_ms", output.perf_metrics.get_tokenization_duration().mean},
                    {"sdk_inference_ms", output.perf_metrics.get_inference_duration().mean},
                    {"sdk_detokenization_ms",
                     output.perf_metrics.get_detokenization_duration().mean}};
                std::clog << "[echo-perf] " << timing.dump() << std::endl;
                // SDK metrics, never counts of callback chunks or re-encoded output.
                // Prompt count above is authoritative: this SDK's static pipeline
                // overwrites its input tensor before recording input-token metrics.
                // Known 2026.4.1.0 limitation: static-pipeline timing omits the first
                // prefill-sampled token, so its generated-token metric can undercount.
                // Expose the SDK value unchanged rather than fabricate an exact count.
                result.CompletionTokens = output.perf_metrics.get_num_generated_tokens();
                if (cancellationObserved) {
                    result.FinishReason = "cancelled";
                } else if (output.finish_reasons.size() == 1 &&
                           output.finish_reasons.front() ==
                               ov::genai::GenerationFinishReason::LENGTH) {
                    result.FinishReason = "length";
                } else if (output.finish_reasons.size() != 1 ||
                           output.finish_reasons.front() !=
                               ov::genai::GenerationFinishReason::STOP) {
                    throw std::runtime_error(
                        "OpenVINO returned an unexpected generation finish reason");
                }
                return result;
            } catch (const ov::Cancelled &) {
                unusable = true;
                throw;
            } catch (const std::exception &error) {
                unusable = true;
                std::throw_with_nested(std::runtime_error(
                    std::string("OpenVINO generation/callback failed; recreate the backend: ") +
                    error.what()));
            } catch (...) {
                // Do not retry partially streamed requests or trust possibly dirty KV
                // state. Leave destruction to the normal official SDK destructor.
                unusable = true;
                std::throw_with_nested(std::runtime_error(
                    "OpenVINO generation/callback failed; backend is now unusable and must be recreated"));
            }
        }
    } // namespace

    std::unique_ptr<InferenceBackend> makeOpenvinoBackend(const std::filesystem::path &modelPath,
                                                          const std::filesystem::path &cacheRoot,
                                                          const json &params,
                                                          const NpuContextPlan &plan) {
        return std::make_unique<OpenVinoBackend>(modelPath, cacheRoot, params, plan);
    }

} // namespace Echo::Inference