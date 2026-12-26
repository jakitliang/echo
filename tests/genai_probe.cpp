/*!
 * @brief Standalone OpenVINO GenAI SDK diagnostic.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

// Independent SDK-only diagnostic. No Echo backend, protocol, queue or HTTP.
#include <chrono>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

#include <nlohmann/json.hpp>
#include <openvino/genai/chat_history.hpp>
#include <openvino/genai/json_container.hpp>
#include <openvino/genai/llm_pipeline.hpp>
#include <openvino/genai/text_streamer.hpp>
#include <openvino/openvino.hpp>

#ifdef _WIN32
#include "../src/app/startup.hpp"
#endif

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct TimedTextStreamer : ov::genai::TextStreamer {
    TimedTextStreamer(const ov::genai::Tokenizer &tokenizer,
                      std::function<ov::genai::CallbackTypeVariant(std::string)> callback,
                      Clock::time_point start)
        : TextStreamer(tokenizer, std::move(callback)), startedAt(start) {}

    ov::genai::StreamingStatus write(int64_t token) override {
        if (FirstTokenMs < 0)
            FirstTokenMs =
                std::chrono::duration<double, std::milli>(Clock::now() - startedAt).count();
        ++TokenCallbacks;
        TokenIds.push_back(token);
        return TextStreamer::write(token);
    }

    ov::genai::StreamingStatus write(const std::vector<int64_t> &tokens) override {
        if (!tokens.empty() && FirstTokenMs < 0)
            FirstTokenMs =
                std::chrono::duration<double, std::milli>(Clock::now() - startedAt).count();
        TokenCallbacks += tokens.size();
        TokenIds.insert(TokenIds.end(), tokens.begin(), tokens.end());
        for (const auto token : tokens) {
            const auto status = TextStreamer::write(token);
            if (status != ov::genai::StreamingStatus::RUNNING) return status;
        }
        return ov::genai::StreamingStatus::RUNNING;
    }

    double FirstTokenMs = -1;
    size_t TokenCallbacks = 0;
    std::vector<int64_t> TokenIds;

  private:
    Clock::time_point startedAt;
};

json readJson(const char *path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open diagnostic input");
    json value;
    input >> value;
    return value;
}

ov::AnyMap diagnosticProperties(const json &config) {
    if (config.at("NPUW_DEVICES") != "NPU" || config.at("NPUW_FALLBACK_EXEC") != false)
        throw std::invalid_argument("Strict NPU and disabled fallback required");
    ov::AnyMap result;
    for (const auto &item : config.items()) {
        const auto &value = item.value();
        if (item.key() == "++NPUW_LLM_PREFILL_CONFIG") {
            if (!value.is_object() || value.empty())
                throw std::invalid_argument("Nonempty restricted prefill map required");
            ov::AnyMap stage;
            for (const auto &setting : value.items()) {
                if (setting.key() == "NPU_TILES" && setting.value().is_number_integer() &&
                    (setting.value() == 1 || setting.value() == 2))
                    stage[setting.key()] = setting.value().get<int64_t>();
                else if (setting.key() == "NPUW_FUNCALL_ASYNC" && setting.value().is_boolean())
                    stage[setting.key()] = setting.value().get<bool>();
                else
                    throw std::invalid_argument("Unapproved prefill diagnostic override: " +
                                                setting.key());
            }
            result[item.key()] = stage;
        } else if (value.is_boolean())
            result[item.key()] = value.get<bool>();
        else if (value.is_string())
            result[item.key()] = value.get<std::string>();
        else if (value.is_number_integer())
            result[item.key()] = value.get<int64_t>();
        else
            throw std::invalid_argument("Unsupported diagnostic property");
    }
    return result;
}

ov::AnyMap diagnosticCoreProperties(json config) {
    for (const auto &alias : {"MAX_PROMPT_LEN", "MIN_RESPONSE_LEN", "PREFILL_HINT"}) {
        const std::string destination = std::string("NPUW_LLM_") + alias;
        if (config.contains(destination))
            throw std::invalid_argument("Ambiguous Core diagnostic configuration alias");
        config[destination] = config.at(alias);
        config.erase(alias);
    }
    auto properties = diagnosticProperties(config);
    properties["NPU_USE_NPUW"] = true;
    properties["NPUW_LLM"] = true;
    return properties;
}

std::unique_ptr<ov::genai::LLMPipeline> ownedPipeline(const char *model, const json &config) {
    if (config.at("CACHE_DIR") != "")
        throw std::invalid_argument("Owned adaptive probe requires empty top-level cache");
    ov::Core core;
    auto compiled = core.compile_model(std::string(model) + "/openvino_model.xml", "NPU",
                                       diagnosticCoreProperties(config));
    ov::genai::Tokenizer tokenizer(model, diagnosticProperties(config));
    ov::genai::GenerationConfig generation(std::string(model) + "/generation_config.json");
    return std::make_unique<ov::genai::LLMPipeline>(
        compiled.create_infer_request(), tokenizer,
        ov::genai::OptionalGenerationConfig{generation});
}

int main(int argc, char **argv) {
    try {
#ifdef _WIN32
        const auto inferenceSlot = Echo::App::reserveInferenceProcess();
#endif
        if (argc == 3 && std::string(argv[1]) == "--validate-config") {
            diagnosticProperties(readJson(argv[2]));
            std::cout << "Restricted diagnostic configuration valid; no model loaded" << std::endl;
            return 0;
        }
        if (argc == 4 && (std::string(argv[1]) == "--initialize-adaptive-pair" ||
                          std::string(argv[1]) == "--initialize-adaptive-owned")) {
            const bool owned = std::string(argv[1]) == "--initialize-adaptive-owned";
            const auto config = readJson(argv[3]);
            if (config.at("CACHE_DIR") != "")
                throw std::invalid_argument(
                    "Prototype initialization requires disabled pair serialization");
            const auto started = Clock::now();
            {
                std::unique_ptr<ov::genai::LLMPipeline> pipeline;
                // Keep all compile/tokenizer/request work inside measured load.
                // The filename Core overload releases its temporary model before
                // returning; no caller-owned original IR survives into KV allocation.
                if (owned) {
                    pipeline = ownedPipeline(argv[2], config);
                } else
                    pipeline = std::make_unique<ov::genai::LLMPipeline>(
                        argv[2], "NPU", diagnosticProperties(config));
                std::cout << json{{"event", "adaptive_pipeline_initialized"},
                                  {"construction", owned ? "compiled_request" : "model_path"},
                                  {"load_ms",
                                   std::chrono::duration<double, std::milli>(Clock::now() - started)
                                       .count()},
                                  {"inference_started", false}}
                                 .dump()
                          << std::endl;
            }
            std::cout << json{{"event", "adaptive_pipeline_destroyed"},
                              {"inference_started", false}}
                             .dump()
                      << std::endl;
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--compile-prefill-pair") {
            auto config = readJson(argv[3]);
            if (config.at("CACHE_DIR") != "")
                throw std::invalid_argument(
                    "Compile-only diagnostic requires disabled top-level cache");
            auto properties = diagnosticCoreProperties(config);
            ov::Core core;
            const auto started = Clock::now();
            auto compiled =
                core.compile_model(std::string(argv[2]) + "/openvino_model.xml", "NPU", properties);
            json report{{"event", "compile_only_returned"},
                        {"wall_ms",
                         std::chrono::duration<double, std::milli>(Clock::now() - started).count()},
                        {"runtime_build", ov::get_openvino_version().buildNumber},
                        {"inference_started", false},
                        {"pipeline_created", false}};
#ifdef _WIN32
            char buffers[2]{};
            if (GetEnvironmentVariableA("ECHO_ADAPTIVE_BUFFERS", buffers, sizeof(buffers)) == 1 &&
                buffers[0] == '1') {
                const auto buffersStarted = Clock::now();
                report["buffers_verified"] =
                    compiled.get_property("ECHO_ADAPTIVE_VERIFY_BUFFERS").as<bool>();
                report["buffer_verify_wall_ms"] =
                    std::chrono::duration<double, std::milli>(Clock::now() - buffersStarted)
                        .count();
            }
            PROCESS_MEMORY_COUNTERS_EX memory{};
            memory.cb = sizeof(memory);
            if (K32GetProcessMemoryInfo(GetCurrentProcess(),
                                        reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&memory),
                                        sizeof(memory))) {
                report["peak_working_set_bytes"] = memory.PeakWorkingSetSize;
                report["working_set_bytes"] = memory.WorkingSetSize;
                report["private_commit_bytes"] = memory.PrivateUsage;
            }
#endif
            std::cout << report.dump() << std::endl;
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--device-report") {
            ov::Core core;
            const auto version = ov::get_openvino_version();
            json report{{"runtime_build", version.buildNumber},
                        {"device", "NPU"},
                        {"note", "Read-only properties; no model compiled or inference started."}};
            report["supported_properties"] = json::array();
            bool supports_strides = false;
            bool supports_profiling = false;
            const auto supported = core.get_property("NPU", ov::supported_properties);
            for (const auto &property : supported) {
                const std::string name = property;
                report["supported_properties"].push_back(
                    json{{"name", name}, {"mutable", property.is_mutable()}});
                supports_strides = supports_strides || name == "NPU_ENABLE_STRIDES_FOR";
                supports_profiling = supports_profiling || name == "PERF_COUNT";
            }
            report["supports_strided_io_property"] = supports_strides;
            report["supports_profiling_property"] = supports_profiling;
            report["plugin_versions"] = json::object();
            for (const auto &plugin : core.get_versions("NPU"))
                report["plugin_versions"][plugin.first] =
                    json{{"build", plugin.second.buildNumber},
                         {"description", plugin.second.description}};
            for (const auto &name : {"FULL_DEVICE_NAME", "DEVICE_ARCHITECTURE",
                                     "NPU_COMPILER_VERSION", "NPU_MAX_TILES"}) {
                try {
                    report[name] = core.get_property("NPU", name).as<std::string>();
                } catch (const std::exception &error) {
                    report[name] = json{{"error", error.what()}};
                }
            }
            std::cout << report.dump() << std::endl;
            return 0;
        }
        const bool adaptive_generate =
            argc == 5 && std::string(argv[1]) == "--generate-adaptive-owned";
        if (adaptive_generate) {
            --argc;
            ++argv;
        }
        if (argc != 4) throw std::invalid_argument("Usage: echo_genai_probe MODEL CONFIG REQUEST");
        const auto propertiesJson = readJson(argv[2]);
        const auto properties = diagnosticProperties(propertiesJson);
        const auto body = readJson(argv[3]);
        const auto requests = body.value("probe_requests", json::array());
        if (!requests.is_array() || requests.size() > 12)
            throw std::invalid_argument("At most twelve synthetic performance requests permitted");
        if (!requests.empty() && !body.value("probe_synthetic_tools", false))
            throw std::invalid_argument("Performance sequence requires synthetic-fixture opt-in");
        for (const auto &request : requests) {
            if (!request.at("messages").is_array() || !request.at("tools").is_array() ||
                !request.at("max_tokens").is_number_integer() ||
                request.at("max_tokens").get<int64_t>() < 1 ||
                request.at("max_tokens").get<int64_t>() > 128)
                throw std::invalid_argument("Invalid bounded synthetic performance request");
        }
        if (!body.at("tools").empty() && !body.value("probe_synthetic_tools", false))
            throw std::invalid_argument(
                "Tool diagnostics require explicit synthetic-fixture opt-in");
        const auto loadStarted = Clock::now();
        auto pipelineOwner =
            adaptive_generate
                ? ownedPipeline(argv[1], propertiesJson)
                : std::make_unique<ov::genai::LLMPipeline>(argv[1], "NPU", properties);
        auto &pipeline = *pipelineOwner;
        const auto loadMs =
            std::chrono::duration<double, std::milli>(Clock::now() - loadStarted).count();
        auto tokenizer = pipeline.get_tokenizer();
        const ov::genai::ChatHistory history(
            ov::genai::JsonContainer::from_json_string(body.at("messages").dump()));
        const std::optional<ov::genai::JsonContainer> tools{
            ov::genai::JsonContainer::from_json_string(body.at("tools").dump())};
        const std::optional<ov::genai::JsonContainer> context{
            ov::genai::JsonContainer::from_json_string(body.at("chat_template_kwargs").dump())};
        auto prompt = tokenizer.apply_chat_template(history, true, {}, tools, context);
        const ov::AnyMap encodeOptions{{"add_special_tokens", true}, {"truncation", false}};
        const auto ids = tokenizer.encode(prompt, encodeOptions);
        uint64_t hash = 14695981039346656037ULL;
        for (unsigned char byte : prompt) {
            hash ^= byte;
            hash *= 1099511628211ULL;
        }
        auto config = pipeline.get_generation_config();
        config.apply_chat_template = false;
        config.max_new_tokens = body.at("max_tokens").get<size_t>();
        config.max_length = std::numeric_limits<size_t>::max();
        config.min_new_tokens = 0;
        config.ignore_eos = false;
        config.echo = false;
        config.num_beams = 1;
        config.num_beam_groups = 1;
        config.num_return_sequences = 1;
        config.do_sample = false;
        config.temperature = 1.0f;
        config.top_p = 1.0f;
        config.top_k = std::numeric_limits<size_t>::max();
        config.stop_strings.clear();
        config.include_stop_str_in_output = false;
        config.parsers.clear();
        config.validate();
        std::cout << json{{"load_ms", loadMs},
                          {"prompt_tokens", ids.input_ids.get_size()},
                          {"prompt_bytes", prompt.size()},
                          {"prompt_fnv1a64", std::to_string(hash)},
                          {"config", propertiesJson}}
                         .dump()
                  << std::endl;
        const std::vector<size_t> sweepLengths{25, 127, 128, 129, 256, 539};
        const bool sweep = body.value("probe_sweep", false);
        const auto modes = body.value("probe_modes", std::vector<std::string>{"token"});
        if (modes.empty()) throw std::invalid_argument("At least one probe mode required");
        if (sweep && !requests.empty())
            throw std::invalid_argument("Sweep and performance sequence are exclusive");
        const int rounds = requests.empty() ? (sweep ? 12 : body.value("probe_rounds", 3))
                                            : static_cast<int>(requests.size());
        for (int round = 0; round < rounds; ++round) {
            std::string caseName;
            if (!requests.empty()) {
                const auto &request = requests.at(round);
                caseName = request.at("name").get<std::string>();
                const ov::genai::ChatHistory requestHistory(
                    ov::genai::JsonContainer::from_json_string(request.at("messages").dump()));
                const std::optional<ov::genai::JsonContainer> requestTools{
                    ov::genai::JsonContainer::from_json_string(request.at("tools").dump())};
                prompt =
                    tokenizer.apply_chat_template(requestHistory, true, {}, requestTools, context);
                config.max_new_tokens = request.at("max_tokens").get<size_t>();
            }
            if (sweep) {
                const auto target = sweepLengths.at(round / 2);
                bool found = false;
                for (size_t count = 0; count <= target; ++count) {
                    std::string user = "Hi";
                    for (size_t i = 0; i < count; ++i)
                        user += " a";
                    const json messages = json::array(
                        {{{"role", "system"}, {"content", "You are a helpful assistant."}},
                         {{"role", "user"}, {"content", user}}});
                    const ov::genai::ChatHistory synthetic(
                        ov::genai::JsonContainer::from_json_string(messages.dump()));
                    prompt = tokenizer.apply_chat_template(synthetic, true, {}, tools, context);
                    if (tokenizer.encode(prompt, encodeOptions).input_ids.get_size() == target) {
                        found = true;
                        break;
                    }
                }
                if (!found)
                    throw std::runtime_error("Cannot construct exact synthetic sweep length");
                config.max_new_tokens = 1;
            }
            const auto actualTokens = tokenizer.encode(prompt, encodeOptions).input_ids.get_size();
            if (actualTokens + config.max_new_tokens >
                propertiesJson.at("MAX_PROMPT_LEN").get<size_t>() +
                    propertiesJson.at("MIN_RESPONSE_LEN").get<size_t>() - 1)
                throw std::invalid_argument(
                    "Synthetic request exceeds conservative total capacity");
            uint64_t actualHash = 14695981039346656037ULL;
            for (unsigned char byte : prompt) {
                actualHash ^= byte;
                actualHash *= 1099511628211ULL;
            }
            const auto start = Clock::now();
            double firstMs = -1;
            std::string answer;
            const std::function<ov::genai::StreamingStatus(std::string)> callback =
                [&](std::string text) {
                    if (!text.empty() && firstMs < 0)
                        firstMs =
                            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                    answer += text;
                    return ov::genai::StreamingStatus::RUNNING;
                };
            auto streamer = std::make_shared<TimedTextStreamer>(
                tokenizer,
                [&](std::string text) -> ov::genai::CallbackTypeVariant {
                    return callback(std::move(text));
                },
                start);
            const auto mode = modes.at(static_cast<size_t>(round) % modes.size());
            ov::genai::StreamerVariant selectedStreamer{std::monostate{}};
            if (mode == "token" || mode == "encoded")
                selectedStreamer = std::shared_ptr<ov::genai::StreamerBase>(streamer);
            else if (mode == "text")
                selectedStreamer = callback;
            else if (mode != "none")
                throw std::invalid_argument("Unknown probe mode");
            ov::genai::DecodedResults output;
            json encodedResultTokens = nullptr;
            if (mode == "encoded") {
                const auto exactIds = tokenizer.encode(prompt, encodeOptions);
                auto encoded = pipeline.generate(ov::genai::EncodedInputs{exactIds},
                                                 ov::genai::OptionalGenerationConfig{config},
                                                 selectedStreamer);
                encodedResultTokens = encoded.tokens;
                output.perf_metrics = encoded.perf_metrics;
                for (const auto &tokens : encoded.tokens)
                    output.texts.push_back(tokenizer.decode(tokens));
            } else {
                output = pipeline.generate(ov::genai::StringInputs{prompt},
                                           ov::genai::OptionalGenerationConfig{config},
                                           selectedStreamer);
            }
            const auto wallMs =
                std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            std::cout << json{{"round", round},
                              {"mode", mode},
                              {"first_callback_ms", firstMs},
                              {"wall_ms", wallMs},
                              {"case", caseName},
                              {"prompt_fnv1a64", std::to_string(actualHash)},
                              {"first_token_callback_ms", streamer->FirstTokenMs},
                              {"token_callbacks", streamer->TokenCallbacks},
                              {"actual_prompt_tokens",
                               tokenizer.encode(prompt, encodeOptions).input_ids.get_size()},
                              {"sdk_ttft_ms", output.perf_metrics.get_ttft().mean},
                              {"sdk_inference_ms",
                               output.perf_metrics.get_inference_duration().mean},
                              {"answer", answer},
                              {"sdk_texts", output.texts},
                              {"stream_token_ids", streamer->TokenIds},
                              {"encoded_result_tokens", encodedResultTokens},
                              {"stream_tokens_decoded", tokenizer.decode(streamer->TokenIds)},
                              {"stream_matches_sdk",
                               mode == "none"
                                   ? json(nullptr)
                                   : json(output.texts.size() == 1 && answer == output.texts[0])}}
                             .dump()
                      << std::endl;
        }
        if (adaptive_generate) {
            pipelineOwner.reset();
            std::cout << json{{"event", "adaptive_generation_pipeline_destroyed"}}.dump()
                      << std::endl;
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}