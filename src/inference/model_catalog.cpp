/*!
 * @brief Model catalog loading and lookup.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <algorithm>
#include <fstream>
#include <regex>
#include <set>
#include <stdexcept>
#include <utility>

#include "echo/inference/model_catalog.hpp"

namespace Echo::Inference {

    NpuContextPlan ModelSpec::PlanFor(size_t budget) const {
        if (budget > ContextCapacity)
            throw std::invalid_argument("num_ctx exceeds effective capacity");
        return planNpuContext(Params, ModelContextLength, budget);
    }

    void applyModelThinking(const ModelSpec &model, InferenceRequest &request) {
        if (!request.ThinkingExplicit && (!model.SupportsThinking || model.ThinkingRequired)) {
            request.Thinking = model.ThinkingRequired;
            request.ThinkingExplicit = true;
        }

        if (request.ThinkingExplicit && request.Thinking && !model.SupportsThinking)
            throw std::invalid_argument("Selected model does not support thinking");
        if (request.ThinkingExplicit && !request.Thinking && model.ThinkingRequired)
            throw std::invalid_argument(
                "Selected model requires native thinking; cannot disable it");
    }

    void validateModelTools(const ModelSpec &model, const InferenceRequest &request) {
        if (model.SupportsTools) return;
        const auto toolHistory =
            std::any_of(request.Messages.begin(), request.Messages.end(), [](const json &message) {
                return message.at("role") == "tool" || message.contains("tool_calls");
            });
        if (!request.Tools.empty() || toolHistory)
            throw std::invalid_argument("Selected model does not support tools");
    }

    std::optional<size_t> readInstalledContextLimit(const std::filesystem::path &dir,
                                                    bool requirePositionLimit) {
        const auto filename = dir / "config.json";
        if (!requirePositionLimit && !std::filesystem::exists(filename)) return std::nullopt;
        std::ifstream input(filename);
        if (!input)
            throw std::invalid_argument("Cannot open installed model configuration: " +
                                        filename.string());
        const auto config = json::parse(input);
        if (!config.is_object())
            throw std::invalid_argument("Model configuration must be an object");
        const auto text = config.value("text_config", json::object());
        std::optional<size_t> limit;
        const auto readLimit = [&](const char *key) {
            for (const auto *section : {&config, &text}) {
                if (!section->contains(key)) continue;
                const auto value = positiveContextLength(section->at(key));
                limit = limit ? std::min(*limit, value) : value;
            }
        };
        readLimit("max_position_embeddings");
        if (requirePositionLimit && !limit)
            throw std::invalid_argument("Missing max_position_embeddings in the installed model: " +
                                        dir.string());
        readLimit("context_length");
        return limit;
    }

    json modelSpecToJson(const ModelSpec &model) {
        json capabilities = json::array();
        if (model.SupportsThinking) capabilities.push_back("thinking");
        if (model.SupportsTools) capabilities.push_back("tools");
        json entry = {
            {"id", model.Id},
            {"object", "model"},
            {"created", 0},
            {"owned_by", "echo"},
            {"thinking_required", model.ThinkingRequired},
            {"supports_thinking", model.SupportsThinking},
            {"supports_tools", model.SupportsTools},
            {"capabilities", std::move(capabilities)},
            {"context_mode", "request_limit"},
            {"context_capacity",
             {{"max", model.ContextCapacity},
              {"default", model.DefaultContext},
              {"request_parameter", "num_ctx"},
              {"source", "compiled_config"}}},
            {"compiled_context_length", model.PlanFor(model.DefaultContext).RequestCapacity()},
            {"model_context_length", model.ModelContextLength}};
        if (!model.SupportsThinking || model.ThinkingRequired)
            entry["thinking"] = {{"default_enabled", model.ThinkingRequired},
                                 {"can_disable", !model.ThinkingRequired}};
        return entry;
    }

    std::vector<ModelSpec> readLibraryModelList(const json &document,
                                                std::optional<size_t> defaultOverride,
                                                const std::filesystem::path &library) {
        if (!document.is_object() || !document.contains("model_path") ||
            !document.contains("models") || !document.at("models").is_object() ||
            document.at("models").empty())
            throw std::invalid_argument(
                "Expected model_list.json format: model_path and a nonempty models object; legacy catalogs are not supported");
        static const std::regex safeName("[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?");
        static const std::regex safeModelPath("[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?"
                                              "(?:/[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?)*");
        const auto modelPath = document.at("model_path").get<std::string>();
        if (!std::regex_match(modelPath, safeModelPath))
            throw std::invalid_argument("model_path must be a relative path within the library");
        const auto modelsDir = library / modelPath;
        std::set<std::string> names;
        std::vector<ModelSpec> result;
        for (const auto &family : document.at("models")) {
            if (!family.is_object() || family.empty())
                throw std::invalid_argument("Model family must contain variants");
            for (const auto &entry : family) {
                const auto name = entry.at("name").get<std::string>();
                if (!std::regex_match(name, safeName) || !names.insert(name).second)
                    throw std::invalid_argument("Invalid or duplicate model name: " + name);
                std::set<std::string> files;
                if (!entry.at("files").is_array())
                    throw std::invalid_argument("Model list entry requires a files array: " + name);
                for (const auto &item : entry.at("files")) {
                    const auto file = item.get<std::string>();
                    if (!std::regex_match(file, safeName) || !files.insert(file).second)
                        throw std::invalid_argument("Invalid or duplicate model file: " + file);
                }
                for (const auto *required : {"config.json", "generation_config.json",
                                             "openvino_model.xml", "openvino_model.bin"}) {
                    if (!files.count(required))
                        throw std::invalid_argument("Model list omits required file: " +
                                                    std::string(required));
                }
                const auto dir = modelsDir / name;
                if (!std::filesystem::exists(dir)) continue;
                for (const auto &file : files) {
                    const auto path = dir / file;
                    if (!std::filesystem::is_regular_file(path))
                        throw std::invalid_argument("Installed model file is missing: " +
                                                    path.string());
                }
                const auto &params = entry.at("params");
                if (!params.is_object() || params.at("NPUW_DEVICES") != "NPU" ||
                    params.at("NPUW_FALLBACK_EXEC") != false || params.contains("CACHE_DIR"))
                    throw std::invalid_argument(
                        "Model params require NPU only, no fallback or CACHE_DIR: " + name);
                if (params.contains("MAX_PROMPT_LEN") || params.contains("NPUW_LLM_MAX_PROMPT_LEN"))
                    throw std::invalid_argument(
                        "Model params cannot override the derived NPU prompt length: " + name);
                size_t requested;
                try {
                    if (!entry.contains("default_context_length"))
                        throw std::invalid_argument("Missing default_context_length");
                    requested = positiveContextLength(entry.at("default_context_length"));
                } catch (const std::invalid_argument &) {
                    throw std::invalid_argument(
                        "default_context_length must be a positive bounded integer: " + name);
                }
                const auto details = entry.value("details", json::object());
                if (!details.is_object())
                    throw std::invalid_argument("Model details must be an object: " + name);
                const bool think = details.value("think", false);
                const bool toggleable = details.value("think_toggleable", false);
                const auto limit = *readInstalledContextLimit(dir, true);
                const auto capacity = planNpuContext(params, limit).RequestCapacity();
                result.push_back({name, dir, think && !toggleable, think || toggleable,
                                  entry.value("tools", false), capacity,
                                  std::min(defaultOverride.value_or(requested), capacity), limit,
                                  library / "cache" / "openvino" / name, params});
            }
        }
        if (result.empty())
            throw std::invalid_argument("No catalog models installed under " + modelsDir.string() +
                                        "; check ECHO_MODEL_PATH");
        return result;
    }

    std::vector<ModelSpec> readModelCatalog(const std::filesystem::path &filename,
                                            std::optional<size_t> defaultOverride) {
        std::ifstream input(filename);
        if (!input) throw std::invalid_argument("Cannot open model catalog: " + filename.string());
        return readLibraryModelList(json::parse(input), defaultOverride, modelLibraryRoot());
    }

} // namespace Echo::Inference
