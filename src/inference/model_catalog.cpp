/*!
 * @brief Model catalog loading and lookup.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <utility>

#include "echo/inference/model_catalog.hpp"
#include "echo/model/catalog.hpp"

namespace Echo::Inference {

    NpuContextPlan ModelSpec::PlanFor(size_t budget) const {
        if (budget > ContextCapacity)
            throw std::invalid_argument("num_ctx exceeds effective capacity");
        return planNpuContext(Params, ModelContextLength, budget);
    }

    void ModelSpec::PrepareChat(InferenceRequest &request) const {
        std::visit([&](const auto &codec) {
            codec.Prepare(request, {ThinkingRequired, SupportsThinking, SupportsTools});
        }, ChatCodec);
    }

    Chat::SelectedDecoder ModelSpec::CreateDecoder(const InferenceRequest &request) const {
        return std::visit([&](const auto &codec) -> Chat::SelectedDecoder {
            return codec.CreateDecoder(request);
        }, ChatCodec);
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

    namespace {
        ModelSpec installedSpec(const Model::CatalogEntry &model, const std::filesystem::path &dir,
                                const std::filesystem::path &library,
                                std::optional<size_t> defaultOverride) {
            const auto &name = model.Name;
            const auto &entry = model.Metadata;
            if (const auto missing = Model::firstMissingFile(dir, model))
                throw std::invalid_argument("Installed model file is missing: " + missing->string());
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
            const auto codec = Chat::Resolve(entry.value("chat_codec", std::string("default")));
            const auto limit = *readInstalledContextLimit(dir, true);
            const auto capacity = planNpuContext(params, limit).RequestCapacity();
            return {name, dir, think && !toggleable, think || toggleable,
                              entry.value("tools", false), capacity,
                              std::min(defaultOverride.value_or(requested), capacity), limit,
                              library / "cache" / "openvino" / name, params, model.Tag,
                              codec};
        }
    } // namespace

    std::vector<ModelSpec> readLibraryModelList(const json &document,
                                                std::optional<size_t> defaultOverride,
                                                const std::filesystem::path &library) {
        const auto catalog = Model::parseCatalog(document);
        const auto modelsDir = library / catalog.ModelPath;
        std::vector<ModelSpec> result;
        for (const auto &model : catalog.Entries) {
            const auto dir = modelsDir / model.Name;
            if (std::filesystem::exists(dir))
                result.push_back(installedSpec(model, dir, library, defaultOverride));
        }

        if (result.empty())
            throw std::invalid_argument("No catalog models installed under " + modelsDir.string() +
                                        "; check ECHO_MODEL_PATH");
        return result;
    }

    ModelSpec readSelectedModel(const std::filesystem::path &filename, std::string_view selector,
                                std::optional<size_t> defaultOverride,
                                const std::filesystem::path &libraryOverride) {
        const auto library = modelLibraryRoot(libraryOverride);
        const auto catalog = Model::parseCatalog(Model::readManifest(filename));
        const Model::CatalogEntry *selected = nullptr;
        for (const auto &entry : catalog.Entries) {
            if (entry.Name != selector && entry.Tag != selector) continue;
            if (selected) throw std::invalid_argument("Ambiguous model: " + std::string(selector));
            selected = &entry;
        }
        if (!selected) throw std::invalid_argument("Unknown model: " + std::string(selector));
        const auto dir = library / catalog.ModelPath / selected->Name;
        if (!std::filesystem::exists(dir))
            throw std::invalid_argument("Model not installed: " + selected->Name +
                                        " under " + library.u8string() + "; run elm pull " +
                                        selected->Name + " using the same model library");
        return installedSpec(*selected, dir, library, defaultOverride);
    }

    std::vector<ModelSpec> readModelCatalog(const std::filesystem::path &filename,
                                            std::optional<size_t> defaultOverride,
                                            const std::filesystem::path &libraryOverride) {
        const auto document = Model::readManifest(filename);
        return readLibraryModelList(document, defaultOverride, modelLibraryRoot(libraryOverride));
    }

} // namespace Echo::Inference
