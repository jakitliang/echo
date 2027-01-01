/*!
 * @brief Tests for model metadata and catalog handling.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "echo/inference/model_catalog.hpp"

namespace {
    using Echo::Inference::json;
    namespace fs = std::filesystem;

    void require(bool condition, const char *message) {
        if (!condition) throw std::runtime_error(message);
    }

    template <typename F> void rejects(F action) {
        try {
            action();
        } catch (const std::exception &) {
            return;
        }
        throw std::runtime_error("Invalid catalog input accepted");
    }

    struct Fixture {
        fs::path Root;
        fs::path Model;
        json List;

        Fixture() {
            const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
            Root = fs::temp_directory_path() / ("echo-metadata-" + std::to_string(nonce));
            if (!fs::create_directory(Root))
                throw std::runtime_error("Temporary directory collision");
            Model = Root / "exports/ir/synthetic";
            fs::create_directories(Model);
            const json files = {"config.json", "generation_config.json", "openvino_model.xml",
                                "openvino_model.bin"};
            for (const auto &name : files)
                Write(name.get<std::string>(), json::object());
            Write("config.json", {{"max_position_embeddings", 20000}});
            const json params = {{"MIN_RESPONSE_LEN", 0},
                                 {"PREFILL_HINT", "DYNAMIC"},
                                 {"NPUW_LLM_PREFILL_CHUNK_SIZE", 128},
                                 {"NPUW_DEVICES", "NPU"},
                                 {"NPUW_FALLBACK_EXEC", false}};
            List = {{"model_path", "exports/ir"},
                    {"models",
                     {{"example",
                       {{"1b",
                         {{"name", "synthetic"},
                          {"files", files},
                          {"tools", true},
                          {"params", params},
                          {"default_context_length", 7001},
                          {"details", {{"think", true}, {"think_toggleable", true}}}}},
                        {"2b", {{"name", "not-installed"}, {"files", files}}}}}}}};
        }
        ~Fixture() {
            std::error_code ignored;
            fs::remove_all(Root, ignored);
        }
        void Write(const fs::path &name, const json &value) const {
            std::ofstream output(Model / name);
            output << value.dump();
            if (!output) throw std::runtime_error("Cannot write synthetic fixture");
        }
        json &Entry() {
            return List["models"]["example"]["1b"];
        }
        Echo::Inference::ModelSpec Load(std::optional<size_t> override = std::nullopt) const {
            auto models = Echo::Inference::readLibraryModelList(List, override, Root);
            require(models.size() == 1, "Uninstalled variants should be skipped");
            return models.front();
        }
    };

    void paths_and_schema() {
        Fixture f;
        const auto model = f.Load();
        require(fs::path(model.Path) == f.Model &&
                    model.CacheDir == f.Root / "cache/openvino/synthetic",
                "Wrong library paths");
        for (const auto *invalid : {"", "../models", "/models", "C:/models", "exports/../models"}) {
            f.List["model_path"] = invalid;
            rejects([&] { f.Load(); });
        }
        f.List["model_path"] = "exports/ir";
        f.Entry()["files"].push_back("../other.json");
        rejects([&] { f.Load(); });
        f.Entry()["files"].erase(f.Entry()["files"].size() - 1);
        fs::remove(f.Model / "generation_config.json");
        rejects([&] { f.Load(); });
    }

    void capacities_and_defaults() {
        Fixture f;
        const auto model = f.Load();
        require(model.ModelContextLength == 20000 && model.ContextCapacity == 19967 &&
                    model.DefaultContext == 7001,
                "Wrong installed, compiled, or request limit");
        const auto output = Echo::Inference::modelSpecToJson(model);
        require(output.at("context_capacity") == json({{"max", 19967},
                                                       {"default", 7001},
                                                       {"request_parameter", "num_ctx"},
                                                       {"source", "compiled_config"}}),
                "Wrong public context capacity");
        require(output.at("compiled_context_length") == 7001 &&
                    output.at("model_context_length") == 20000,
                "Conflated compiled and model limits");
        require(!output.contains("native_context_length") && !output.contains("source") &&
                    output.dump().find(f.Root.string()) == std::string::npos,
                "Legacy metadata or local paths exposed");
        const auto smaller = f.Load(503);
        require(smaller.DefaultContext == 503 && smaller.ContextCapacity == 19967 &&
                    smaller.PlanFor(smaller.DefaultContext).Prompt == 504,
                "Startup override did not change the compile plan or changed the model ceiling");
        require(f.Load(30000).DefaultContext == 19967, "Request override not capped");
        f.Write("config.json",
                {{"max_position_embeddings", 20000}, {"text_config", {{"context_length", 11999}}}});
        require(f.Load().ContextCapacity == 11903 && f.Load().ModelContextLength == 11999,
                "Installed text context_length was not enforced");
        for (const auto max : {40960, 128000}) {
            f.Write("config.json", {{"text_config", {{"max_position_embeddings", max}}}});
            require(f.Load().ContextCapacity == static_cast<size_t>(max - 1),
                    "Prompt length did not follow the installed model");
        }
        for (const auto &invalid :
             std::vector<json>{0, -1, 1.5, true, "32768", nullptr, 2147483648ULL}) {
            f.Write("config.json", {{"max_position_embeddings", invalid}});
            rejects([&] { f.Load(); });
            f.Write("config.json", {{"max_position_embeddings", 20000}});
            f.Entry()["default_context_length"] = invalid;
            rejects([&] { f.Load(); });
            f.Entry()["default_context_length"] = 7001;
        }
        f.Entry().erase("default_context_length");
        rejects([&] { f.Load(); });
        f.Entry()["default_context_length"] = 7001;
        f.Write("config.json", {{"context_length", 40960}});
        rejects([&] { f.Load(); });
        f.Write("config.json", {{"max_position_embeddings", 20000}});
        for (const auto *forbidden : {"MAX_PROMPT_LEN", "NPUW_LLM_MAX_PROMPT_LEN", "CACHE_DIR"}) {
            f.Entry()["params"][forbidden] = 32768;
            rejects([&] { f.Load(); });
            f.Entry()["params"].erase(forbidden);
        }
        f.Entry()["params"]["NPUW_FALLBACK_EXEC"] = true;
        rejects([&] { f.Load(); });
    }

    void thinking_policies() {
        Fixture f;
        auto model = f.Load();
        Echo::Inference::InferenceRequest request;
        model.PrepareChat(request);
        require(!request.ThinkingExplicit &&
                    !Echo::Inference::modelSpecToJson(model).contains("thinking"),
                "Toggleable thinking must preserve the template default");
        require(Echo::Inference::modelSpecToJson(model).at("capabilities") ==
                    json::array({"thinking", "tools"}),
                "Published capabilities changed");
        f.Entry()["details"]["think_toggleable"] = false;
        model = f.Load();
        model.PrepareChat(request);
        require(request.ThinkingExplicit && request.Thinking, "Required thinking was not enabled");
        request.Thinking = false;
        rejects([&] { model.PrepareChat(request); });
        f.Entry()["details"]["think"] = false;
        f.Entry()["tools"] = false;
        model = f.Load();
        request = {};
        model.PrepareChat(request);
        require(request.ThinkingExplicit && !request.Thinking,
                "Unsupported thinking was not disabled");
        require(Echo::Inference::modelSpecToJson(model).at("capabilities") == json::array(),
                "Unsupported capabilities should be published as empty");
        request.Thinking = true;
        rejects([&] { model.PrepareChat(request); });
        f.Entry()["chat_codec"] = "not-a-codec";
        rejects([&] { f.Load(); });
    }

    void lfm25_reasoning_toggle() {
        Fixture f;
        f.Entry()["chat_codec"] = "lfm2.5-reasoning";
        const auto model = f.Load();
        const auto metadata = Echo::Inference::modelSpecToJson(model);
        require(metadata.at("supports_thinking") == true && metadata.at("thinking_required") == false,
                "LFM2.5 reasoning must be advertised as toggleable");
        for (const auto enabled : {std::optional<bool>{}, std::optional<bool>{true},
                                   std::optional<bool>{false}}) {
            Echo::Inference::InferenceRequest request;
            request.ThinkingExplicit = enabled.has_value();
            request.Thinking = enabled.value_or(false);
            model.PrepareChat(request);
            const bool skip = enabled == false;
            require(static_cast<bool>(request.AdaptRenderedPrompt) == skip,
                    "LFM2.5 must only prefill an empty thought when explicitly disabled");
            if (!skip) continue;
            std::string prompt = "user mentions <think>\nassistant\n<think>";
            request.AdaptRenderedPrompt(prompt);
            require(prompt == "user mentions <think>\nassistant\n<think>\n</think>\n",
                    "LFM2.5 must close only the final thought");
            std::string invalid = "user mentions <think>\nassistant\n";
            rejects([&] { request.AdaptRenderedPrompt(invalid); });
        }

        f.Entry()["chat_codec"] = "lfm2.5";
        f.Entry()["details"] = {{"think", false}, {"think_toggleable", false}};
        Echo::Inference::InferenceRequest instruct;
        f.Load().PrepareChat(instruct);
        require(instruct.ThinkingExplicit && !instruct.Thinking && !instruct.AdaptRenderedPrompt,
                "LFM2.5 Instruct must not use the reasoning prefill");
    }

    void physical_alignment() {
        const json dynamic = {{"MIN_RESPONSE_LEN", 0},
                              {"PREFILL_HINT", "DYNAMIC"},
                              {"NPUW_LLM_PREFILL_CHUNK_SIZE", 128}};
        const auto sixteen_k = Echo::Inference::planNpuContext(dynamic, 40960, 16384);
        require(sixteen_k.Prompt == 16385 && sixteen_k.Response == 0 &&
                    sixteen_k.KvSlots == 16512 && sixteen_k.RequestCapacity() == 16384,
                "16K request budget did not include a separate GenAI generation slot");
        rejects([&] { Echo::Inference::planNpuContext(dynamic, 40960, 40960); });

        json config = {{"MAX_PROMPT_LEN", 4000},
                       {"MIN_RESPONSE_LEN", 197},
                       {"PREFILL_HINT", "DYNAMIC"},
                       {"NPUW_LLM_PREFILL_CHUNK_SIZE", 128}};
        auto plan = Echo::Inference::planNpuContext(config, 4215);
        require(plan.Prompt == 3840 && plan.Response == 197 && plan.KvSlots == 4096 &&
                    plan.RequestCapacity() == 4036,
                "Unaligned prompt/reserve escaped the physical cap");
        plan = Echo::Inference::planNpuContext(config, 150);
        require(plan.Prompt == 64 && plan.Response == 64 && plan.KvSlots == 128,
                "Oversized response reserve consumed the entire model context");
        rejects([&] { Echo::Inference::planNpuContext(config, 63); });
        config["PREFILL_HINT"] = "STATIC";
        plan = Echo::Inference::planNpuContext(config, 4224);
        require(plan.Prompt == 3968 && plan.KvSlots == 4224, "Static prefill used chunk alignment");
        config.erase("PREFILL_HINT");
        config.erase("NPUW_LLM_PREFILL_CHUNK_SIZE");
        plan = Echo::Inference::planNpuContext(config, 4215);
        require(plan.Prompt == 3072 && plan.KvSlots == 3328,
                "Stock default chunk was not accounted for");
    }
} // namespace

int main() {
    try {
        paths_and_schema();
        capacities_and_defaults();
        thinking_policies();
        lfm25_reasoning_toggle();
        physical_alignment();
        std::cout << "Model metadata tests passed (synthetic only; no inference)\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
