/*!
 * @brief EchoLM server entry point and command-line options.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include "echo/inference/generation.hpp"
#include "echo/server/http_server.hpp"
#include "startup.hpp"

#if defined(ECHO_WITH_OPENVINO) || defined(ECHO_TRANSPORT_FIXTURE)
#include "echo/inference/openvino_backend.hpp"
#endif

namespace {

#if defined(ECHO_WITH_OPENVINO) || defined(ECHO_TRANSPORT_FIXTURE)
    std::unique_ptr<Echo::Inference::InferenceBackend>
    loadBackend(const Echo::Inference::ModelSpec &model,
                const Echo::Inference::NpuContextPlan &plan) {
        return Echo::Inference::makeOpenvinoBackend(model.Path, model.CacheDir, model.Params, plan);
    }
#endif

    constexpr auto defaultModelId = "qwen3-4b-npu";
    constexpr unsigned short defaultPort = 18080;
    constexpr auto contextLengthEnv = "ECHO_CONTEXT_LENGTH";

    struct Options {
        std::string ModelsFile;
        std::string ModelId = defaultModelId;
        unsigned short Port = defaultPort;
        bool Help = false;
        std::optional<size_t> DefaultContext;
    };

    size_t parseDefaultContext(const std::string &value, const char *source) {
        int tokens = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), tokens);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || tokens <= 0)
            throw std::invalid_argument(std::string(source) +
                                        " must be a positive integer token count");
        return static_cast<size_t>(tokens);
    }

#if defined(ECHO_WITH_OPENVINO) || defined(ECHO_TRANSPORT_FIXTURE)
    std::optional<size_t> environmentDefaultContext() {
#ifdef _WIN32
        char *value = nullptr;
        const auto status = _dupenv_s(&value, nullptr, contextLengthEnv);
        const std::unique_ptr<char, decltype(&std::free)> owner(value, &std::free);
        if (status != 0) throw std::runtime_error(std::string("Cannot read ") + contextLengthEnv);
#else
        const auto *value = std::getenv(contextLengthEnv);
#endif
        if (!value) return std::nullopt;
        return parseDefaultContext(value, contextLengthEnv);
    }
#endif

    Options parseOptions(int argc, char **argv) {
        Options result;
        if (argc == 1 || (argc == 2 && (std::string_view(argv[1]) == "--help" ||
                                        std::string_view(argv[1]) == "-h"))) {
            result.Help = true;
            return result;
        }
        if (std::string_view(argv[1]) != "serve")
            throw std::invalid_argument("Expected 'serve'; use --help for usage");
        int i = 2;
        if (i < argc && argv[i][0] && argv[i][0] != '-') result.ModelId = argv[i++];
        for (; i < argc; ++i) {
            const std::string name = argv[i];
            if (name == "--help" || name == "-h") {
                result.Help = true;
                continue;
            }
            if (name != "--port" && name != "--models-file" && name != "--default-context") {
                throw std::invalid_argument("Unknown option: " + name);
            }
            if (++i == argc || std::string(argv[i]).empty() ||
                std::string(argv[i]).rfind("--", 0) == 0) {
                throw std::invalid_argument("Missing value for " + name);
            }
            const std::string value = argv[i];
            if (name == "--models-file") {
                result.ModelsFile = value;
            } else if (name == "--default-context") {
                result.DefaultContext = parseDefaultContext(value, "--default-context");
            } else {
                unsigned port = 0;
                const auto parsed =
                    std::from_chars(value.data(), value.data() + value.size(), port);
                if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
                    port == 0 || port > 65535) {
                    throw std::invalid_argument("--port must be an integer from 1 to 65535");
                }
                result.Port = static_cast<unsigned short>(port);
            }
        }
        return result;
    }

} // namespace

int main(int argc, char **argv) {
    try {
        auto options = parseOptions(argc, argv);
        if (options.Help) {
            std::cout
                << "Echo: loopback-only OpenAI-compatible NPU server\n"
                   "Usage: echo_server serve [MODEL_ID] [--port PORT] [--default-context TOKENS]\n"
                   "  MODEL_ID          Installed model (default: "
                << defaultModelId
                << ")\n"
                   "  --models-file FILE  Override the executable-relative model catalog\n"
                   "  --default-context TOKENS  Override "
                << contextLengthEnv
                << " and the catalog context default\n"
                   "  --port PORT       127.0.0.1 TCP port (default: "
                << defaultPort
                << ")\n"
                   "  --help            Show this help\n";
            return 0;
        }
#if !defined(ECHO_WITH_OPENVINO) && !defined(ECHO_TRANSPORT_FIXTURE)
        throw std::runtime_error(
            "Unsupported build: Echo requires ECHO_WITH_OPENVINO and the real OpenVINO GenAI backend; "
            "no production mock backend or inference fallback is provided.");
#else
#ifdef ECHO_TRANSPORT_FIXTURE
        std::cerr << "[echo] TEST-ONLY transport fixture: no model inference\n";
#endif
        if (!options.DefaultContext) options.DefaultContext = environmentDefaultContext();
        const auto catalog = options.ModelsFile.empty() ? Echo::App::defaultCatalogPath()
                                                        : std::filesystem::path(options.ModelsFile);
        const auto models = Echo::Inference::readModelCatalog(catalog, options.DefaultContext);
        const Echo::Inference::ModelSpec *initial = nullptr;
        for (const auto &model : models) {
            if (model.Id == options.ModelId) {
                initial = &model;
            }
        }
        if (!initial) {
            throw std::invalid_argument("Selected model is not available: " + options.ModelId +
                                        "; check ECHO_MODEL_PATH or select an installed model ID");
        }
#if defined(_WIN32) && defined(ECHO_WITH_OPENVINO)
        const auto inferenceSlot = Echo::App::reserveInferenceProcess();
        Echo::App::configureBundledRuntime();
#endif
        const auto initialPlan = initial->PlanFor(initial->DefaultContext);
        Echo::Inference::GenerationWorker worker(loadBackend, *initial, initialPlan, models);
        Echo::Server::RunHttpServer(options.Port, worker, options.ModelId);
        return 0;
#endif
    } catch (const std::exception &error) {
        std::cerr << "[echo] startup/server error: " << error.what() << '\n';
        return 1;
    }
}