/*!
 * @brief EchoLM entry point and command-line options.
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
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "echo/inference/generation.hpp"
#include "echo/server/http_server.hpp"
#include "model_list.hpp"
#include "repl.hpp"
#include "startup.hpp"

#ifdef _WIN32
#include "echo/pull/model_pull.hpp"
#endif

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

    constexpr auto defaultModelId = "lfm2.5-1.2b-npu";
    constexpr unsigned short defaultPort = 18080;
    constexpr auto contextLengthEnv = "ECHO_CONTEXT_LENGTH";

    enum class Command { Serve, Pull, List, Check, Run };

    Command parseCommand(std::string_view command) {
        if (command == "serve") return Command::Serve;
        if (command == "pull") return Command::Pull;
        if (command == "list") return Command::List;
        if (command == "check") return Command::Check;
        if (command == "run") return Command::Run;
        throw std::invalid_argument("Unknown command: " + std::string(command) + "; use --help");
    }

    struct Options {
        std::string ModelsFile;
        std::filesystem::path ModelPath;
        std::string ModelId = defaultModelId;
        unsigned short Port = defaultPort;
        std::vector<std::string> CorsOrigins;
        bool Help = false;
        bool DryRun = false;
        bool Repair = false;
        bool Quiet = false;
        bool JsonOutput = false;
        Echo::App::ListFilter Filter = Echo::App::ListFilter::All;
        std::optional<size_t> DefaultContext;
    };

    std::vector<std::string> parseCorsOrigins(const std::string &value) {
        if (value == "*") return {"*"};

        static const std::regex originPattern(
            R"(https?://([a-zA-Z0-9.-]+|\[[a-fA-F0-9:]+\])(:[0-9]{1,5})?)");
        std::vector<std::string> origins;
        for (size_t start = 0;;) {
            const auto end = value.find(',', start);
            auto origin = value.substr(start, end == std::string::npos ? end : end - start);
            if (!std::regex_match(origin, originPattern)) {
                throw std::invalid_argument(
                    "--cors-origins expects '*' or a comma-separated list of HTTP(S) origins "
                    "without paths or spaces");
            }
            origins.push_back(std::move(origin));
            if (end == std::string::npos) return origins;
            start = end + 1;
        }
    }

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

    Options parseOptions(Command action, int argc, char **argv) {
        Options result;
        if (argc == 1 || (argc == 2 && (std::string_view(argv[1]) == "--help" ||
                                        std::string_view(argv[1]) == "-h"))) {
            result.Help = true;
            return result;
        }
        const bool requiresModel = action == Command::Pull || action == Command::Check ||
                                   action == Command::Run;
        if (requiresModel) result.ModelId.clear();
        int i = 2;
        if (action != Command::List && i < argc && argv[i][0] && argv[i][0] != '-')
            result.ModelId = argv[i++];
        for (; i < argc; ++i) {
            const std::string name = argv[i];
            if (name == "--help" || name == "-h") {
                result.Help = true;
                continue;
            }
            if (action == Command::Pull &&
                (name == "--dry-run" || name == "--repair" || name == "--quiet")) {
                if (name == "--dry-run") result.DryRun = true;
                if (name == "--repair") result.Repair = true;
                if (name == "--quiet") result.Quiet = true;
                continue;
            }
            if (action == Command::List) {
                if (name == "--json" || name == "-j") {
                    result.JsonOutput = true;
                    continue;
                }
                if (name.rfind("--filter=", 0) == 0) {
                    result.Filter = Echo::App::parseListFilter(std::string_view(name).substr(9));
                    continue;
                }
            }
            if (name != "--models-file" && name != "--model-path" &&
                !(action == Command::Serve && (name == "--port" || name == "--cors-origins")) &&
                !((action == Command::Serve || action == Command::Run) && name == "--default-context") &&
                !(action == Command::List && name == "--filter")) {
                throw std::invalid_argument("Unknown option: " + name);
            }
            if (++i == argc || std::string(argv[i]).empty() ||
                std::string(argv[i]).rfind("--", 0) == 0) {
                throw std::invalid_argument("Missing value for " + name);
            }
            const std::string value = argv[i];
            if (name == "--models-file") {
                result.ModelsFile = value;
            } else if (name == "--model-path") {
                result.ModelPath = std::filesystem::path(value);
            } else if (name == "--filter") {
                result.Filter = Echo::App::parseListFilter(value);
            } else if (name == "--default-context") {
                result.DefaultContext = parseDefaultContext(value, "--default-context");
            } else if (name == "--cors-origins") {
                result.CorsOrigins = parseCorsOrigins(value);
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
        if (requiresModel && !result.Help && result.ModelId.empty())
            throw std::invalid_argument("MODEL is required; use --help for usage");
        return result;
    }

} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::cout << "elm " << ECHO_VERSION << '\n';
        return 0;
    }
    auto action = Command::Serve;
    try {
        const bool globalHelp = argc == 2 && (std::string_view(argv[1]) == "--help" ||
                                               std::string_view(argv[1]) == "-h");
        if (argc > 1 && !globalHelp)
            action = parseCommand(argv[1]);
        const auto options = parseOptions(action, argc, argv);
        if (options.Help) {
            if (action == Command::Pull) {
                std::cout << "Usage: elm pull MODEL [--dry-run] [--repair] [--quiet]"
                             " [--model-path DIR] [--models-file FILE]\n"
                             "  MODEL             Catalog tag or model ID\n"
                             "  --dry-run         Show the download plan without writing or networking\n"
                             "  --repair          Replace only missing or invalid files at the pinned revision\n"
                             "  --quiet           Suppress download progress, not results or dry-run plans\n"
                             "  --models-file FILE  Read the catalog and its adjacent model_info.json\n"
                             "  --model-path DIR    Override ECHO_MODEL_PATH with an absolute library root\n"
                             "  Downloads are supported on Windows.\n";
                return 0;
            }
            if (action == Command::List) {
                std::cout << "Usage: elm list [--filter all|installed|not-installed] [--json|-j]"
                             " [--model-path DIR] [--models-file FILE]\n"
                             "  List catalog models and check required local files without"
                             " networking or hashing.\n";
                return 0;
            }
            if (action == Command::Check) {
                std::cout << "Usage: elm check MODEL [--model-path DIR] [--models-file FILE]\n"
                             "  Check required files, sizes and hashes offline on Windows.\n";
                return 0;
            }
            if (action == Command::Run) {
                std::cout << "Usage: elm run MODEL [--default-context TOKENS]"
                             " [--model-path DIR] [--models-file FILE]\n"
                             "  Chat with an installed model by tag or ID. No HTTP server is started.\n";
                return 0;
            }
            std::cout
                << "Echo: loopback-only OpenAI-compatible NPU server\n"
                   "Usage: elm serve [MODEL] [--port PORT] [--cors-origins ORIGINS] "
                   "[--default-context TOKENS] [--model-path DIR]\n"
                   "       elm run MODEL [--default-context TOKENS] [--model-path DIR]\n"
#ifdef _WIN32
                   "       elm pull MODEL [--dry-run] [--repair] [--quiet] [--model-path DIR]\n"
                   "       elm check MODEL [--model-path DIR]\n"
#endif
                   "       elm list [--filter all|installed|not-installed] [--json]\n"
                   "  MODEL             Installed model tag or ID (default: "
                << defaultModelId
                << ")\n"
                   "  --models-file FILE  Override the executable-relative model catalog\n"
                   "  --model-path DIR    Override ECHO_MODEL_PATH with an absolute library root\n"
                   "  --default-context TOKENS  Override "
                << contextLengthEnv
                << " and the catalog context default\n"
                   "  --port PORT       127.0.0.1 TCP port (default: "
                << defaultPort
                << ")\n"
                   "  --cors-origins ORIGINS  Comma-separated HTTP(S) origins or '*' (default: disabled)\n"
                   "  --help            Show this help\n"
                   "  --version         Show the application version\n";
            return 0;
        }
        const auto catalogPath = [&] {
            return options.ModelsFile.empty() ? Echo::App::defaultCatalogPath()
                                              : std::filesystem::path(options.ModelsFile);
        };
        if (action == Command::List) {
            Echo::App::listModels(catalogPath(), Echo::Inference::modelLibraryRoot(options.ModelPath),
                                  options.Filter, options.JsonOutput, std::cout);
            return 0;
        }
        if (action == Command::Pull || action == Command::Check) {
#ifdef _WIN32
            const auto library = Echo::Inference::modelLibraryRoot(options.ModelPath);
            if (action == Command::Check)
                return Echo::Pull::checkModel(options.ModelId, catalogPath(), library, std::cout) ? 0 : 1;
            const auto repairSlot = options.Repair && !options.DryRun
                ? Echo::App::reserveInferenceProcess() : Echo::App::WindowsHandle{};
            Echo::Pull::pullModel(options.ModelId, catalogPath(), library,
                                 {options.DryRun, options.Repair, options.Quiet}, std::cout);
            return 0;
#else
            throw std::runtime_error("Model download and verification are currently supported only on Windows");
#endif
        }
#if !defined(ECHO_WITH_OPENVINO) && !defined(ECHO_TRANSPORT_FIXTURE)
        throw std::runtime_error(
            "Unsupported build: Echo requires ECHO_WITH_OPENVINO and the real OpenVINO GenAI backend; "
            "no production mock backend or inference fallback is provided.");
#else
#ifdef ECHO_TRANSPORT_FIXTURE
        std::cerr << "[echo] TEST-ONLY transport fixture: no model inference\n";
#endif
        const auto defaultContext = options.DefaultContext ? options.DefaultContext
                                                           : environmentDefaultContext();
#if defined(_WIN32) && defined(ECHO_WITH_OPENVINO)
        const auto inferenceSlot = Echo::App::reserveInferenceProcess();
#endif
        if (action == Command::Run) {
            const auto model = Echo::Inference::readSelectedModel(catalogPath(), options.ModelId,
                                                                 defaultContext, options.ModelPath);
#if defined(_WIN32) && defined(ECHO_WITH_OPENVINO)
            Echo::App::configureBundledRuntime();
#endif
            std::cerr << "[echo] loading model " << model.Id << '\n';
            const auto plan = model.PlanFor(model.DefaultContext);
            Echo::Inference::GenerationWorker worker(loadBackend, model, plan, {model});
            Echo::Repl::run(worker, model, plan);
            return 0;
        }
        const auto models = Echo::Inference::readModelCatalog(catalogPath(), defaultContext,
                                                               options.ModelPath);
        const Echo::Inference::ModelSpec *initial = nullptr;
        for (const auto &model : models) {
            if (model.Id == options.ModelId || model.Tag == options.ModelId) {
                initial = &model;
                break;
            }
        }
        if (!initial) {
            throw std::invalid_argument("Selected model is not available: " + options.ModelId +
                                        "; check --model-path or ECHO_MODEL_PATH and select an installed model");
        }
#if defined(_WIN32) && defined(ECHO_WITH_OPENVINO)
        Echo::App::configureBundledRuntime();
#endif
        const auto initialPlan = initial->PlanFor(initial->DefaultContext);
        Echo::Inference::GenerationWorker worker(loadBackend, *initial, initialPlan, models);
        Echo::Server::RunHttpServer(options.Port, worker, initial->Id, options.CorsOrigins);
        return 0;
#endif
    } catch (const std::exception &error) {
        const auto *prefix = action == Command::Pull ? "[echo] pull error: "
            : action == Command::Run ? "[echo] run error: "
            : action == Command::Check ? "[echo] check error: "
            : action == Command::List ? "[echo] list error: " : "[echo] startup/server error: ";
        std::cerr << prefix << error.what() << '\n';
        return 1;
    }
}