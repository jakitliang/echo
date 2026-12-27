/*!
 * @brief Diagnostic probe for the Echo inference backend.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "echo/inference/openvino_backend.hpp"
#include "echo/inference/model_catalog.hpp"
#include "echo/protocol/protocol.hpp"
#include "../src/app/startup.hpp"

int main(int argc, char **argv) {
    try {
        if (argc != 4) {
            throw std::invalid_argument("Usage: echo_backend_probe MODEL CONFIG REQUEST_JSON");
        }
        std::ifstream input(argv[3]);
        if (!input) {
            throw std::runtime_error("Cannot open request JSON");
        }
        Echo::Inference::json body;
        input >> body;
        const auto model = std::filesystem::absolute(argv[1]).lexically_normal();
        const auto modelName = (model.has_filename() ? model : model.parent_path()).filename();
        const auto request =
            Echo::Protocol::parseRequest(body, body.value("model", modelName.u8string()));
        std::ifstream profile(argv[2]);
        if (!profile) throw std::runtime_error("Cannot open probe NPU profile");
        auto params = Echo::Inference::json::parse(profile);
        if (!params.is_object()) throw std::invalid_argument("Probe NPU profile must be an object");
        params.erase("default_context_length");
        const std::filesystem::path cache =
            params.contains("CACHE_DIR")
                ? std::filesystem::path(params.at("CACHE_DIR").get<std::string>())
                : Echo::Inference::modelLibraryRoot() / "cache" / "openvino" / modelName;
        params.erase("CACHE_DIR");
#ifdef _WIN32
        const auto inferenceSlot = Echo::App::reserveInferenceProcess();
#endif
        std::cerr << "[probe] loading " << argv[1] << std::endl;
        const auto plan = Echo::Inference::planNpuContext(
            params, Echo::Inference::readInstalledContextLimit(model));
        auto backend = Echo::Inference::makeOpenvinoBackend(argv[1], cache, params, plan);
        std::cerr << "[probe] loaded; generating" << std::endl;
        std::atomic_bool cancelled{false};
        for (int round = 0; round < 3; ++round) {
            const auto started = std::chrono::steady_clock::now();
            double firstMs = -1;
            size_t bytes = 0;
            std::string raw;
            const auto result = backend->Generate(request, cancelled, [&](const std::string &text) {
                if (firstMs < 0) {
                    firstMs = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - started)
                                  .count();
                }
                bytes += text.size();
                raw += text;
            });
            const double wallMs = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - started)
                                      .count();
            std::cout << Echo::Inference::json{{"round", round},
                                               {"first_callback_ms", firstMs},
                                               {"wall_ms", wallMs},
                                               {"output_bytes", bytes},
                                               {"prompt_tokens", result.PromptTokens},
                                               {"raw_output", raw}}
                             .dump()
                      << std::endl;
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}