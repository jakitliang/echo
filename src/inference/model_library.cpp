/*!
 * @brief Model library discovery and metadata loading.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <cstdlib>
#include <memory>
#include <stdexcept>

#include "echo/inference/model_library.hpp"

namespace Echo::Inference {

#ifdef _WIN32
    namespace {
        std::filesystem::path modelLibraryEnvironment(const wchar_t *name) {
            wchar_t *value = nullptr;
            const auto status = _wdupenv_s(&value, nullptr, name);
            const std::unique_ptr<wchar_t, decltype(&std::free)> owner(value, &std::free);
            if (status != 0) throw std::runtime_error("Cannot read the model library environment");
            return value ? std::filesystem::path(value) : std::filesystem::path{};
        }
    } // namespace
#endif

    std::filesystem::path modelLibraryRoot(const std::filesystem::path &overridePath) {
        if (!overridePath.empty()) {
            if (!overridePath.is_absolute())
                throw std::invalid_argument("--model-path must be an absolute directory");
            return overridePath.lexically_normal();
        }
#ifdef _WIN32
        const auto root = modelLibraryEnvironment(L"ECHO_MODEL_PATH");
        const auto home = modelLibraryEnvironment(L"USERPROFILE");
#else
        const auto *configured = std::getenv("ECHO_MODEL_PATH");
        const auto *profile = std::getenv("HOME");
        const std::filesystem::path root(configured ? configured : "");
        const std::filesystem::path home(profile ? profile : "");
#endif
        if (!root.empty()) {
            if (!root.is_absolute())
                throw std::invalid_argument("ECHO_MODEL_PATH must be an absolute directory");
            return root.lexically_normal();
        }
        if (!home.is_absolute())
            throw std::invalid_argument(
                "Set ECHO_MODEL_PATH or provide a valid user profile directory");
        return home / ".elm";
    }

} // namespace Echo::Inference
