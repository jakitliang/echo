/*!
 * @brief Startup helpers and platform resource declarations.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <filesystem>

#ifdef _WIN32
#include <memory>

#include <windows.h>
#endif

namespace Echo::App {
    std::filesystem::path defaultCatalogPath();

#ifdef _WIN32
    struct HandleCloser {
        void operator()(HANDLE handle) const noexcept;
    };
    using WindowsHandle = std::unique_ptr<void, HandleCloser>;

    WindowsHandle reserveInferenceProcess();
    void configureBundledRuntime();
#endif
} // namespace Echo::App
