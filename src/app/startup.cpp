/*!
 * @brief Platform-specific startup and model catalog discovery.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <cstdlib>
#include <stdexcept>
#include <system_error>

#include "startup.hpp"

namespace Echo::App {

    namespace {
        std::filesystem::path executableDirectory() {
#ifdef _WIN32
            std::wstring path(32768, L'\0');
            const auto length =
                GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
            if (!length || length >= path.size())
                throw std::system_error(GetLastError(), std::system_category(),
                                        "Cannot locate Echo executable");
            path.resize(length);
            return std::filesystem::path(path).parent_path();
#elif defined(__linux__)
            return std::filesystem::read_symlink("/proc/self/exe").parent_path();
#else
            throw std::runtime_error(
                "Cannot locate Echo executable on this platform; pass --models-file");
#endif
        }
    } // namespace

    std::filesystem::path defaultCatalogPath() {
        const auto adjacent = executableDirectory() / "model_list.json";
        if (std::filesystem::is_regular_file(adjacent)) return adjacent;
        throw std::runtime_error(
            "Cannot find model_list.json beside the executable; pass --models-file");
    }

#ifdef _WIN32
    void HandleCloser::operator()(HANDLE handle) const noexcept {
        CloseHandle(handle);
    }

    WindowsHandle reserveInferenceProcess() {
        WindowsHandle guard(CreateMutexW(nullptr, FALSE, L"Local\\EchoLM.Inference"));
        const auto status = GetLastError();
        if (!guard)
            throw std::system_error(status, std::system_category(),
                                    "Cannot reserve Echo inference process");
        constexpr auto busy =
            "An Echo inference process already exists. Stop it before starting another pipeline.";
        if (status == ERROR_ALREADY_EXISTS) throw std::runtime_error(busy);

        return guard;
    }

    void configureBundledRuntime() {
        const auto tokenizer = executableDirectory() / "openvino_tokenizers.dll";
        if (!std::filesystem::is_regular_file(tokenizer))
            throw std::runtime_error("Bundled tokenizer is missing: " + tokenizer.string());
        if (!SetDllDirectoryW(L""))
            throw std::system_error(GetLastError(), std::system_category(),
                                    "Cannot remove the working directory from DLL search");
        if (_putenv_s("OPENVINO_TOKENIZERS_PATH_GENAI", tokenizer.string().c_str()) != 0)
            throw std::runtime_error("Cannot configure the bundled OpenVINO tokenizer");
    }
#endif

} // namespace Echo::App
