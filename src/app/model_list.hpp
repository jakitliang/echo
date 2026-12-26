/*!
 * @brief Offline model list command.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <filesystem>
#include <iosfwd>
#include <string_view>

namespace Echo::App {

    enum class ListFilter { All, Installed, NotInstalled };

    ListFilter parseListFilter(std::string_view value);
    void listModels(const std::filesystem::path &catalogPath, const std::filesystem::path &library,
                    ListFilter filter, bool jsonOutput, std::ostream &output);

} // namespace Echo::App
