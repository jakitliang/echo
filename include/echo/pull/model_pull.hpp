/*!
 * @brief Model download command.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <filesystem>
#include <iosfwd>
#include <string_view>

namespace Echo::Pull {

    struct PullOptions {
        bool DryRun = false;
        bool Repair = false;
        bool Quiet = false;
    };

    void pullModel(std::string_view model, const std::filesystem::path &catalog,
                   const std::filesystem::path &library, const PullOptions &options,
                   std::ostream &output);
    bool checkModel(std::string_view model, const std::filesystem::path &catalog,
                    const std::filesystem::path &library, std::ostream &output);

} // namespace Echo::Pull
