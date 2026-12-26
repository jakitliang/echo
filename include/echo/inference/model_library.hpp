/*!
 * @brief Model library paths and metadata interface.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <filesystem>

namespace Echo::Inference {
    std::filesystem::path modelLibraryRoot(const std::filesystem::path &overridePath = {});
} // namespace Echo::Inference
