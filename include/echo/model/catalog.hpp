/*!
 * @brief Shared model inventory and path validation.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace Echo::Model {

    struct CatalogEntry {
        std::string Tag;
        std::string Name;
        std::vector<std::string> Files;
        nlohmann::json Metadata;
    };

    struct Catalog {
        std::filesystem::path ModelPath;
        std::vector<CatalogEntry> Entries;
    };

    nlohmann::json readManifest(const std::filesystem::path &path);
    Catalog parseCatalog(const nlohmann::json &document);
    std::optional<std::filesystem::path> firstMissingFile(const std::filesystem::path &directory,
                                                         const CatalogEntry &entry);

} // namespace Echo::Model
