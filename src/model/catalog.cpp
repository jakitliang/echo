/*!
 * @brief Read model catalog entries without consulting the installed library.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <fstream>
#include <regex>
#include <set>
#include <stdexcept>

#include "echo/model/catalog.hpp"

namespace Echo::Model {

    std::optional<std::filesystem::path> firstMissingFile(const std::filesystem::path &directory,
                                                         const CatalogEntry &entry) {
        for (const auto &file : entry.Files) {
            const auto path = directory / file;
            if (!std::filesystem::is_regular_file(path)) return path;
        }
        return std::nullopt;
    }

    nlohmann::json readManifest(const std::filesystem::path &path) {
        std::ifstream input(path);
        if (!input) throw std::invalid_argument("Cannot open model manifest: " + path.u8string());
        return nlohmann::json::parse(input);
    }

    Catalog parseCatalog(const nlohmann::json &document) {
        if (!document.is_object() || !document.contains("model_path") ||
            !document.contains("models") || !document.at("models").is_object() ||
            document.at("models").empty())
            throw std::invalid_argument(
                "Expected model_list.json format: model_path and a nonempty models object; legacy catalogs are not supported");
        static const std::regex safeName("[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?");
        static const std::regex safeModelPath("[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?"
                                              "(?:/[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?)*");
        const auto path = document.at("model_path").get<std::string>();
        if (!std::regex_match(path, safeModelPath))
            throw std::invalid_argument("model_path must be a relative path within the library");
        Catalog result{path, {}};
        std::set<std::string> names;
        for (const auto &family : document.at("models").items()) {
            if (!family.value().is_object() || family.value().empty())
                throw std::invalid_argument("Model family must contain variants");
            for (const auto &variant : family.value().items()) {
                const auto &entry = variant.value();
                const auto name = entry.at("name").get<std::string>();
                if (!std::regex_match(name, safeName) || !names.insert(name).second)
                    throw std::invalid_argument("Invalid or duplicate model name: " + name);
                if (!entry.at("files").is_array())
                    throw std::invalid_argument("Model list entry requires a files array: " + name);
                const auto files = entry.at("files").get<std::vector<std::string>>();
                std::set<std::string> unique;
                for (const auto &file : files) {
                    if (!std::regex_match(file, safeName) || !unique.insert(file).second)
                        throw std::invalid_argument("Invalid or duplicate model file: " + file);
                }
                for (const auto *required : {"config.json", "generation_config.json",
                                             "openvino_model.xml", "openvino_model.bin"}) {
                    if (!unique.count(required))
                        throw std::invalid_argument("Model list omits required file: " +
                                                    std::string(required));
                }
                result.Entries.push_back({family.key() + ":" + variant.key(), name, files, entry});
            }
        }
        return result;
    }

} // namespace Echo::Model
