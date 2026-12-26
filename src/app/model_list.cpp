/*!
 * @brief Report local model file presence from the shared catalog.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <ostream>
#include <stdexcept>
#include <utility>

#include "echo/model/catalog.hpp"
#include "model_list.hpp"

namespace Echo::App {

    ListFilter parseListFilter(std::string_view value) {
        if (value == "all") return ListFilter::All;
        if (value == "installed") return ListFilter::Installed;
        if (value == "not-installed") return ListFilter::NotInstalled;
        throw std::invalid_argument("--filter must be all, installed, or not-installed");
    }

    void listModels(const std::filesystem::path &catalogPath, const std::filesystem::path &library,
                    ListFilter filter, bool jsonOutput, std::ostream &output) {
        const auto catalog = Model::parseCatalog(Model::readManifest(catalogPath));
        auto models = nlohmann::json::array();
        if (!jsonOutput) output << "Models:\n";
        bool any = false;
        for (const auto &entry : catalog.Entries) {
            const auto dir = library / catalog.ModelPath / entry.Name;
            const auto local = std::filesystem::status(dir);
            const bool installed = std::filesystem::is_directory(local) &&
                                   !Model::firstMissingFile(dir, entry);
            if ((filter == ListFilter::Installed && !installed) ||
                (filter == ListFilter::NotInstalled && installed))
                continue;
            const auto *status = installed ? "installed"
                : (std::filesystem::exists(local) ? "incomplete" : "not-installed");
            any = true;
            if (jsonOutput) {
                models.push_back({{"name", entry.Tag}, {"id", entry.Name},
                                  {"installed", installed}, {"status", status}});
            } else {
                output << "  - " << entry.Tag << " (" << entry.Name << ") [" << status << "]\n";
            }
        }
        if (jsonOutput) {
            output << nlohmann::json{{"models", std::move(models)}}.dump(4) << '\n';
        } else if (!any) {
            output << "  No matching models.\n";
        }
    }

} // namespace Echo::App
