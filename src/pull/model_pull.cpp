/*!
 * @brief Plan, verify and publish a fixed model revision.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <algorithm>
#include <limits>
#include <map>
#include <ostream>
#include <regex>
#include <stdexcept>

#include "echo/model/catalog.hpp"
#include "echo/pull/model_pull.hpp"
#include "windows.hpp"

namespace Echo::Pull {

    namespace {
        namespace fs = std::filesystem;

        struct Plan {
            std::string Repo;
            std::string Revision;
            std::vector<Download> Files;
            std::uint64_t Bytes = 0;
        };

        void checkWindowsName(const std::string &name) {
            static const std::regex device("(con|prn|aux|nul|com[0-9]|lpt[0-9])(\\..*)?");
            if (std::regex_match(name, device))
                throw std::invalid_argument("Reserved Windows path component: " + name);
        }

        bool isHex(const std::string &value, size_t length) {
            return value.size() == length && value.find_first_not_of("0123456789abcdef") ==
                                               std::string::npos;
        }

        std::uint64_t readSize(const nlohmann::json &size) {
            if (!size.is_number_integer() ||
                (!size.is_number_unsigned() && size.get<std::int64_t>() < 0))
                throw std::invalid_argument("Model file size must be a nonnegative integer");
            return size.get<std::uint64_t>();
        }

        void readSource(const Model::CatalogEntry &model, Plan &plan) {
            if (!model.Metadata.contains("source"))
                throw std::invalid_argument("No download source for " + model.Tag);
            const auto &source = model.Metadata.at("source");
            plan.Repo = source.at("repo").get<std::string>();
            plan.Revision = source.at("revision").get<std::string>();
            static const std::regex repo("[A-Za-z0-9][A-Za-z0-9_-]*/"
                                         "[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?");
            if (!std::regex_match(plan.Repo, repo) || !isHex(plan.Revision, 40))
                throw std::invalid_argument("Expected a Hugging Face repo and fixed commit for " +
                                            model.Tag);
        }

        Plan makePlan(const Model::CatalogEntry &model, const nlohmann::json &manifest) {
            Plan plan;
            const auto &records = manifest.at(model.Tag);
            if (!records.is_array() || records.size() != model.Files.size())
                throw std::invalid_argument("File manifest does not match " + model.Tag);
            std::map<std::string, const nlohmann::json *> byName;
            for (const auto &record : records) {
                if (record.at("type") != "file" ||
                    !byName.emplace(record.at("path").get<std::string>(), &record).second)
                    throw std::invalid_argument("Invalid or duplicate file record for " + model.Tag);
            }
            for (const auto &name : model.Files) {
                checkWindowsName(name);
                const auto item = byName.find(name);
                if (item == byName.end()) throw std::invalid_argument("Missing file record: " + name);
                const auto &record = *item->second;
                const auto bytes = readSize(record.at("size"));
                const bool lfs = record.contains("lfs");
                if (lfs && readSize(record.at("lfs").at("size")) != bytes)
                    throw std::invalid_argument("LFS size does not match: " + name);
                const auto hash = (lfs ? record.at("lfs") : record).at("oid").get<std::string>();
                if (!isHex(hash, lfs ? 64 : 40))
                    throw std::invalid_argument("Invalid file digest: " + name);
                if (bytes > std::numeric_limits<std::uint64_t>::max() - plan.Bytes)
                    throw std::invalid_argument("Total model size is too large");
                plan.Files.push_back({name, bytes, hash, lfs});
                plan.Bytes += bytes;
            }
            return plan;
        }

        void prepareDirectory(const fs::path &path, bool create) {
            switch (pathKind(path)) {
                case PathKind::Directory: return;
                case PathKind::Missing:
                    if (!create) return;
                    fs::create_directory(path);
                    if (pathKind(path) == PathKind::Directory) return;
                    break;
                case PathKind::File: break;
            }
            throw std::runtime_error("Expected a directory: " + path.u8string());
        }

        const Model::CatalogEntry &selectModel(const Model::Catalog &catalog, std::string_view model) {
            const Model::CatalogEntry *selected = nullptr;
            for (const auto &entry : catalog.Entries) {
                if (model != entry.Tag && model != entry.Name) continue;
                if (selected) throw std::invalid_argument("Ambiguous model: " + std::string(model));
                selected = &entry;
            }
            if (!selected) throw std::invalid_argument("Unknown model: " + std::string(model));
            checkWindowsName(selected->Name);
            return *selected;
        }

        fs::path modelsDirectory(const Model::Catalog &catalog, const fs::path &library, bool create) {
            if (create) fs::create_directories(library);
            auto path = library;
            for (const auto &component : catalog.ModelPath) {
                checkWindowsName(component.u8string());
                path /= component;
                prepareDirectory(path, create);
            }
            return path;
        }

        const char *describeStatus(FileStatus status) {
            switch (status) {
                case FileStatus::Valid: return "verified";
                case FileStatus::Missing: return "missing";
                case FileStatus::NotFile: return "not a regular file";
                case FileStatus::WrongSize: return "size mismatch";
                case FileStatus::WrongHash: return "hash mismatch";
            }
            throw std::logic_error("Unexpected file verification status");
        }

        void fetch(const std::string &base, const fs::path &parts, const fs::path &ready,
                   const Download &file, std::ostream &output) {
            const auto final = ready / file.Name;
            if (matchesFile(final, file)) {
                output << "  Reusing verified " << file.Name << '\n';
                return;
            }
            const auto finalKind = pathKind(final);
            if (finalKind == PathKind::Directory)
                throw std::runtime_error("Unexpected staging directory: " + final.u8string());
            if (finalKind == PathKind::File) fs::remove(final);

            const auto part = parts / (file.Name + ".part");
            const auto partKind = pathKind(part);
            if (partKind == PathKind::Directory)
                throw std::runtime_error("Unexpected partial directory: " + part.u8string());
            std::uint64_t offset = 0;
            bool complete = false;
            if (partKind == PathKind::File) {
                offset = fs::file_size(part);
                if (fs::hard_link_count(part) != 1)
                    throw std::runtime_error("Refusing to use a hard-linked partial file: " +
                                             part.u8string());
                complete = offset == file.Size && matchesFile(part, file);
                if (!complete && offset >= file.Size) {
                    fs::remove(part);
                    offset = 0;
                }
            }
            if (!complete) {
                output << "Downloading " << file.Name << " (" << file.Size << " bytes)\n" << std::flush;
                downloadFile(base + file.Name + "?download=true", part, file, offset, output);
                if (!matchesFile(part, file)) {
                    fs::remove(part);
                    throw std::runtime_error("Size or hash verification failed: " + file.Name);
                }
            }
            moveWithoutReplacement(part, final);
            output << "  Verified " << file.Name << '\n';
        }
    } // namespace

    bool checkModel(std::string_view model, const std::filesystem::path &catalogPath,
                    const std::filesystem::path &library, std::ostream &output) {
        const auto catalog = Model::parseCatalog(Model::readManifest(catalogPath));
        const auto &selected = selectModel(catalog, model);
        const auto plan = makePlan(selected, Model::readManifest(catalogPath.parent_path() /
                                                                "model_info.json"));
        const auto target = modelsDirectory(catalog, library, false) / selected.Name;
        prepareDirectory(target, false);
        output << selected.Tag << " (" << selected.Name << ")\n"
               << "Location: " << target.u8string() << '\n';
        bool valid = true;
        for (const auto &file : plan.Files) {
            const auto status = verifyFile(target / file.Name, file);
            output << "  " << file.Name << ": " << describeStatus(status) << '\n';
            valid = valid && status == FileStatus::Valid;
        }
        output << (valid ? "Model verification passed.\n" : "Model verification failed.\n");
        return valid;
    }

    void pullModel(std::string_view model, const std::filesystem::path &catalogPath,
                   const std::filesystem::path &library, const PullOptions &options,
                   std::ostream &output) {
        const auto catalog = Model::parseCatalog(Model::readManifest(catalogPath));
        const auto &selected = selectModel(catalog, model);
        auto plan = makePlan(selected, Model::readManifest(catalogPath.parent_path() /
                                                          "model_info.json"));
        readSource(selected, plan);
        const auto models = modelsDirectory(catalog, library, !options.DryRun);
        const auto target = models / selected.Name;
        const auto staging = models / ".elm-pull";
        PullLock lock;
        if (!options.DryRun) {
            prepareDirectory(staging, true);
            lock = lockPull(staging / (selected.Name + ".lock"));
        }
        const auto targetKind = pathKind(target);
        const bool existing = targetKind != PathKind::Missing;
        if (targetKind == PathKind::File)
            throw std::runtime_error("Existing model path is not a directory; not overwriting " +
                                     target.u8string());
        std::vector<const Download *> needed;
        std::uint64_t bytes = 0;
        for (const auto &file : plan.Files) {
            const auto status = existing ? verifyFile(target / file.Name, file) : FileStatus::Missing;
            if (status == FileStatus::Valid) continue;
            if (existing && !options.Repair)
                throw std::runtime_error("Existing model does not match the manifest; not overwriting " +
                                         target.u8string() + "; run elm check or use pull --repair");
            if (status == FileStatus::NotFile)
                throw std::runtime_error("Cannot repair non-file path: " +
                                         (target / file.Name).u8string());
            needed.push_back(&file);
            bytes += file.Size;
        }

        if (!options.Quiet || options.DryRun) {
            output << selected.Tag << " (" << selected.Name << ")\n"
                   << "Source: https://huggingface.co/" << plan.Repo << "/tree/" << plan.Revision << '\n'
                   << "Destination: " << target.u8string() << '\n';
        }
        if (needed.empty()) {
            output << "Already installed and verified; download: 0 bytes\n";
            return;
        }
        if (options.DryRun) {
            for (const auto *file : needed)
                output << "  " << file->Name << " (" << file->Size << " bytes)\n";
            output << "Total download: up to " << bytes << " bytes\n";
            return;
        }

        const auto work = staging / selected.Name;
        const auto revision = work / plan.Revision;
        const auto parts = revision / "partial";
        const auto ready = revision / "ready";
        for (const auto &dir : {work, revision, parts, ready}) prepareDirectory(dir, true);

        for (const auto &entry : fs::directory_iterator(ready)) {
            const auto name = entry.path().filename().u8string();
            if (std::find(selected.Files.begin(), selected.Files.end(), name) ==
                selected.Files.end())
                throw std::runtime_error("Unexpected file in staging: " + entry.path().u8string());
        }
        const auto base = "/" + plan.Repo + "/resolve/" + plan.Revision + "/";
        std::ostream silent(nullptr);
        for (const auto *file : needed)
            fetch(base, parts, ready, *file, options.Quiet ? silent : output);
        if (existing) {
            prepareDirectory(target, false);
            for (const auto *file : needed)
                replaceFile(ready / file->Name, target / file->Name);
            output << "Repaired " << selected.Name << " (" << needed.size() << " files)\n";
        } else {
            moveWithoutReplacement(ready, target);
            output << "Installed " << selected.Name << '\n';
        }
    }

} // namespace Echo::Pull
