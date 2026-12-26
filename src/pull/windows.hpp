/*!
 * @brief Native Windows download, digest and filesystem operations.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <string>

namespace Echo::Pull {

    enum class PathKind { Missing, File, Directory };
    enum class FileStatus { Valid, Missing, NotFile, WrongSize, WrongHash };

    struct Download {
        std::string Name;
        std::uint64_t Size;
        std::string Digest;
        bool Sha256;
    };

    struct LockCloser {
        void operator()(void *handle) const noexcept;
    };
    using PullLock = std::unique_ptr<void, LockCloser>;

    PathKind pathKind(const std::filesystem::path &path);
    PullLock lockPull(const std::filesystem::path &path);
    void moveWithoutReplacement(const std::filesystem::path &from,
                                const std::filesystem::path &to);
    void replaceFile(const std::filesystem::path &from, const std::filesystem::path &to);
    FileStatus verifyFile(const std::filesystem::path &path, const Download &file);
    bool matchesFile(const std::filesystem::path &path, const Download &file);
    void downloadFile(const std::string &resource, const std::filesystem::path &part,
                      const Download &file, std::uint64_t offset, std::ostream &output);

} // namespace Echo::Pull
