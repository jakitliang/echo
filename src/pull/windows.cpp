/*!
 * @brief WinHTTP transport and Windows CNG file verification.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <array>
#include <chrono>
#include <fstream>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <system_error>

#include <windows.h>
#include <bcrypt.h>
#include <winhttp.h>

#include "windows.hpp"

namespace Echo::Pull {

    namespace {
        [[noreturn]] void windowsError(const std::string &operation, DWORD error) {
            throw std::system_error(static_cast<int>(error), std::system_category(), operation);
        }

        void checkHttp(BOOL ok, const char *operation) {
            if (!ok) windowsError(operation, GetLastError());
        }

        struct HttpCloser {
            void operator()(HINTERNET handle) const noexcept { WinHttpCloseHandle(handle); }
        };
        using HttpHandle = std::unique_ptr<void, HttpCloser>;

        HttpHandle httpHandle(HINTERNET handle, const char *operation) {
            if (!handle) windowsError(operation, GetLastError());
            return HttpHandle(handle);
        }

        std::optional<std::wstring> queryHeader(HINTERNET request, DWORD level) {
            std::array<wchar_t, 128> text{};
            DWORD size = static_cast<DWORD>(sizeof(text));
            if (!WinHttpQueryHeaders(request, level, WINHTTP_HEADER_NAME_BY_INDEX, text.data(),
                                     &size, WINHTTP_NO_HEADER_INDEX)) {
                const auto error = GetLastError();
                if (error == ERROR_WINHTTP_HEADER_NOT_FOUND) return std::nullopt;
                windowsError("Cannot read download response header", error);
            }
            return std::wstring(text.data());
        }

        void checkCng(NTSTATUS status) {
            if (status < 0)
                throw std::runtime_error("Windows CNG hash operation failed (status " +
                                         std::to_string(status) + ")");
        }

        struct Algorithm {
            BCRYPT_ALG_HANDLE Handle = nullptr;
            ~Algorithm() { if (Handle) BCryptCloseAlgorithmProvider(Handle, 0); }
        };

        struct Hash {
            BCRYPT_HASH_HANDLE Handle = nullptr;
            ~Hash() { if (Handle) BCryptDestroyHash(Handle); }
        };

        std::string fileDigest(const std::filesystem::path &path, const Download &file) {
            std::ifstream input(path, std::ios::binary);
            if (!input) throw std::runtime_error("Cannot read " + path.u8string());
            Algorithm algorithm;
            checkCng(BCryptOpenAlgorithmProvider(&algorithm.Handle,
                                                 file.Sha256 ? BCRYPT_SHA256_ALGORITHM
                                                             : BCRYPT_SHA1_ALGORITHM,
                                                 nullptr, 0));
            Hash hash;
            checkCng(BCryptCreateHash(algorithm.Handle, &hash.Handle, nullptr, 0, nullptr, 0, 0));
            if (!file.Sha256) {
                auto header = "blob " + std::to_string(file.Size);
                header.push_back('\0');
                checkCng(BCryptHashData(hash.Handle, reinterpret_cast<PUCHAR>(header.data()),
                                        static_cast<ULONG>(header.size()), 0));
            }
            std::array<UCHAR, 64 * 1024> buffer;
            while (input.read(reinterpret_cast<char *>(buffer.data()), buffer.size()) ||
                   input.gcount() != 0) {
                checkCng(BCryptHashData(hash.Handle, buffer.data(),
                                        static_cast<ULONG>(input.gcount()), 0));
            }
            if (input.bad() || !input.eof())
                throw std::runtime_error("Error reading " + path.u8string());
            std::array<UCHAR, 32> digest{};
            const ULONG length = file.Sha256 ? 32 : 20;
            checkCng(BCryptFinishHash(hash.Handle, digest.data(), length, 0));
            constexpr char digits[] = "0123456789abcdef";
            std::string result;
            for (ULONG i = 0; i < length; ++i) {
                result += digits[digest[i] >> 4];
                result += digits[digest[i] & 15];
            }
            return result;
        }
    } // namespace

    PathKind pathKind(const std::filesystem::path &path) {
        const auto attrs = GetFileAttributesW(path.c_str());
        if (attrs == INVALID_FILE_ATTRIBUTES) {
            const auto error = GetLastError();
            if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND)
                return PathKind::Missing;
            windowsError("Cannot inspect " + path.u8string(), error);
        }
        if (attrs & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DEVICE))
            throw std::runtime_error("Refusing to use a reparse point or device: " + path.u8string());
        return (attrs & FILE_ATTRIBUTE_DIRECTORY) ? PathKind::Directory : PathKind::File;
    }

    void LockCloser::operator()(void *handle) const noexcept { CloseHandle(handle); }

    PullLock lockPull(const std::filesystem::path &path) {
        const auto handle = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                                       FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_DELETE_ON_CLOSE,
                                       nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            const auto error = GetLastError();
            if (error == ERROR_SHARING_VIOLATION || error == ERROR_ACCESS_DENIED)
                windowsError("Cannot lock model for pull (another pull may be active)", error);
            windowsError("Cannot lock model for pull", error);
        }
        return PullLock(handle);
    }

    void moveWithoutReplacement(const std::filesystem::path &from,
                                const std::filesystem::path &to) {
        if (!MoveFileExW(from.c_str(), to.c_str(), 0))
            windowsError("Cannot install " + to.u8string(), GetLastError());
    }

    void replaceFile(const std::filesystem::path &from, const std::filesystem::path &to) {
        if (pathKind(to) == PathKind::Directory)
            throw std::runtime_error("Cannot replace a directory: " + to.u8string());
        if (!MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING))
            windowsError("Cannot repair " + to.u8string(), GetLastError());
    }

    FileStatus verifyFile(const std::filesystem::path &path, const Download &file) {
        const auto kind = pathKind(path);
        if (kind == PathKind::Missing) return FileStatus::Missing;
        if (kind != PathKind::File) return FileStatus::NotFile;
        if (std::filesystem::file_size(path) != file.Size) return FileStatus::WrongSize;
        return fileDigest(path, file) == file.Digest ? FileStatus::Valid : FileStatus::WrongHash;
    }

    bool matchesFile(const std::filesystem::path &path, const Download &file) {
        return verifyFile(path, file) == FileStatus::Valid;
    }

    void downloadFile(const std::string &resource, const std::filesystem::path &part,
                      const Download &file, std::uint64_t offset, std::ostream &output) {
        const auto session = httpHandle(
            WinHttpOpen(L"EchoLM", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                        WINHTTP_NO_PROXY_BYPASS, 0), "Cannot initialize WinHTTP");
        checkHttp(WinHttpSetTimeouts(session.get(), 15000, 15000, 30000, 60000),
                  "Cannot set download timeouts");
        const auto connection = httpHandle(
            WinHttpConnect(session.get(), L"huggingface.co", INTERNET_DEFAULT_HTTPS_PORT, 0),
            "Cannot open Hugging Face connection");
        const std::wstring path(resource.begin(), resource.end());
        const auto request = httpHandle(
            WinHttpOpenRequest(connection.get(), L"GET", path.c_str(), nullptr,
                               WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE),
            "Cannot open Hugging Face request");
        DWORD policy = WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP;
        checkHttp(WinHttpSetOption(request.get(), WINHTTP_OPTION_REDIRECT_POLICY, &policy,
                                  sizeof(policy)), "Cannot require HTTPS redirects");

        std::wstring headers = L"Accept-Encoding: identity\r\n";
        if (offset) headers += L"Range: bytes=" + std::to_wstring(offset) + L"-\r\n";
        checkHttp(WinHttpSendRequest(request.get(), headers.c_str(), static_cast<DWORD>(-1L),
                                    WINHTTP_NO_REQUEST_DATA, 0, 0, 0),
                  "Cannot send Hugging Face request");
        checkHttp(WinHttpReceiveResponse(request.get(), nullptr),
                  "Cannot receive Hugging Face response");

        DWORD status = 0;
        DWORD size = sizeof(status);
        checkHttp(WinHttpQueryHeaders(request.get(), WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                      WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX),
                  "Cannot read download response status");
        if (status == 206 && offset) {
            const auto range = L"bytes " + std::to_wstring(offset) + L"-" +
                               std::to_wstring(file.Size - 1) + L"/" + std::to_wstring(file.Size);
            if (queryHeader(request.get(), WINHTTP_QUERY_CONTENT_RANGE) != range)
                throw std::runtime_error("Unexpected download Content-Range");
            output << "  Resuming at " << offset << " bytes\n";
        } else if (status == 200) {
            if (offset) output << "  Server did not honor Range; restarting file\n";
            offset = 0;
        } else {
            throw std::runtime_error("Hugging Face returned HTTP " + std::to_string(status));
        }
        if (const auto length = queryHeader(request.get(), WINHTTP_QUERY_CONTENT_LENGTH);
            length && *length != std::to_wstring(file.Size - offset))
            throw std::runtime_error("Unexpected download Content-Length");

        std::ofstream destination(part, std::ios::binary | (offset ? std::ios::app : std::ios::trunc));
        if (!destination) throw std::runtime_error("Cannot write " + part.u8string());
        std::array<char, 64 * 1024> buffer;
        auto written = offset;
        auto last = std::chrono::steady_clock::now();
        for (;;) {
            DWORD received = 0;
            checkHttp(WinHttpReadData(request.get(), buffer.data(), static_cast<DWORD>(buffer.size()),
                                     &received), "Download interrupted; run pull again to resume");
            if (!received) break;
            if (received > file.Size - written)
                throw std::runtime_error("Download exceeded expected size");
            destination.write(buffer.data(), received);
            if (!destination) throw std::runtime_error("Cannot write " + part.u8string());
            written += received;
            const auto now = std::chrono::steady_clock::now();
            if (now - last >= std::chrono::seconds(2) && written < file.Size) {
                output << "  " << written << " / " << file.Size << " bytes\n" << std::flush;
                last = now;
            }
        }
        destination.close();
        if (!destination) throw std::runtime_error("Cannot finish writing " + part.u8string());
        if (written != file.Size)
            throw std::runtime_error("Download ended early; run pull again to resume");
    }

} // namespace Echo::Pull
