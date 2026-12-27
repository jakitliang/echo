/*!
 * @brief Native console adaptation for the interactive CLI.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <array>
#include <atomic>
#include <csignal>
#include <iostream>
#include <limits>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

#include "terminal.hpp"

namespace Echo::Repl {

    namespace {
        static_assert(std::atomic_bool::is_always_lock_free);
        std::atomic_bool interrupted{false};

#ifdef _WIN32
        BOOL WINAPI interruptTurn(DWORD event) {
            if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) return FALSE;
            interrupted.store(true);
            return TRUE;
        }

        int consoleLength(size_t size) {
            if (size > static_cast<size_t>(std::numeric_limits<int>::max()))
                throw std::length_error("Console text is too large");
            return static_cast<int>(size);
        }

        std::string encode(const std::wstring &text) {
            if (text.empty()) return {};
            const auto length = consoleLength(text.size());
            const auto bytes = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(),
                                                   length, nullptr, 0, nullptr, nullptr);
            if (!bytes) throw std::runtime_error("Invalid Unicode console input");
            std::string result(static_cast<size_t>(bytes), '\0');
            if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), length,
                                     result.data(), bytes, nullptr, nullptr))
                throw std::runtime_error("Cannot encode console input");
            return result;
        }
#else
        void interruptTurn(int) { interrupted.store(true); }
#endif
    } // namespace

    bool readLine(std::string &line) {
#ifdef _WIN32
        const auto input = GetStdHandle(STD_INPUT_HANDLE);
        DWORD mode = 0;
        if (GetConsoleMode(input, &mode) && (mode & ENABLE_LINE_INPUT)) {
            std::wstring text;
            std::array<wchar_t, 1024> chunk;
            for (;;) {
                DWORD read = 0;
                if (!ReadConsoleW(input, chunk.data(), static_cast<DWORD>(chunk.size()), &read, nullptr))
                    throw std::runtime_error("Cannot read console input");
                if (!read) return false;
                text.append(chunk.data(), read);
                if (text.back() == L'\n') break;
            }
            text.pop_back();
            if (!text.empty() && text.back() == L'\r') text.pop_back();
            if (text == L"\x1a") return false;
            line = encode(text);
            return true;
        }
#endif
        if (!std::getline(std::cin, line)) {
            if (std::cin.eof() && !std::cin.bad()) return false;
            throw std::runtime_error("Cannot read input");
        }
        if (!line.empty() && line.back() == '\r') line.pop_back();
        return true;
    }

    void write(std::string_view text) {
        if (text.empty()) return;
#ifdef _WIN32
        const auto output = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode = 0;
        if (GetConsoleMode(output, &mode)) {
            const auto length = consoleLength(text.size());
            const auto count = MultiByteToWideChar(CP_UTF8, 0, text.data(), length, nullptr, 0);
            if (!count) throw std::runtime_error("Cannot decode console output");
            std::wstring wide(static_cast<size_t>(count), L'\0');
            if (!MultiByteToWideChar(CP_UTF8, 0, text.data(), length, wide.data(), count))
                throw std::runtime_error("Cannot decode console output");
            size_t offset = 0;
            while (offset < wide.size()) {
                DWORD written = 0;
                if (!WriteConsoleW(output, wide.data() + offset,
                                   static_cast<DWORD>(wide.size() - offset), &written, nullptr) ||
                    !written)
                    throw std::runtime_error("Cannot write console output");
                offset += written;
            }
            return;
        }
#endif
        std::cout << text << std::flush;
        if (!std::cout) throw std::runtime_error("Cannot write output");
    }

    TurnInterrupt::TurnInterrupt() {
        interrupted.store(false);
#ifdef _WIN32
        if (!SetConsoleCtrlHandler(interruptTurn, TRUE))
            throw std::runtime_error("Cannot install console interrupt handler");
#else
        previous = std::signal(SIGINT, interruptTurn);
        if (previous == SIG_ERR) throw std::runtime_error("Cannot install interrupt handler");
#endif
    }

    TurnInterrupt::~TurnInterrupt() {
#ifdef _WIN32
        SetConsoleCtrlHandler(interruptTurn, FALSE);
#else
        std::signal(SIGINT, previous);
#endif
    }

    bool TurnInterrupt::Requested() const noexcept { return interrupted.load(); }

} // namespace Echo::Repl
